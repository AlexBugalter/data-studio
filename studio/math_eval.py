"""Run from the project root with python -m studio.math_eval."""

import argparse
import hashlib
import json
import re
import time
from pathlib import Path


def boxed(text):
    _, marker, tail = text.rpartition(r"\boxed{")
    if marker:
        depth = 1
        for i, char in enumerate(tail):
            depth += (char == "{") - (char == "}")
            if not depth:
                return tail[:i].strip() or None
    return None


def grade(expected, output):
    if not expected:
        raise ValueError("Missing reference answer")
    answer = boxed(output)
    if not answer:
        return "format"
    return (
        "match"
        if re.sub(r"\s+", "", expected) == re.sub(r"\s+", "", answer)
        else "different"
    )


def main():
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    root = Path("evidence/hf-math100")
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", type=Path, default=root / "local-adapter")
    parser.add_argument("--model", type=Path, default=Path(".cache/colab-qwen"))
    parser.add_argument("--prefill", action="store_true")
    args = parser.parse_args()
    prefix = r"\boxed{" if args.prefill else ""
    config = json.loads((args.adapter / "report.json").read_text())["config"]
    if (args.model / "revision.txt").read_text().strip() != config["revision"]:
        raise ValueError("Wrong model revision")
    data = (root / "validation.jsonl").read_bytes()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float16).cuda()
    model = PeftModel.from_pretrained(model, args.adapter).eval()
    instruction = r"Give only the final answer in \boxed{} without explanation."
    results = {
        "config": config,
        "validation_sha256": hashlib.sha256(data).hexdigest(),
        "instruction": instruction,
        "max_new_tokens": 48,
    }
    results["prefix"] = prefix
    prompts = []
    for line in data.splitlines():
        question, reference = json.loads(line)["messages"]
        if question["role"] != "user" or reference["role"] != "assistant":
            raise ValueError("Expected user and assistant")
        question["content"] += "\n" + instruction
        prompt = tokenizer.apply_chat_template(
            [question], tokenize=False, add_generation_prompt=True
        )
        prompts.append(
            (
                tokenizer(prompt + prefix, return_tensors="pt").to("cuda"),
                boxed(reference["content"]),
            )
        )

    @torch.inference_mode()
    def evaluate():
        rows = []
        torch.cuda.synchronize()
        start = time.perf_counter()
        for i, (inputs, expected) in enumerate(prompts, 1):
            tokens = model.generate(**inputs, do_sample=False, max_new_tokens=48)
            output = prefix + tokenizer.decode(
                tokens[0, inputs.input_ids.shape[1] :], skip_special_tokens=True
            )
            rows.append(
                dict(
                    id=i,
                    expected=expected,
                    answer=boxed(output),
                    grade=grade(expected, output),
                )
            )
        elapsed = time.perf_counter() - start
        hits = sum(row["grade"] == "match" for row in rows)
        return dict(
            matches=hits,
            seconds=elapsed,
            seconds_per_match=elapsed / hits if hits else None,
            rows=rows,
        )

    with model.disable_adapter():
        results["base"] = evaluate()
    results["adapter"] = evaluate()
    path = args.adapter.parent / (
        args.adapter.name + ("-prefill" if prefix else "") + "-validation.json"
    )
    path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
