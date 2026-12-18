"""GPU process. Only receives the approved split(s) for one task."""

import hashlib
import json
import sys
import time
from pathlib import Path

from .colab import encode_dialogue, save_result, train_adapter


class Runtime:
    def __init__(self, root):
        self.root = root
        self.source = str(Path(".cache/colab-qwen").resolve())
        self.last = 0

    def write(self, data):
        tmp = self.root / "progress.tmp"
        tmp.write_text(json.dumps(data), encoding="utf8")
        tmp.replace(self.root / "progress.json")

    def check(self):
        if (self.root / "cancel").exists():
            raise SystemExit(42)
        while self.pausing():
            (self.root / "paused").touch()
            time.sleep(0.3)
            if (self.root / "cancel").exists():
                raise SystemExit(42)
        (self.root / "paused").unlink(missing_ok=True)

    def pausing(self):
        return (self.root / "pause").exists()

    def progress(self, history, steps, boundary=False):
        if not boundary and steps and time.monotonic() - self.last < 0.5:
            return
        self.last = time.monotonic()
        self.write(dict(history=history, steps=steps))
        self.check()

    def quantized(self):
        import torch
        from transformers import AutoModelForCausalLM, BitsAndBytesConfig

        return AutoModelForCausalLM.from_pretrained(
            self.source,
            device_map={"": 0},
            dtype=torch.float16,
            use_safetensors=True,
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16,
            ),
        )

    def qlora(self, cfg):
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

        base = prepare_model_for_kbit_training(
            self.quantized(), use_gradient_checkpointing=False
        )
        base.config.use_cache = False
        return get_peft_model(
            base,
            LoraConfig(
                r=8,
                lora_alpha=16,
                target_modules=["q_proj", "v_proj"],
                task_type="CAUSAL_LM",
            ),
        )

    def unsloth(self, cfg):
        import torch
        from unsloth import FastLanguageModel

        base, _ = FastLanguageModel.from_pretrained(
            model_name=self.source,
            max_seq_length=cfg["max_length"],
            dtype=torch.float16,
            load_in_4bit=cfg["engine"] == "unsloth4",
            local_files_only=True,
        )
        model = FastLanguageModel.get_peft_model(
            base,
            r=8,
            lora_alpha=16,
            target_modules=["q_proj", "v_proj"],
            lora_dropout=0,
            use_gradient_checkpointing=False,
            random_state=cfg["seed"],
        )
        model.config.use_cache = False
        return model

    def convert(self, cfg):
        import subprocess

        adapter = self.root.parent / str(cfg["source"]) / "best"
        report = json.loads((adapter / "report.json").read_bytes())
        if (
            report["adapter_sha256"] != cfg["adapter_sha256"]
            or report["config"]["revision"] != cfg["revision"]
        ):
            raise ValueError("Unexpected adapter")
        output = self.root / "model.gguf"
        if not output.exists():
            self.write(dict(steps=0, total=1))
            if cfg.get("quant"):
                if cfg["quant"] not in ("Q4_K_M", "Q5_K_M", "Q8_0"):
                    raise ValueError("Unsupported quantization")
                original = self.root.parent / str(int(cfg["original"])) / "model.gguf"
                with original.open("rb") as source:
                    if (
                        hashlib.file_digest(source, "sha256").hexdigest()
                        != cfg["original_sha"]
                    ):
                        raise ValueError("GGUF checksum mismatch")
                tmp = self.root / "partial.gguf"
                binary = (
                    Path.home()
                    / ".unsloth/llama.cpp/build/bin/Release/llama-quantize.exe"
                )
                command = [str(binary), str(original), str(tmp), cfg["quant"]]
            else:
                command = [
                    sys.executable,
                    "export_gguf.py",
                    str(adapter),
                    str(output),
                    "--base",
                    self.source,
                ]
            with subprocess.Popen(command) as proc:
                while proc.poll() is None:
                    if (self.root / "cancel").exists():
                        proc.terminate()
                        raise SystemExit(42)
                    time.sleep(0.5)
                if proc.returncode:
                    raise RuntimeError("Conversion failed")
            if cfg.get("quant"):
                tmp.replace(output)
        with output.open("rb") as f:
            if f.read(4) != b"GGUF":
                raise ValueError("Wrong GGUF signature")
            f.seek(0)
            checksum = hashlib.file_digest(f, "sha256").hexdigest()
        self.write(
            dict(
                steps=1,
                total=1,
                checksum=checksum,
                mib=output.stat().st_size // 1024**2,
            )
        )

    def evaluate(self, cfg, rows):
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        adapter = self.root.parent / str(cfg["source"]) / "best"
        if (
            hashlib.sha256(
                (adapter / "adapter_model.safetensors").read_bytes()
            ).hexdigest()
            != cfg["adapter_sha256"]
        ):
            raise ValueError("Adapter checksum mismatch")
        tokenizer = AutoTokenizer.from_pretrained(self.source)
        base = (
            self.quantized()
            if cfg["engine"] in ("qlora", "unsloth4")
            else AutoModelForCausalLM.from_pretrained(
                self.source, dtype=torch.float16, use_safetensors=True
            ).cuda()
        )
        model = PeftModel.from_pretrained(base, adapter).eval()

        @torch.inference_mode()
        def score(label, offset):
            total = correct = tokens = matches = generated = truncated = 0
            for i, row in enumerate(rows, 1):
                self.check()
                x, y = encode_dialogue(tokenizer, row, cfg["max_length"])
                target = torch.tensor([y], device="cuda")
                out = model(
                    input_ids=torch.tensor([x], device="cuda"),
                    labels=target,
                    use_cache=False,
                )
                count = (target[:, 1:] != -100).sum().item()
                if not count or not torch.isfinite(out.loss):
                    raise ArithmeticError
                total += out.loss.item() * count
                correct += (out.logits[:, :-1].argmax(-1) == target[:, 1:]).sum().item()
                tokens += count
                del out
                if row[-1]["role"] == "assistant":
                    prompt = tokenizer.apply_chat_template(
                        row[:-1], add_generation_prompt=True, tokenize=False
                    )
                    inputs = tokenizer(
                        prompt, return_tensors="pt", add_special_tokens=False
                    ).to("cuda")
                    room = (
                        model.config.max_position_embeddings - inputs.input_ids.shape[1]
                    )
                    if room < 1:
                        raise ValueError("No room for completion")
                    limit = min(96, room)
                    sequence = model.generate(
                        **inputs,
                        do_sample=False,
                        max_new_tokens=limit,
                        pad_token_id=tokenizer.eos_token_id,
                    )
                    answer = sequence[0, inputs.input_ids.shape[1] :]
                    prediction = tokenizer.decode(answer, skip_special_tokens=True)
                    generated += 1
                    truncated += int(
                        len(answer) == limit
                        and answer[-1].item() != tokenizer.eos_token_id
                    )
                    matches += int(
                        " ".join(prediction.split())
                        == " ".join(row[-1]["content"].split())
                    )
                    del sequence
                self.write(dict(stage=label, steps=offset + i))
            return dict(
                loss=total / tokens,
                accuracy=correct / tokens,
                tokens=tokens,
                matches=matches,
                generated=generated,
                truncated=truncated,
            )

        with model.disable_adapter():
            before = score("base", 0)
        after = score("adapter", len(rows))
        self.write(
            dict(steps=2 * len(rows), base=before, adapter=after, count=len(rows))
        )


def main(root):
    rt = Runtime(root)
    cfg = json.loads((root / "config.json").read_text())
    from .catalog import download, folder

    if cfg.get("kind") == "download":
        return download(cfg["model"], rt)
    rt.source = str(folder(cfg["model"], cfg["revision"]).resolve())
    if Path(rt.source, "revision.txt").read_text().strip() != cfg["revision"]:
        raise ValueError("Wrong base revision")
    if cfg.get("kind") == "gguf":
        return rt.convert(cfg)
    if cfg["engine"] in ("unsloth", "unsloth4") and not cfg.get("source"):
        import unsloth  # noqa: F401
    splits = {}
    for name, digest in cfg["sha256"].items():
        data = (root / (name + ".jsonl")).read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError("Split checksum mismatch")
        splits[name] = [json.loads(line)["messages"] for line in data.splitlines()]
    rt.check()
    if cfg.get("source"):
        rt.evaluate(cfg, splits["test"])
    else:
        points = sorted((root / "best-checkpoints").glob("epoch-*/state.pt"))
        resume = points[-1].parent if points else None
        report = train_adapter(cfg, splits, root / "best", resume=resume, local=rt)
        save_result(root / "best", report)


def lease_alive(path):
    try:
        return time.time() - path.stat().st_mtime < 60
    except FileNotFoundError:
        return False


if __name__ == "__main__":
    import os
    import threading

    def watch_supervisor():
        # Blocking reads on Windows stdin interfere with NumPy DLL loading.
        lease = Path(os.environ["DS_TRAIN_LEASE"])
        while lease_alive(lease):
            time.sleep(2)
        os._exit(43)

    threading.Thread(target=watch_supervisor, daemon=True).start()
    main(Path(sys.argv[1]))
