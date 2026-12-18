"""Local, synthetic translation pilot. Only sends prompts to loopback."""

import hashlib
import json
import math
import random
import time
from http.client import HTTPConnection
from pathlib import Path

ROOT = Path(__file__).parent
PLAN = ROOT / "samples/pilot5.json"
OUT = ROOT / "evidence/stage5"


def ask(messages, model, *, port=1234, headers=None, max_tokens=24):
    connection = HTTPConnection("127.0.0.1", port, timeout=60)
    payload = dict(
        model=model, messages=messages, temperature=0, max_tokens=max_tokens, seed=1729
    )
    start = time.perf_counter()
    try:
        connection.request(
            "POST",
            "/v1/chat/completions",
            json.dumps(payload).encode(),
            {"Content-Type": "application/json", **(headers or {})},
        )
        response = connection.getresponse()
        if response.status != 200:
            raise RuntimeError(f"LM Studio HTTP {response.status}")
        data = json.load(response)
    finally:
        connection.close()
    if data["model"] != model:
        raise ValueError(data["model"])
    choice = data["choices"][0]
    return dict(
        answer=choice["message"]["content"].strip(),
        tokens=data["usage"]["total_tokens"],
        finish=choice["finish_reason"],
        ms=round(1000 * (time.perf_counter() - start), 2),
    )


def generate(plan, cases, infer=ask, *, seed=1729):
    prefix = [dict(role="system", content=plan["instruction"])]
    examples = []
    for word, answer in plan["train"].items():
        examples.extend(
            [dict(role="user", content=word), dict(role="assistant", content=answer)]
        )
    seen = set(plan["train"])
    for _, word, _ in cases:
        if word in seen:
            raise ValueError("Повтор между выборками")
        seen.add(word)
    rows = []
    rng = random.Random(seed)
    for index, (domain, word, expected) in enumerate(cases):
        pair = {}
        variants = ["baseline", "few_shot"]
        for arm in variants[:: 1 if index % 2 == 0 else -1]:
            messages = (
                prefix
                + (examples if arm == "few_shot" else [])
                + [dict(role="user", content=word)]
            )
            pair[arm] = infer(messages, plan["model"])
        rng.shuffle(variants)
        rows.append(
            dict(
                domain=domain,
                word=word,
                expected=expected,
                answers=[pair[k]["answer"] for k in variants],
                key=variants,
                usage=pair,
            )
        )
    return rows


def grade(answer, expected):
    if answer == expected:
        return "ok"
    if answer.strip(" .!?\"'").casefold() == expected[:-1].casefold():
        return "format"
    return "other"


def score(rows):
    # Grade the displayed pair before revealing which arm produced each answer.
    labels = [[grade(a, r["expected"]) for a in r["answers"]] for r in rows]
    for item, marks in zip(rows, labels, strict=True):
        item["grades"] = dict(zip(item["key"], marks, strict=True))
    result = {}
    for arm in ("baseline", "few_shot"):
        passed = sum(r["grades"][arm] == "ok" for r in rows)
        n = len(rows)
        p = passed / n
        z = 1.96
        center = p + z * z / (2 * n)
        delta = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
        tokens = sum(r["usage"][arm]["tokens"] for r in rows)
        times = sorted(r["usage"][arm]["ms"] for r in rows)
        result[arm] = dict(
            success=passed,
            n=n,
            rate=p,
            wilson95=[
                round((center + d) / (1 + z * z / n), 4) for d in (-delta, delta)
            ],
            tokens=tokens,
            tokens_per_success=round(tokens / passed, 2) if passed else None,
            ms_per_success=round(sum(times) / passed, 2) if passed else None,
            p95_ms=times[math.ceil(n * 0.95) - 1],
            errors={
                k: sum(r["grades"][arm] == k for r in rows) for k in ("format", "other")
            },
            by_domain={
                d: sum(r["domain"] == d and r["grades"][arm] == "ok" for r in rows)
                for d in sorted({r["domain"] for r in rows})
            },
        )
    diff = [
        int(r["grades"]["few_shot"] == "ok") - int(r["grades"]["baseline"] == "ok")
        for r in rows
    ]
    result["pairs"] = dict(
        wins=diff.count(1), ties=diff.count(0), losses=diff.count(-1)
    )
    return result


def run(split, output=OUT):
    raw = PLAN.read_bytes()
    plan = json.loads(raw)
    test = (ROOT / "samples/evaluation.jsonl").read_bytes()
    holdout = [
        ("перевод", m[0]["content"].split("«")[1].split("»")[0], m[1]["content"])
        for m in (json.loads(line)["messages"] for line in test.splitlines())
    ]
    validation = [
        (d, k, v) for d, words in plan["validation"].items() for k, v in words.items()
    ]
    if {x[1] for x in holdout} & (set(plan["train"]) | {x[1] for x in validation}):
        raise ValueError("Test overlaps development data")
    fingerprint = hashlib.sha256(raw + test).hexdigest()
    output.mkdir(parents=True, exist_ok=True)
    target = output / f"{split}.json"
    if target.exists():
        raise FileExistsError(target)
    if split == "test":
        previous = json.loads((output / "validation.json").read_bytes())
        if previous["fingerprint"] != fingerprint:
            raise ValueError("План изменён")
    rows = generate(plan, validation if split == "validation" else holdout)
    metrics = score(rows)
    a, b = metrics["baseline"], metrics["few_shot"]
    pick = (
        metrics["pairs"]["wins"] - metrics["pairs"]["losses"]
        >= plan["minimum_gain"] * len(rows)
        and metrics["pairs"]["losses"] <= plan["max_regressions"]
        and b["success"] > 0
        and (
            not a["success"]
            or b["tokens_per_success"]
            <= plan["max_token_ratio"] * a["tokens_per_success"]
        )
    )
    selected = (
        ("few_shot" if pick else "baseline")
        if split == "validation"
        else previous["selected"]
    )
    record = dict(
        fingerprint=fingerprint, selected=selected, metrics=metrics, rows=rows
    )
    temp = target.with_suffix(".tmp")
    temp.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf8")
    temp.rename(target)
    print(selected, metrics)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=["validation", "test"])
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    run(args.split, args.out)
