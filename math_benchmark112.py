"""Score the frozen pilot, previous paired mutations, new controls, and blind model runs."""

import csv
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

from math_controls import cases
from studio.math_lab import comparable
from studio.math_verify import verify, visible

ROOT = Path("private/math112")
OLD = Path("private/math111")
MODELS = ["1.5B", "4B", "7B"]
# Reference answers independently established at stage 11. Never imported into the verifier.
REFERENCE = """430 5 10 760 230 110 57600 200 60 65
9.01 144 3 2000 80 1 9 4 600 275
4 4 1360 56 57 936 318 280 768 8
6 270 86 4500 680 12500 2 30% 40000 39
63 200 1450 15 6 30 12 30 240 4
18 15 1 46 6 1 -72 0 9 288
245 12 81 -3 -1/2 8 3 45 4 pi/6
5 48 26 sqrt(2) 2 334 -3/2 5/2 (-1,35/12) -1
1/24 3/2 16 (1-sqrt(2))/2 10 225 6 21 16 81/pi
4 15 22 49 4 27 42 15 [3/4,1] -48""".split()


def challenge():
    # Additional paired prompts, deliberately not used as parser fixtures.
    return [
        ("limits", "Solve 5x-7<13", "(-inf,4)", "(-inf,4]"),
        ("limits", "Find the solution set for 4x ≥ 16", "[4,inf)", "(4,inf)"),
        ("system", "Find y: 3x+y=11, x-y=1", "2", "3"),
        ("system", "Решите систему: 4x+y=17, x+y=8", "(3,5)", "(5,3)"),
        ("roots", "Solve x^2-13x+42=0", "{6,7}", "{6,8}"),
        ("roots", "Solve (x-4)^2=0", "4", "5"),
        (
            "probability",
            "A die is fair. What is the probability of rolling a prime?",
            "1/2",
            "1/3",
        ),
        (
            "probability",
            "A bag contains 9 white balls and 3 black balls. What is the probability of drawing a black ball?",
            "1/4",
            "3/4",
        ),
        ("units", "Convert 1500 g to kg", "1.5 kg", "1.5 g"),
        ("units", "Сколько секунд в двух минутах?", "120", "12"),
        ("units", "Convert 7.5 m² to cm²", "75000 cm²", "750 cm²"),
        (
            "area",
            "Найдите площадь треугольника с основанием 7 см и высотой 6 см",
            "21 см²",
            "42 см²",
        ),
        (
            "area",
            "A rectangle measures 8 m by 12 m. What is its area?",
            "96 m²",
            "40 m²",
        ),
        ("volume", "Volume of a sphere with radius 6 cm", "288*pi cm³", "144*pi cm³"),
        ("volume", "A cube has 4 cm edges. Compute its volume.", "64 cm³", "16 cm³"),
        (
            "chain",
            "Check the result",
            r"\(8 \times 9 = 72\) \(72/2=36\) \boxed{36}",
            r"\(8 \times 9 = 71\) \(72/2=36\) \boxed{36}",
        ),
        (
            "chain",
            "Verify the last step",
            "9+12=21" + r" \boxed{21}",
            "9+12=21" + r" \boxed{22}",
        ),
        ("arithmetic", "Вычислите (33+47)/4", "20", "22"),
        ("arithmetic", "Compute 3/7+2/5", "29/35", "5/12"),
        ("text", "A pack has 18 pencils. How many pencils in five packs?", "90", "75"),
    ]


def source():
    raw = (OLD / "source.json").read_bytes()
    assert (
        hashlib.sha256(raw).hexdigest()
        == "30d0d68a695e77f246c19d57f27beb8745e35ef22291395dd1e1836c2ad53ed5"
    )
    return json.loads(raw)


def records():
    for i, (x, ref) in enumerate(zip(source(), REFERENCE, strict=True), 1):
        q, a = [v["content"] for v in x["data"]]
        yield ("HF", i, q, a, i in (11, 27), ref)
    for line in (OLD / "lmstudio_vote.jsonl").read_text(encoding="utf8").splitlines():
        v = json.loads(line)
        if v["case"] >= 0:
            continue
        i = -v["case"]
        q, a = [z["content"] for z in source()[i - 1]["data"]]
        changed = visible(a).split("\\boxed")[0] + r"\boxed" + v["changed"]
        yield ("boxed", i, q, changed, True, REFERENCE[i - 1])
    for label, items in [("paired", cases(93271)), ("transfer", challenge())]:
        for i, (_k, q, good, bad) in enumerate(items, 1):
            for invalid, ans in enumerate((good, bad)):
                yield (label, i, q, ans, bool(invalid), good)


def compare():
    stats = {}
    data = []
    for group, i, q, a, bad, ref in records():
        start = time.perf_counter()
        r = verify(q, a)
        counts = stats.setdefault(group, Counter())
        counts["total"] += 1
        counts[r["state"]] += 1
        counts["steps"] += len(r["steps"])
        counts["bad_steps"] += r["bad_steps"]
        counts[
            ("tp" if bad else "fp")
            if r["state"] == "conflict"
            else ("fn" if bad else "tn" if r["state"] != "unknown" else "abstain_good")
        ] += 1
        if r["draft"]:
            after = verify(q, r["draft"])
            counts["drafts"] += 1
            counts["rechecked"] += int(
                after["state"] in ("consistent", "verified")
                and r["proof"] == after["proof"]
            )
        data.append(
            dict(
                group=group,
                index=i,
                question=q,
                answer=visible(a),
                expected=ref,
                incorrect=bad,
                report=r,
                ms=round((time.perf_counter() - start) * 1000, 2),
            )
        )
    return stats, data


def blind():
    # Only parse whole answers. No matching a correct number buried in prose.
    refs = list(REFERENCE) + [g for k, q, g, b in cases(93271) if k != "steps"]
    questions = [x["data"][0]["content"] for x in source()] + [
        q for k, q, g, b in cases(93271) if k != "steps"
    ]
    result = {}
    for model in MODELS:
        f = ROOT / (model + ".jsonl")
        if not f.exists():
            continue
        for line in f.read_text(encoding="utf8").splitlines():
            v = json.loads(line)
            i = v["i"]
            ref = refs[i - 1]
            pred = v.get("answer", "")
            if i <= 100:
                kind = {79: "point", 99: "interval"}.get(i, "")
                expected = comparable(ref, kind)
                assert expected is not None, (i, ref)
                n = comparable(pred, kind)
                correct = expected == n
            else:
                r = verify(questions[i - 1], ref)
                kind = r["method"]
                n = comparable(pred, kind, r.get("unit", ""))
                correct = n is not None and str(n) == r["final"]
            result.setdefault(i, {})[model] = dict(
                answer=pred,
                error=v.get("error", ""),
                parsed=n is not None,
                correct=bool(correct),
            )
    return result


def save():
    stats, data = compare()
    results = blind()
    for i, modelset in results.items():
        for model, r in modelset.items():
            c = stats.setdefault(
                model + ("_HF" if i <= 100 else "_controls"), Counter()
            )
            c["total"] += 1
            c["parsed"] += int(r["parsed"])
            c["match"] += int(r["correct"])
    print(json.dumps(stats, ensure_ascii=False))
    out = Path("evidence/stage11_2")
    out.mkdir(exist_ok=True, parents=True)
    (out / "metrics.json").write_text(json.dumps(stats, indent=2), encoding="utf8")
    (ROOT / "report.json").write_text(
        json.dumps(dict(stats=stats, rows=data, blind=results), ensure_ascii=False),
        encoding="utf8",
    )
    with (ROOT / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(
            [
                "Набор",
                "№",
                "Внесена или известна ошибка",
                "Метод",
                "Вердикт",
                "Эталон",
                "Итог",
                "Расчёт",
                "Шаги",
                "Ошибки в шагах",
                *MODELS,
            ]
        )
        for x in data:
            r = x["report"]
            votes = results.get(x["index"], {}) if x["group"] == "HF" else {}
            w.writerow(
                [
                    x["group"],
                    x["index"],
                    x["incorrect"],
                    r["method"],
                    r["state"],
                    "'" + x["expected"],
                    "'" + r["final"],
                    "'" + r["proof"],
                    len(r["steps"]),
                    r["bad_steps"],
                    *["'" + votes.get(m, {}).get("answer", "") for m in MODELS],
                ]
            )
    return data, stats, results


if __name__ == "__main__":
    save()

