"""Second opinion: no candidate result, expected value or reference code."""

import ast
import json

from . import python_blind as llm

SYSTEM = """Predict the exact return value of this Python function call based only on the given problem. Answer in JSON with key value containing a Python literal as a string. Quote string results with single quotes inside the value. Use True, False, None, integers, lists, tuples or dicts as appropriate. If ambiguous return UNKNOWN. No code, no explanation. /no_think"""


def question(row, check):
    call = ast.parse(check["test"]).body[0].test.left
    return row["question"] + "\nCall: " + ast.unparse(call)


def prompts(rows):
    return [question(row, check) for row in rows for check in row["checks"]]


def predict(name, rows, progress=None):
    return llm.generate(name, prompts(rows), SYSTEM, progress, literal=True)


def literal(out):
    try:
        if out["stop"] != "stop":
            return None
        raw = json.loads(out["raw"])["value"]
        if not isinstance(raw, str) or not 0 < len(raw) <= 500:
            return None
        value = ast.literal_eval(raw)
        text = repr(value)
        if ast.literal_eval(text) != value:
            return None
        return text
    except (TypeError, ValueError, SyntaxError, KeyError, RecursionError):
        return None


def agrees(check, prediction):
    if prediction is None:
        return False
    expected = ast.literal_eval(ast.parse(check["test"]).body[0].test.comparators[0])
    return ast.literal_eval(prediction) == expected


LABELS = {
    "consistent": "Согласие",
    "reference": "Подозрение на ошибку эталона",
    "test": "Проверить ожидание теста",
    "ambiguous": "Неоднозначное условие",
    "unknown": "Нет ответа второй модели",
    "runtime": "Ограничение среды",
}


def classify(check, prediction, alternate):
    if check["error"] in {
        "Fuel",
        "Trap",
        "Exit",
        "MemoryError",
        "NoResult",
        "BadResult",
        "ModuleNotFoundError",
        "ImportError",
    }:
        return "runtime"
    if prediction is None:
        return "unknown"
    if agrees(check, prediction):
        return "consistent" if check["valid"] else "reference"
    if not check["valid"] and alternate:
        return "test"
    return "ambiguous"


def report(selected, rows, outputs, blind=None):
    from collections import Counter

    from . import python_lab as lab
    from .formats import Problem
    from .python_review import passed

    if len(outputs) != sum(len(r["checks"]) for r in rows):
        raise Problem("Неполный набор прогнозов.")
    it = iter(outputs)
    records = []
    cases = []
    for (revision, s), row in zip(selected, rows, strict=True):
        if (row["task"], row["question"], row["item"]) != (
            s["task_id"],
            s["text"],
            revision.item_id,
        ):
            raise Problem("Изменился состав выборки.")
        tests = list(s["test_list"])
        checks = []
        for original in row["checks"]:
            pred = literal(next(it))
            alt = None
            if (
                pred is not None
                and not original["valid"]
                and not agrees(original, pred)
            ):
                alt = len(tests)
                tests.append(
                    "assert "
                    + question(row, original).rsplit("Call: ", 1)[1]
                    + " == "
                    + pred
                )
            checks.append(dict(original, prediction=pred, alt=alt, index=len(tests)))
            tests.append(original["test"])
        cases.append(
            dict(code=lab.code(revision), setup=s["test_setup_code"], tests=tests)
        )
        records.append(
            dict(
                item=revision.item_id,
                revision=revision.pk,
                task=s["task_id"],
                question=s["text"],
                checks=checks,
                base=len(s["test_list"]),
            )
        )
    counts = Counter()
    for rec, out in zip(records, lab.solve(cases), strict=True):
        results = out["results"]
        rec["baseline"] = sum(map(passed, results[: rec["base"]]))
        for c in rec["checks"]:
            idx = c.pop("alt")
            c["actual"] = results[c.pop("index")]
            c["ok"] = passed(c["actual"])
            c["alternative_passed"] = passed(results[idx]) if idx is not None else None
            c["category"] = classify(
                c, c["prediction"], c["alternative_passed"] and not c["ok"]
            )
            counts[c["category"]] += 1
    if blind:
        supplementary = []
        linked = []
        for rec, (_, s) in zip(records, selected, strict=True):
            if not rec["checks"]:
                continue
            answer = blind[rec["task"]]
            linked.append((rec, answer))
            supplementary.append(
                dict(
                    code=answer["code"],
                    setup=s["test_setup_code"],
                    tests=[c["test"] for c in rec["checks"]],
                )
            )
        for (rec, answer), out in zip(linked, lab.solve(supplementary), strict=True):
            rec["blind_baseline"] = answer["ok"]
            for c, x in zip(rec["checks"], out["results"], strict=True):
                c["blind"] = x
    return dict(
        rows=records,
        counts=dict(counts),
        total=len(outputs),
        covered=sum(bool(r["checks"]) for r in records),
        mbpp=lab.bank_hash(s["task_id"] for _, s in selected),
    )
