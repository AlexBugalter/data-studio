import json
from pathlib import Path

from studio.checks import parse


def test_contract():
    root = Path("samples")
    cases = json.loads((root / "expected.json").read_text(encoding="utf8"))
    assert len(cases) == 50
    for case in cases:
        raw = (
            (root / (case["source"] + ".jsonl"))
            .read_text(encoding="utf8")
            .splitlines()[case["line"] - 1]
        )
        data, issue, count = parse(raw)
        check = case["check"]
        expected = {"mask": "masked", "fix_role": "order"}.get(
            check,
            check if check in ["json", "empty", "role", "type", "missing"] else "",
        )
        assert issue == expected, case
        if check == "mask":
            assert count == 1
            assert all(
                s not in str(data)
                for s in json.loads(
                    (root / "sentinels.json").read_text(encoding="utf8")
                )
            )
        if check == "clean":
            assert data == json.loads(raw)["messages"]


def test_rescan():
    from studio.checks import encode

    for name in ("Иван Примеров", "[PERSON_1] Иван Примеров"):
        first, issue, n = parse(
            encode(
                [
                    dict(role="user", content="Меня зовут: " + name),
                    dict(role="assistant", content="Здравствуйте"),
                ]
            )
        )
        assert n == 1 and "Иван" not in str(first)
        assert parse(encode(first)) == (first, "", 0)
