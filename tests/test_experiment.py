import json

import pytest

from experiment import OUT, PLAN, generate, grade, score


def test_blinded_scoring():
    plan = json.loads(PLAN.read_bytes())
    calls = []

    def fake(messages, model):
        calls.append(messages)
        return dict(
            answer="Dog." if len(messages) > 2 else "dog", tokens=len(messages), ms=5
        )

    rows = generate(plan, [("animals", "собака", "Dog.")], fake)
    assert len(calls[0]) == 2 and len(calls[1]) == 8
    assert all(m["content"] != "Dog." for c in calls for m in c)
    result = score(rows)
    assert result["baseline"]["tokens_per_success"] is None
    assert result["few_shot"]["tokens_per_success"] == 8
    assert result["pairs"]["wins"] == 1
    rows[0]["key"].reverse()
    rows[0]["answers"].reverse()
    assert score(rows) == result
    assert grade("Wolf.", "Dog.") == "other"
    with pytest.raises(ValueError):
        generate(plan, [("animals", "кошка", "Cat.")], fake)


@pytest.mark.parametrize("split", ["validation", "test"])
def test_replay(split):
    data = json.loads((OUT / f"{split}.json").read_bytes())
    assert score(data["rows"]) == data["metrics"]
    assert len(data["rows"]) == (20 if split == "validation" else 5)
    for row in data["rows"]:
        assert row["answers"] == [row["usage"][k]["answer"] for k in row["key"]]
