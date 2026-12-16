import io
import json
from pathlib import Path

import jsonlines
import pytest
from django.contrib.auth.models import User
from django.core.exceptions import PermissionDenied

from studio.checks import BLOCKED
from studio.models import Batch, Event, Project
from studio.services import Problem, current, download, ingest, process, publish, revoke

pytestmark = pytest.mark.django_db
root = Path("samples")


@pytest.fixture
def loaded():
    p = Project.objects.create(name="Pilot")
    e = User.objects.create(username="editor")
    r = User.objects.create(username="reviewer")
    p.editors.add(e)
    p.reviewers.add(r)
    for key in ["main", "evaluation", "revoke"]:
        args = (
            p,
            e,
            key,
            "demo",
            "eval" if key == "evaluation" else "sft",
            (root / f"{key}.jsonl").read_bytes(),
        )
        assert ingest(*args)[1]
        assert not ingest(*args)[1]
    assert Batch.objects.count() == 3
    return p, e, r


def test_flow(loaded, tmp_path, caplog):
    p, e, r = loaded
    rows = list(current(p))
    assert len(rows) == 50
    assert [x.item.issue for x in rows[25:35]] == ["duplicate"] * 5 + ["similar"] * 5
    assert [x.item.related_id for x in rows[25:35]] == [x.item_id for x in rows[:5]] * 2
    with pytest.raises(Problem):
        publish(p, e)
    for i, rev in enumerate(rows):
        if i == 40:
            rev.data[1]["role"] = "assistant"
        elif i == 41:
            rev.data[1]["content"] = "Четыре."
        elif i == 42:
            rev.data.insert(0, dict(role="system", content="Ответь кратко."))
        elif i == 43:
            process(p, r, rev.item_id, 1, "accept")
            rev.data[1]["content"] = "Рим — столица Италии."
        if i in range(40, 44):
            rev = process(p, e, rev.item_id, 1, "edit", rev.data)
            assert rev.number == 2 and not hasattr(rev, "decision")
            assert rev.item.revisions.count() == 2
            with pytest.raises(Problem):
                process(p, e, rev.item_id, 1, "edit", rev.data)
        process(
            p,
            r,
            rev.item_id,
            rev.number,
            "reject" if rev.item.issue in BLOCKED else "accept",
        )
    a = publish(p, e)
    payload = download(p, e, a.pk)
    assert publish(p, e).digest == a.digest
    with jsonlines.Reader(io.BytesIO(payload)) as reader:
        parsed = list(reader)
    assert len(parsed) == len(a.manifest) == 35
    assert all(set(d) == {"messages"} for d in parsed)
    assert parsed[30]["messages"][1]["role"] == "assistant"
    assert parsed[31]["messages"][1]["content"] == "Четыре."
    assert parsed[32]["messages"][0]["role"] == "system"
    for row in rows[44:49]:
        assert {"messages": row.data} not in parsed
    logs = caplog.text + str(list(Event.objects.values()))
    for secret in json.loads((root / "sentinels.json").read_text(encoding="utf8")):
        assert secret not in payload.decode() + logs
    revoke(p, e, rows[-1].item.batch.source_id)
    with pytest.raises(PermissionDenied):
        download(p, e, a.pk)
    assert len(publish(p, e).manifest) == 34


def test_limits(loaded):
    p, e, r = loaded
    rev = current(p).first()
    with pytest.raises(PermissionDenied):
        process(p, e, rev.item_id, 1, "accept")
    p.reviewers.add(e)
    with pytest.raises(Problem):
        process(p, e, rev.item_id, 1, "accept")
    with pytest.raises(PermissionDenied):
        publish(p, r)
    for row in list(current(p))[35:41]:
        with pytest.raises(Problem):
            process(p, r, row.item_id, 1, "accept")
    rev.data[0]["content"] = "test01@example.invalid"
    with pytest.raises(Problem):
        process(p, e, rev.item_id, 1, "edit", rev.data)
    for raw in (b"", b"\xff", b" " * 1000001):
        with pytest.raises(Problem):
            ingest(p, e, "new", "owner", "sft", raw)
