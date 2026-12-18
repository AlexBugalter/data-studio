import hashlib
import json
from pathlib import Path

import pytest
from django.contrib.auth.models import User

from studio import (
    builds,
    jobs,
    services,
)
from studio import python_oracle as oracle
from studio import python_quality as qc
from studio import python_rules as rules
from studio.checks import encode
from studio.models import Job, Project, PythonVerdict
from studio.planning import live
from studio.preparation import pair


def test_prediction():
    row = {"question": "secret-free problem"}
    test = dict(
        test="assert f('input') == 'hidden'", valid=False, error="AssertionError"
    )
    assert oracle.question(row, test) == "secret-free problem\nCall: f('input')"
    for raw in ["exec('x')", "UNKNOWN", "answer is 1"]:
        assert (
            oracle.literal(dict(raw=json.dumps(dict(value=raw)), stop="stop")) is None
        )
    assert oracle.literal(dict(raw='{"value":"None"}', stop="stop")) == "None"
    assert oracle.classify(test, None, None) == "unknown"
    assert oracle.classify(test, "'hidden'", False) == "reference"
    assert oracle.classify(test, "'other'", True) == "test"
    assert oracle.classify(test, "'other'", False) == "ambiguous"
    assert oracle.classify(dict(test, error="Fuel"), None, None) == "runtime"


def test_rules():
    assert rules.reference(605, [1]) is False
    assert rules.reference(605, [2]) is True
    assert rules.reference(605, [9]) is False
    assert rules.reference(608, [4]) == 15
    assert rules.reference(692, [10]) == 0
    assert rules.reference(681, [1]) is None
    assert rules.reference(605, [10**10]) is None
    assert rules.reference(697, [[0, 1, 2]]) == 2
    assert not rules.verdict(605, "assert prime_num(2)==1")["valid"]


@pytest.fixture
def group(db, client):
    p = Project.objects.create(name="QC")
    u, v = [User.objects.create_user(i) for i in ("editor", "reviewer")]
    p.editors.add(u)
    p.reviewers.add(v)
    client.force_login(u)

    def post(op, **kw):
        return client.post("/python/quality/", dict(op=op, project=p.pk, **kw))

    return p, u, v, post


@pytest.mark.skipif(not Path(".cache/python-wasi.zip").exists(), reason="install WASI")
def test_workflow(group, client, monkeypatch):
    p, u, v, post = group
    s = dict(
        task_id=605,
        text="Check primality.",
        test_list=["assert prime_num(3)==True"],
        test_setup_code="",
    )
    monkeypatch.setattr(qc.review.lab, "catalog", lambda: {s["text"]: s})
    services.ingest(
        p,
        u,
        "MBPP",
        "owner",
        "sft",
        encode(pair(s["text"], "def prime_num(n):return True")).encode(),
    )
    row = services.current(p).get()
    audit = Job.objects.create(
        project=p,
        author=u,
        kind="pyreview",
        status="done",
        args=dict(mode="audit", models=["Qwen3-4B"], revisions=[row.pk]),
        result=dict(
            rows=[
                dict(
                    item=row.item_id,
                    task=605,
                    question=s["text"],
                    checks=[
                        dict(
                            test="assert prime_num(4) == False",
                            error="AssertionError",
                            valid=False,
                        )
                    ],
                )
            ]
        ),
    )
    monkeypatch.setattr(
        oracle,
        "predict",
        lambda name, rows: [dict(raw='{"value":"False"}', stop="stop")],
    )
    assert post("start", source=audit.pk, model="Qwen3-4B").status_code == 200
    resp = post("start", source=audit.pk, model="Qwen2.5-Math-1.5B")
    j = jobs.run_one()
    assert j.status == "done", j.result
    assert client.get(resp.url + "&task=605").context["case"]["status"] == "defect"
    assert len(client.get(resp.url + "&download=tests").json()["rows"]) == 1
    fields = dict(run=j.pk, task=605, position=0, comment="check", last=0)
    assert post("pending", **fields).status_code == 302
    assert post("accept", **fields).status_code == 200
    assert PythonVerdict.objects.count() == 1
    assert client.get(resp.url + "&download=tests").json()["rows"] == []
    rerun = post("refresh", run=j.pk)
    assert rerun.status_code == 302
    assert jobs.run_one().status == "done"
    assert client.get(rerun.url + "&download=tests").json()["rows"] == []
    client.force_login(v)
    assert client.get(resp.url).status_code == 403
    client.force_login(u)
    services.revoke(p, u, row.item.batch.source_id)
    assert (
        client.get(resp.url + "&download=report")
        .headers["Content-Type"]
        .startswith("text/html")
    )


def test_filtered_release(group, client, monkeypatch, tmp_path):
    p, u, v, post = group
    data = [
        pair(hashlib.sha256(str(i).encode()).hexdigest()[:20], f"Example answer {i}.")
        for i in range(40)
    ]
    services.ingest(p, u, "SFT", "Team", "sft", "\n".join(map(encode, data)).encode())
    b = builds.create(p, u, 15, "Release")
    for x in builds.assess(b, live(p))["queue"]:
        services.process(
            p, v, x["item"], x["version"], "accept" if x["split"] else "reject"
        )
    b = builds.release(p, u, b.pk)
    ids = [e["revision"] for e in b.manifest["rows"] if e["split"] == "train"]
    ids += [e["revision"] for e in b.manifest["rows"] if e["split"] != "train"]
    assert len(ids) > 2 and len(ids) == 40
    rows = [
        dict(
            revision=rid,
            task=605,
            baseline=int(i != 1),
            base=1,
            checks=[
                dict(test="assert prime_num(2) == True", category="consistent", ok=True)
            ],
        )
        for i, rid in enumerate(ids)
    ]
    job = Job.objects.create(
        project=p,
        author=u,
        kind="pyquality",
        status="done",
        args=dict(revisions=ids),
        result=dict(mbpp=qc.review.lab.DIGEST, rows=rows),
    )
    current = {r.pk: r for r in services.current(p)}
    monkeypatch.setattr(
        qc.review, "dataset", lambda p, ids: [(current[i], {}) for i in ids]
    )
    resp = post("train", run=job.pk, build=b.pk)
    assert (
        resp.status_code == 200
        and resp.headers["X-Content-SHA256"] == hashlib.sha256(resp.content).hexdigest()
    )
    assert set(resp.content.decode().splitlines()) == {
        encode(current[e["revision"]].data)
        for e in b.manifest["rows"]
        if e["split"] == "train" and e["revision"] != ids[1]
    }
    from studio import local
    from studio.models import LocalTask

    monkeypatch.setattr(local, "directory", lambda task: tmp_path)
    path = tmp_path / "model.gguf"
    path.write_bytes(b"test weights")
    task = LocalTask.objects.create(
        project=p,
        author=u,
        build=b,
        status="done",
        config=dict(kind="gguf"),
        progress=dict(checksum=hashlib.sha256(path.read_bytes()).hexdigest()),
    )
    file, holdout = qc.review.gguf(p, task.pk)
    assert file == path and holdout == {
        x["revision"] for x in b.manifest["rows"] if x["split"] == "test"
    }
    assert holdout
    path.write_bytes(b"changed")
    with pytest.raises(qc.Problem):
        qc.review.gguf(p, task.pk)
    builds.withdraw(p, u, b.pk)
    assert post("train", run=job.pk, build=b.pk).status_code == 404


def test_compare(group, monkeypatch):
    p, u, v, post = group
    monkeypatch.setattr(qc.review, "dataset", lambda *a: [])
    result = dict(
        mbpp="sha",
        system="prompt",
        temperature=0,
        seed=1,
        limit=448,
        prompts_sha256="Q",
        rows=[dict(task=i, answers=[dict(ok=i < 2), dict(ok=i > 0)]) for i in range(4)],
    )
    a = Job.objects.create(
        project=p,
        author=u,
        kind="pyreview",
        status="done",
        args=dict(models=["a", "b"], mode="bench", revisions=[]),
        result=result,
    )
    c = qc.compare(p, a.pk, a.pk, 0, 1)
    assert c["delta"] == 25 and c["gained"] == [2, 3] and c["lost"] == [0]
    b = Job.objects.create(
        project=p,
        author=u,
        kind="pyreview",
        status="done",
        args=a.args,
        result=dict(result, seed=5),
    )
    with pytest.raises(qc.Problem):
        qc.compare(p, a.pk, b.pk, 0, 1)
