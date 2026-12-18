from pathlib import Path

import pytest
from django.contrib.auth.models import User

from studio import jobs, services
from studio import python_review as review
from studio import python_tasks as tasks
from studio.checks import encode
from studio.formats import Problem
from studio.models import Job, Project, Proposal
from studio.preparation import pair

SPEC = dict(
    task_id=1,
    text="Compute increment",
    code="def inc(x):return x+1 # secret",
    test_setup_code="",
    test_list=["assert inc(105)==106", "assert inc(8)==9", "assert inc(1)==2"],
)
BAD = "def inc(x):return x"
GOOD = "def inc(x):return x+1"


def test_blind_prompt():
    assert tasks.prompt(SPEC) == "Compute increment\nRequired interface: inc(arg1)"
    assert tasks.extract("intro\n```python\n" + GOOD + "\n```\nother") == GOOD
    assert tasks.metrics("for x in a:\n for y in b: pass")["loops"] == 2
    assert tasks.metrics("def !")["loops"] is None


def test_edges():
    raw = "assert inc(105)==106\nassert inc(0)==1\nassert inc(0) == 1\nassert inc(f())==1\nassert unknown(3)==2\nassert inc(2)==3; print(2)\nassert inc(-2)==-1"
    assert tasks.edges(SPEC, raw) == ["assert inc(0) == 1", "assert inc(-2) == -1"]


@pytest.fixture
def project(db, client, monkeypatch):
    p = Project.objects.create(name="PyBench")
    u = User.objects.create_user("user")
    p.editors.add(u)
    client.force_login(u)
    services.ingest(
        p, u, "fixture", "test", "sft", encode(pair(SPEC["text"], BAD)).encode()
    )
    r = services.current(p).get()
    monkeypatch.setattr(review.lab, "catalog", lambda: {SPEC["text"]: SPEC})
    monkeypatch.setattr(review.llm, "weights", lambda name: Path(__file__))
    monkeypatch.setattr(review.llm, "EXE", Path(__file__))

    def generate(name, prompts, system):
        assert "secret" not in str(prompts) and "105" not in str(prompts)
        raw = (
            "assert inc(0)==1\nassert inc(2)==5"
            if system == review.EDGE
            else GOOD
            if name == "Qwen3-4B"
            else BAD
        )
        return [dict(raw=raw, stop="stop", tokens=10)]

    monkeypatch.setattr(review, "generate", generate)

    def post(mode, **kw):
        return client.post(
            "/python/review/",
            dict(
                mode=mode,
                project=p.pk,
                revision=r.pk,
                first=kw.pop("first", "Qwen3-4B"),
                **kw,
            ),
        )

    return p, u, r, post


@pytest.mark.skipif(not Path(".cache/python-wasi.zip").exists(), reason="install WASI")
def test_comparison(project, client):
    p, u, r, post = project
    assert post("bench", second="Qwen3-4B").status_code == 200
    assert not Job.objects.exists()
    resp = post("bench", second="Qwen2.5-Math-1.5B")
    job = jobs.run_one()
    assert job.status == "done", job.result
    assert job.result["counts"]["first"] == 1
    assert client.get(resp.url + "&download=1").json()["summary"][0]["rate"] == 100
    assert client.get(resp.url).status_code == 200
    assert post("edges", source=job.pk, side=1).status_code == 302
    edge = jobs.run_one()
    assert [(x["valid"], x["ok"]) for x in edge.result["checks"]] == [
        (True, False),
        (False, False),
    ]
    assert post("fix", source=job.pk, side=1).status_code == 302
    fixed = jobs.run_one()
    assert fixed.result["after"]["ok"]
    with pytest.raises(Problem):
        review.draft(p, u, fixed)
    assert not Proposal.objects.exists()
    assert services.current(p).get().pk == r.pk
    services.revoke(p, u, r.item.batch.source_id)
    assert (
        client.get(resp.url + "&download=1")
        .headers["Content-Type"]
        .startswith("text/html")
    )


@pytest.mark.skipif(not Path(".cache/python-wasi.zip").exists(), reason="install WASI")
def test_proposal(project, client):
    p, u, r, post = project
    assert post("fix").status_code == 302
    j = jobs.run_one()
    assert j.status == "done", j.result
    for _ in range(2):
        assert post("draft", job=j.pk).status_code == 302
    obj = Proposal.objects.get()
    assert (
        obj.status == "pending"
        and obj.original_id == r.pk
        and obj.payload["answer"] == GOOD
    )
    assert services.current(p).get().pk == r.pk
    assert client.get("/prep/?status=pending").status_code == 200


def test_denied(project, client):
    p, u, r, post = project
    other = Project.objects.create(name="other")
    job = Job.objects.create(project=other, author=u, kind="pyreview")
    assert client.get(f"/python/review/?job={job.pk}").status_code == 404
    reviewer = User.objects.create_user("readonly")
    p.reviewers.add(reviewer)
    client.force_login(reviewer)
    assert client.get("/python/review/").status_code == 403


@pytest.mark.skipif(not Path(".cache/python-wasi.zip").exists(), reason="install WASI")
def test_audit(project, client):
    p, u, r, post = project
    resp = post("audit")
    j = jobs.run_one()
    assert j.result["covered"] == 1 and j.result["disputed"] == 1
    assert client.get(resp.url + "\u0026filter=suspect").status_code == 200
    assert post("fix", extra="assert inc(3)==4").status_code == 200
    assert post("fix", extra="assert inc(3)==4", confirmed="on").status_code == 302
    result = jobs.run_one().result
    assert result["after"]["success"] == 4 and not result["before"]["ok"]
