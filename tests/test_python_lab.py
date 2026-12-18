from pathlib import Path

import pytest
from django.contrib.auth.models import User

from studio import jobs, services
from studio import python_lab as lab
from studio.checks import encode
from studio.models import Job, Project
from studio.preparation import pair

runtime = pytest.mark.skipif(
    not Path(".cache/python-wasi.zip").exists(), reason="install CPython WASI"
)


@runtime
def test_wasi_isolation(monkeypatch):
    monkeypatch.setenv("DS_PRIVATE_CANARY", "hidden")
    cases = [
        ("def f():return 1", "assert f()==1", "OK"),
        ("def f():return 2", "assert f()==1", "AssertionError"),
        ("def bad(:", "assert True", "SyntaxError"),
        ("while True:pass", "assert True", "Fuel"),
        (
            "import os",
            "assert 'DS_PRIVATE_CANARY' not in os.environ and not hasattr(os,'system')",
            "OK",
        ),
        ("open('/lib/test-write','w')", "assert True", "denied"),
        ("open('requirements.txt')", "assert True", "denied"),
        ("import socket;socket.socket()", "assert True", "denied"),
        ("x=bytearray(150*1024*1024)", "assert True", "MemoryError"),
        ("raise SystemExit(0)", "assert True", "SystemExit"),
        ("import re", "assert re.match('abc','abc')", "OK"),
    ]
    results = lab.solve([dict(code=c, setup="", tests=[t]) for c, t, _ in cases])
    for (code, _, expected), r in zip(cases, results, strict=True):
        phase, err, _ = r["results"][0]
        if expected == "denied":
            assert phase == "solution" and err in (
                "OSError",
                "PermissionError",
                "FileNotFoundError",
                "ModuleNotFoundError",
                "AttributeError",
                "ImportError",
                "NotImplementedError",
            ), (code, r)
        else:
            assert err == expected, (code, r)


@pytest.fixture
def project(db, client):
    p = Project.objects.create(name="Python")
    u = User.objects.create_user("python")
    p.editors.add(u)
    client.force_login(u)
    services.ingest(
        p,
        u,
        "sample",
        "owner",
        "sft",
        encode(pair("Return one", "def f():return 1")).encode(),
    )
    return p, u, services.current(p).get()


def test_access(project, client):
    p, u, r = project
    assert client.get("/python/").status_code == 200
    for tests in ["", "print(1)", "assert 1\n" * 11]:
        client.post(
            "/python/", dict(project=p.pk, revision=r.pk, action="single", tests=tests)
        )
    assert not Job.objects.exists()
    reviewer = User.objects.create_user("reviewer")
    p.reviewers.add(reviewer)
    client.force_login(reviewer)
    assert client.get("/python/").status_code == 403


@runtime
def test_queue(project, client):
    p, u, r = project
    response = client.post(
        "/python/",
        dict(
            project=p.pk,
            revision=r.pk,
            action="single",
            tests="assert f()==1\nassert f()==0",
        ),
    )
    assert response.status_code == 302
    j = jobs.run_one()
    assert j.status == "done", j.result
    assert j.result["success"] == 1 and j.result["passed"] == 0
    assert "AssertionError" in client.get(response.url).content.decode()
    assert client.get(response.url + "&download=1").json()["tests"] == 2
    services.revoke(p, u, r.item.batch.source_id)
    assert (
        client.get(response.url + "&download=1")
        .headers["Content-Type"]
        .startswith("text/html")
    )


def test_tampered(tmp_path, monkeypatch):
    fake = tmp_path / "train.jsonl"
    fake.write_text("{}", encoding="utf8")
    monkeypatch.setattr(lab, "MBPP", fake)
    with pytest.raises(lab.Problem):
        lab.catalog()
