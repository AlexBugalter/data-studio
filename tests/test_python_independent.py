import pytest
from django.contrib.auth.models import User

from studio import jobs, services
from studio import python_independent as v
from studio.checks import encode
from studio.models import Job, Project
from studio.preparation import pair


def test_mutation():
    assert v.mutate("def f(x): return x + 2")["code"].endswith("return x - 2")
    assert v.mutate("def f(") is None
    assert v.outcome(["limit", "Fuel", 0]) == "inconclusive"
    assert v.rating([{"ok": True}], None, "killed") == 75
    assert v.rating([{"ok": True}], dict(count=2, failed=1), "killed") == 49


@pytest.mark.django_db
@pytest.mark.skipif(
    not v.lab.EXTENDED.exists() or not (v.lab.ROOT / ".cache/python-wasi.zip").exists(),
    reason="local MBPP/WASI",
)
def test_verification(client):
    p = Project.objects.create(name="MBPP")
    u = User.objects.create_user("lab")
    p.editors.add(u)
    client.force_login(u)
    data = [x for x in v.lab.catalog().values() if x["task_id"] in (605, 882, 927)]
    services.ingest(
        p,
        u,
        "python",
        "owner",
        "sft",
        "".join(encode(pair(x["text"], x["code"])) + "\n" for x in data).encode(),
    )
    url = "/python/verify/"
    form = dict(project=p.pk, op="run", budget=12)
    client.post(url, dict(form, budget=51))
    assert not Job.objects.exists()
    response = client.post(url, form)
    j = jobs.run_one()
    assert j.status == "done", j.result
    download = response.url + "&download=1"
    report = client.get(download).json()
    assert report["baseline"] == 3
    assert report["success"] == report["tests"] == 9
    rows = {r["task"]: r for r in report["rows"]}
    assert rows[882]["grade"] == "conflict"
    assert rows[605]["grade"] == "counterexample"
    assert (
        rows[605]["prop"]["example"]
        in client.get(response.url + "&task=605").content.decode()
    )
    assert len(client.get(response.url + "&grade=conflict").context["rows"]) == 1
    services.revoke(p, u, services.current(p).first().item.batch.source_id)
    assert "json" not in client.get(download).headers["Content-Type"]


def test_mutant_needs_passing_control():
    ok = ["passed", "OK", 0]
    failure = ["test", "AssertionError", 1]
    m = {}
    v.compare_mutant(m, [failure, ok], [failure, ok])
    assert m["eligible"] == 1 and v.outcome(m["extra"]) == "survived"
    v.compare_mutant(m, [failure, ok], [failure, failure])
    assert m["extra_index"] == 1 and v.outcome(m["extra"]) == "killed"
