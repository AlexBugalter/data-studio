import io
import zipfile
from hashlib import sha256

import pytest
from django.contrib.auth.models import User
from django.core.exceptions import PermissionDenied

from studio.builds import assess, compare, create, fetch, release, withdraw
from studio.checks import encode
from studio.models import Assignment, Build, Event, Project
from studio.planning import live
from studio.services import Problem, current, ingest, process, publish, revoke


def chat(n):
    return [
        {"role": "user", "content": sha256(str(n).encode()).hexdigest()[:20]},
        {"role": "assistant", "content": f"Подробный ответ {n}."},
    ]


def corpus(n):
    return "\n".join(encode(chat(i)) for i in range(n)).encode()


@pytest.fixture
def team(db):
    p = Project.objects.create(name="Pilot")
    e, r, x = [User.objects.create_user(n) for n in ["editor", "reviewer", "outsider"]]
    p.editors.add(e)
    p.reviewers.add(r)
    ingest(p, e, "SFT", "Studio", "sft", corpus(40))
    return p, e, r, x


def finish(b, p, r):
    status = assess(b, live(p))
    for row in status["queue"]:
        process(
            p, r, row["item"], row["version"], "accept" if row["split"] else "reject"
        )
    return assess(b, live(p))


def read(blob):
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        return {name: z.read(name) for name in z.namelist()}


def test_versions(team):
    p, e, r, _ = team
    b = create(p, e, 15, "First")
    status = assess(b, live(p))
    assert status["counts"] == dict(train=32, validation=4, test=4)
    assert status["required"] == status["sampled"] == 6
    with pytest.raises(Problem):
        release(p, e, b.pk)
    with pytest.raises(PermissionDenied):
        release(p, r, b.pk)
    assert finish(b, p, r)["ready"]
    a = release(p, e, b.pk)
    assert Assignment.objects.count() == 120
    train = read(fetch(p, e, a.pk, "training"))
    test = read(fetch(p, r, a.pk, "holdout"))
    assert set(train) == {
        "train.jsonl",
        "validation.jsonl",
        "manifest.json",
        "quality.json",
        "CHANGELOG.md",
    }
    assert set(test) == {"test.jsonl", "manifest.json"}
    seen = set()
    for key, n in status["counts"].items():
        data = (train | test)[key + ".jsonl"]
        assert sha256(data).hexdigest() == a.manifest["hashes"][key]
        assert len(data.splitlines()) == n
        assert not seen.intersection(data.splitlines())
        seen.update(data.splitlines())
    with pytest.raises(PermissionDenied):
        fetch(p, e, a.pk, "holdout")
    with pytest.raises(PermissionDenied):
        fetch(p, r, a.pk, "training")
    with pytest.raises(Problem):
        release(p, e, b.pk)
    with pytest.raises(Problem):
        publish(p, e)
    b2 = release(p, e, create(p, e, 15, "First").pk)
    assert b2.parent == a and b2.training == a.training and b2.holdout == a.holdout
    assert compare(a, b2)["equal"]
    row = current(p).first()
    row.data[-1]["content"] = "Исправленная реплика."
    process(p, e, row.item_id, 1, "edit", row.data)
    c = create(p, e, 15, "Edit")
    assert not assess(c, live(p))["ready"]
    finish(c, p, r)
    c = release(p, e, c.pk)
    assert compare(a, c)["edited"] == [row.item_id]
    assert not compare(a, c)["moved"]
    assert fetch(p, e, a.pk, "training") == a.training
    withdraw(p, e, a.pk)
    with pytest.raises(PermissionDenied):
        fetch(p, e, a.pk, "training")
    revoke(p, e, row.item.batch.source_id)
    for v in (b2, c):
        v.refresh_from_db()
        assert v.state == "revoked"
        with pytest.raises(PermissionDenied):
            fetch(p, r, v.pk, "holdout")


def test_stale_and_critical(team):
    p, e, r, _ = team
    b = create(p, e, 15, "Draft")
    row = current(p).first()
    process(p, e, row.item_id, 1, "edit", chat(77))
    assert assess(b, live(p))["stale"]
    with pytest.raises(Problem):
        release(p, e, b.pk)
    b = create(p, e, 15, "New")
    process(p, r, row.item_id, 2, "critical")
    status = assess(b, live(p))
    assert len(status["queue"]) == 39
    assert status["critical"] == 1
    assert not status["ready"]
    assert finish(b, p, r)["ready"]
    assert len(release(p, e, b.pk).manifest["rows"]) == 39


def test_groups_and_isolation(team, client):
    p, e, r, x = team
    alt = chat(1)
    alt[-1]["content"] = "Другой вариант."
    ingest(p, e, "Evaluation", "Studio", "eval", encode(alt).encode())
    b = create(p, e, 15, "Split")
    related = [a for a in b.plan["rows"] if a["group"] == b.plan["rows"][1]["group"]]
    assert len(related) == 2 and all(a["split"] == "test" for a in related)
    assert any(a["sample"] for a in related)
    finish(b, p, r)
    b = release(p, e, b.pk)
    assert alt[0]["content"].encode() not in read(b.training)["train.jsonl"]
    other = Project.objects.create(name="other")
    other.editors.add(x)
    client.force_login(x)
    assert client.get(f"/versions/{b.pk}/training/").status_code == 404
    assert client.post("/action/", dict(op="withdraw", build=b.pk)).status_code == 404
    with pytest.raises(PermissionDenied):
        fetch(p, x, b.pk, "training")
    assert not other.event_set.exists()
    assert Event.objects.filter(project=p, action="publish_version").exists()
    Build.objects.filter(pk=b.pk).update(training=b"damaged")
    with pytest.raises(Problem):
        fetch(p, e, b.pk, "training")


def test_bridge_conflict(team):
    p, e, r, _ = team
    b = create(p, e, 15, "Release")
    finish(b, p, r)
    b = release(p, e, b.pk)
    a = next(i for i in b.manifest["rows"] if i["split"] == "train")
    row = current(p).get(pk=a["revision"])
    row.data[-1]["content"] = "Проверочный ответ."
    ingest(p, e, "Test only", "Studio", "eval", encode(row.data).encode())
    with pytest.raises(Problem, match="связывает"):
        create(p, e, 15, "Leak")


def test_strata_stability(team):
    p, e, r, _ = team
    row = current(p).first()
    process(
        p,
        e,
        row.item_id,
        1,
        "edit",
        row.data,
        dict(tags=[], ratings={}, language="uk", domain="Rare"),
    )
    b = create(p, e, 15, "Страты")
    assert b.plan["rows"][0]["sample"]
    assert b.plan == create(p, e, 15, "Одинаковая выборка").plan
    for rate in [0, 9, 21, 100]:
        with pytest.raises(Problem):
            create(p, e, rate, "Rate")


def test_revoked_automatic(team):
    p, e, r, _ = team
    b = create(p, e, 15, "v1")
    result = finish(b, p, r)
    v = release(p, e, b.pk)
    auto = next(a for a in result["output"] if not a["decision"])
    process(p, r, auto["item"], auto["version"], "reject")
    v.refresh_from_db()
    assert v.state == "revoked"
    with pytest.raises(PermissionDenied):
        fetch(p, e, b.pk, "training")


def test_snapshot_integrity(team):
    from cryptography.fernet import Fernet, InvalidToken

    from studio.management.commands.studio_backup import snapshot

    p, e, r, _ = team
    b = create(p, e, 15, "v1")
    finish(b, p, r)
    release(p, e, b.pk)
    key = Fernet(Fernet.generate_key())
    payload = key.encrypt(snapshot())
    with pytest.raises(InvalidToken):
        key.decrypt(payload[:-8])
    assert b"studio.build" in key.decrypt(payload)


def test_tiny(team):
    _, e, *_ = team
    p = Project.objects.create(name="tiny")
    p.editors.add(e)
    ingest(p, e, "one", "test", "sft", corpus(2))
    b = create(p, e, 15, "Только две группы")
    assert len(assess(b, live(p))["errors"]) == 2
    with pytest.raises(Problem):
        release(p, e, b.pk)


@pytest.mark.django_db(transaction=True)
def test_restore_version(team, tmp_path, monkeypatch):
    import subprocess
    import sys

    from cryptography.fernet import Fernet
    from django.db import connection

    from studio.management.commands import studio_backup

    p, e, r, _ = team
    b = create(p, e, 15, "v1")
    finish(b, p, r)
    release(p, e, b.pk)
    b2 = release(p, e, create(p, e, 15, "v2").pk)
    monkeypatch.setenv("DS_BACKUP_KEY", str(tmp_path / "key"))
    key = Fernet.generate_key()
    (tmp_path / "key").write_bytes(key)
    path = tmp_path / "backup.ds"
    path.write_bytes(Fernet(key).encrypt(studio_backup.snapshot()))
    withdraw(p, e, b2.pk)
    db = connection.settings_dict["NAME"]
    assert db.startswith("test_")
    script = """import os,sys
os.environ['DJANGO_SETTINGS_MODULE']='config.settings'
from django.conf import settings
settings.DATABASES['default']['NAME']=sys.argv[1]
import django
django.setup()
from django.core.management import call_command
call_command('verify_backup',sys.argv[2])"""
    result = subprocess.check_output(
        [sys.executable, "-c", script, db, str(path)], text=True, timeout=60
    )
    assert "'checked': 1" in result
    assert "'blocked': 1" in result
    assert "'rows': 40" in result


@pytest.mark.django_db(transaction=True)
def test_concurrent_publish(team):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    from django.db import connections

    p, e, r, _ = team
    b = create(p, e, 15, "Race")
    finish(b, p, r)
    start = Barrier(2)

    def attempt():
        try:
            start.wait(timeout=10)
            release(p, e, b.pk)
            return True
        except Problem:
            return False
        finally:
            connections.close_all()

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: attempt(), range(2)))
    assert sum(results) == 1
    assert Event.objects.filter(action="publish_version").count() == 1


def test_recreated_project(team):
    p, e, r, _ = team
    q = Project.objects.create(name="Independent")
    q.editors.add(e)
    q.reviewers.add(r)
    ingest(q, e, "SFT", "Studio", "sft", corpus(40))
    built = []
    for project in (p, q):
        candidate = create(project, e, 15, "Snapshot")
        finish(candidate, project, r)
        built.append(release(project, e, candidate.pk))
    assert built[0].manifest["hashes"] == built[1].manifest["hashes"]
    assert built[0].training == built[1].training


def test_old_export_stays_in_train(team):
    p, e, r, _ = team
    for row in current(p):
        process(p, r, row.item_id, row.number, "accept")
    publish(p, e)
    candidate = create(p, e, 15, "Legacy")
    assert {entry["split"] for entry in candidate.plan["rows"]} == {"train"}
    assert not assess(candidate, live(p))["ready"]


def test_api_lifecycle(team, client):
    p, e, r, _ = team
    client.force_login(e)
    url = f"/api/v1/projects/{p.pk}/"

    def post(path, **data):
        return client.post(
            url + path + "/",
            data,
            content_type="application/json",
            HTTP_IDEMPOTENCY_KEY=path,
        )

    sid = p.source_set.get().pk
    assert (
        post(f"sources/{sid}/grants", purpose="sft", consent=True).json()["grant_id"]
        == sid
    )
    b = post("builds", description="First").json()["id"]
    report = client.get(url + f"builds/{b}/report/").json()
    assert len(report["queue"]) == 6
    assert post(f"builds/{b}/release").status_code == 422
    client.force_login(r)
    for row in report["queue"]:
        assert (
            post(f"revisions/{row['revision']}/reviews", decision="accept").status_code
            == 201
        )
    client.force_login(e)
    assert post(f"builds/{b}/validate").json()["ready"]
    assert post(f"builds/{b}/release").status_code == 201
    assert post(f"builds/{b}/exports").json()["export_id"] == b
    path = url + f"exports/{b}/download/?format="
    assert client.get(path + "holdout").status_code == 403
    import json

    from studio.colab import load_splits

    bundle = read(client.get(path + "colab").content)
    assert set(bundle) == {"train.ipynb", "dataset.zip"}
    assert set(read(bundle["dataset.zip"])) == {"train.jsonl", "validation.jsonl"}
    notebook = json.loads(bundle["train.ipynb"])
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), "colab", "exec")
    config = json.loads(
        "".join(notebook["cells"][3]["source"]).removeprefix("config = ")
    )
    splits = load_splits(bundle["dataset.zip"], config["sha256"])
    assert [len(splits[k]) for k in ("train", "validation")] == [32, 4]
    with pytest.raises(ValueError):
        load_splits(bundle["dataset.zip"] + b"x", config["sha256"])
    client.force_login(r)
    assert client.get(path + "colab").status_code == 403
    client.force_login(e)
    assert len(client.get(path + "json").json()) == 36
    assert client.get(path + "csv").content.decode("utf-8-sig").startswith("split,line")
    assert post(f"grants/{sid}/revoke").json()["revoked"]
    assert client.get(path + "json").status_code == 403
    assert client.get(path + "colab").status_code == 403


def test_local_split_access(team, tmp_path):
    from studio import local
    from studio.models import Adapter, LocalTask, TrainingRun

    p, e, r, _ = team
    build = create(p, e, 15, "Local")
    finish(build, p, r)
    build = release(p, e, build.pk)
    task = LocalTask.objects.create(
        project=p, author=e, build=build, config=dict(accumulation=4, epochs=2)
    )
    assert local.prepare(task, tmp_path) == 16
    assert not (tmp_path / "test.jsonl").exists()
    task.run = TrainingRun.objects.create(
        project=p,
        author=e,
        name="test",
        report=dict(adapter_sha256="a" * 64),
        digest="test",
    )
    Adapter.objects.create(run=task.run, archive=b"abc", checksum="abc")
    task.status = "done"
    task.save()
    evaluation = LocalTask.objects.create(project=p, author=r, build=build, source=task)
    root = tmp_path / "eval"
    root.mkdir()
    assert local.prepare(evaluation, root) == 8
    assert not (root / "train.jsonl").exists()
    withdraw(p, e, build.pk)
    for job in (task, evaluation):
        with pytest.raises(PermissionDenied):
            local.authorize(job)


@pytest.fixture
def assistant(team, monkeypatch, client):
    from studio import inference_review as ai

    p, e, _, _ = team
    client.force_login(e)
    monkeypatch.setattr(
        ai, "choices", lambda p: {"local": dict(label="Pilot", value="local")}
    )
    monkeypatch.setattr(
        ai,
        "infer",
        lambda *a: dict(
            score=3,
            logical="ok",
            factual="uncertain",
            category="Test",
            tags=["test"],
            answer="New answer",
        ),
    )

    def post(op, **kwargs):
        return client.post("/prep/", dict(project=p.pk, op=op, **kwargs))

    return post


def test_preparation_dpo(team, assistant, client):
    import json

    from studio import jobs
    from studio.models import Proposal

    p, e, r, x = team
    assistant("template", name="Style", body="Check logic")
    assistant(
        "queue",
        model="local",
        mode="review",
        source=p.source_set.get().pk,
        limit=40,
        template=p.preptemplate_set.get().pk,
    )
    assert Proposal.objects.count() == 40
    for obj in Proposal.objects.order_by("pk"):
        job = jobs.run_one()
        assert job.status == "done", job.result
        assert job.args["template"] == "Check logic"
        obj.refresh_from_db()
        assert obj.payload["score"] == 3
        assistant(
            "apply",
            proposal=obj.pk,
            answer=f"Corrected response {obj.pk}",
            tags="one,two",
            domain="Test",
            dpo="on",
        )
        obj.refresh_from_db()
        assert obj.output.number == 2
        assert obj.output.tags == ["one", "two"]
        process(p, r, obj.output.item_id, 2, "accept")
    b = create(p, e, 15, "Prepared")
    assert finish(b, p, r)["ready"]
    b = release(p, e, b.pk)
    response = assistant("export", build=b.pk)
    pairs = [json.loads(line) for line in response.content.splitlines()]
    assert len(pairs) == 32
    assert {pair["prompt"][0]["content"] for pair in pairs} == {
        row.data[0]["content"]
        for row in current(p)
        if row.pk
        in {v["revision"] for v in b.manifest["rows"] if v["split"] == "train"}
    }
    assert all(x["chosen"] != x["rejected"] for x in pairs)
    assert client.get("/prep/").status_code == 200
    client.force_login(r)
    assert client.get("/prep/").status_code == 403


def test_preparation_stale(team, assistant, client):
    from studio import jobs, planning
    from studio.models import Proposal

    p, e, r, _ = team
    rows = list(current(p)[:3])
    Assignment.objects.create(
        project=p, key=planning.identifiers(rows[0])[0], split="test"
    )
    assistant(
        "queue", model="local", mode="review", source=p.source_set.get().pk, limit=3
    )
    assert jobs.run_one().status == "failed"
    assert jobs.run_one().status == "done"
    assert jobs.run_one().status == "done"
    a, b = list(Proposal.objects.filter(status="pending").order_by("pk"))
    assert "New answer" in client.get("/prep/").content.decode()
    assistant("reject", proposal=b.pk)
    process(p, e, a.original.item_id, 1, "edit", chat(101))
    assistant("apply", proposal=a.pk, answer="New answer", domain="Test")
    assert not Proposal.objects.filter(status="applied").exists()
    assert Proposal.objects.get(pk=b.pk).status == "rejected"
    revoke(p, e, p.source_set.get().pk)
    assert "New answer" not in client.get("/prep/").content.decode()


def test_preparation_synthetic(team, assistant, monkeypatch):
    from studio import inference_review as ai
    from studio import jobs
    from studio.models import Proposal

    p, e, r, _ = team
    monkeypatch.setattr(ai, "infer", lambda *a: dict(question="2 + 2?", answer="4"))
    assistant("queue", model="local", mode="synthetic", topic="Math", limit=2)
    job = jobs.run_one()
    assert job.status == "done", job.result
    obj = Proposal.objects.get(job=job)
    f = dict(proposal=obj.pk, owner="Studio", **obj.payload)
    assistant("apply", **f)
    assert current(p).count() == 40
    assistant("apply", **f, rights="on")
    assert current(p).count() == 41
    assert jobs.run_one().status == "failed"
    with pytest.raises(Problem):
        ai.safe("test@example.com")
    with pytest.raises(Problem):
        ai.check_answer("2 + 2?", "5")


def test_preparation_retry(monkeypatch):
    from studio import inference_review as ai
    from studio.preparation import pair

    calls = []

    def generate(model, system, data, schema):
        calls.append(schema)
        if len(calls) == 1:
            raise ai.Truncated("length")
        if len(calls) == 3:
            raise ai.InvalidOutput("empty")
        if schema == ai.Synthetic:
            return dict(question="3 + 4?", answer="7")
        return dict(
            score=5,
            factual="ok",
            logical="ok",
            category="math",
            tags=["calculation"],
            answer="Incorrect 5",
        )

    monkeypatch.setattr(ai, "infer", generate)
    v = ai.analyze({}, ai.DEFAULT, pair("2 + 2?", "5"))
    assert v["answer"] == "4" and v["score"] == 2 and v["model_score"] == 5
    assert ai.generate({}, ai.DEFAULT, "Math", 1)["answer"] == "7"
    assert calls == [ai.Review, ai.Compact, ai.Synthetic, ai.Synthetic]
    with pytest.raises(Problem):
        ai.check_answer("Math", "repetition test " * 20)
