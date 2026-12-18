import json
import os

import pytest
from django.contrib.auth.models import User
from django.core.exceptions import PermissionDenied
from playwright.sync_api import sync_playwright

from studio import local
from studio.center import submit
from studio.local_runner import Runtime
from studio.models import Adapter, LocalTask, Project, TrainingRun


@pytest.fixture
def team(db):
    p = Project.objects.create(name="Local")
    editor = User.objects.create_user("editor")
    reviewer = User.objects.create_user("reviewer")
    p.editors.add(editor)
    p.reviewers.add(reviewer)
    return p, editor, reviewer


def data(p):
    return dict(
        action="train",
        engine="unsloth",
        project=str(p.pk),
        build="demo",
        epochs=5,
        accumulation=4,
        lr=0.0002,
        max_length=512,
        patience=2,
        min_delta=0.001,
        checkpoint_every=1,
    )


def test_queue(team, client, monkeypatch):
    p, e, r = team
    monkeypatch.setattr(local, "gpu", lambda: None)
    client.force_login(e)
    assert client.post("/local/", data(p)).status_code == 302
    t = LocalTask.objects.get()
    assert client.get("/local/").status_code == 200
    assert local.claim().pk == t.pk
    for action, state in [
        ("pause", "pausing"),
        ("resume", "running"),
        ("stop", "stopping"),
    ]:
        local.control(p, e, t.pk, action)
        t.refresh_from_db()
        assert t.status == state
    with pytest.raises(ValueError):
        local.control(p, e, t.pk, "resume")
    client.force_login(r)
    assert client.post("/local/", data(p)).status_code == 403
    assert (
        client.post(
            "/local/", dict(project=p.pk, task=t.pk, action="pause")
        ).status_code
        == 403
    )
    client.force_login(e)
    assert client.post("/local/", dict(data(p), project="0")).status_code == 403
    for patch in (dict(engine="anything"), dict(lr=99), dict(build="")):
        client.post("/local/", dict(data(p), **patch))
    assert LocalTask.objects.count() == 1
    pk = submit(p, e, data(p))
    local.control(p, e, pk, "stop")
    assert local.claim() is None


def test_demo_and_review(team, tmp_path):
    p, e, r = team
    task = LocalTask.objects.get(pk=submit(p, e, data(p)))
    assert local.prepare(task, tmp_path) == 15
    cfg = json.loads((tmp_path / "config.json").read_text())
    assert set(cfg["sha256"]) == {"train", "validation"}
    assert not (tmp_path / "test.jsonl").exists()
    task.run = TrainingRun.objects.create(
        project=p,
        author=e,
        name="tiny",
        digest="test",
        report=dict(adapter_sha256="a" * 64),
    )
    adapter = Adapter.objects.create(run=task.run, archive=b"abc", checksum="abc")
    task.status = "done"
    task.save()
    form = dict(project=str(p.pk), action="evaluate", task=task.pk)
    with pytest.raises(PermissionDenied):
        submit(p, e, form)
    job = LocalTask.objects.get(pk=submit(p, r, form))
    root = tmp_path / "eval"
    root.mkdir()
    assert local.prepare(job, root) == 8
    assert {f.name for f in root.iterdir()} == {"test.jsonl", "config.json"}
    adapter.archived = True
    adapter.save()
    with pytest.raises(PermissionDenied):
        local.authorize(job)


def test_gpu(monkeypatch):
    monkeypatch.setattr(
        local.subprocess, "check_output", lambda *a, **kw: "RTX, 451, 6000, 47, 58"
    )
    assert local.gpu()["temp"] == "58"
    monkeypatch.setattr(local.subprocess, "check_output", lambda *a, **kw: "no GPU")
    assert local.gpu() is None


def test_cancel(tmp_path):
    (tmp_path / "cancel").touch()
    with pytest.raises(SystemExit):
        Runtime(tmp_path).check()


def test_no_runtime(team, settings, tmp_path, monkeypatch):
    settings.PRIVATE = tmp_path
    monkeypatch.setattr(local, "PYTHON", tmp_path / "missing")
    p, e, _ = team
    submit(p, e, data(p))
    job = local.claim()
    local.execute(job)
    job.refresh_from_db()
    assert job.status == "failed" and not list(local.directory(job).glob("*.jsonl"))
    local.control(p, e, job.pk, "retry")
    assert local.claim().pk == job.pk


@pytest.mark.skipif(not os.getenv("DS_BROWSER"), reason="Edge")
def test_local_edge(live_server, monkeypatch):
    p = Project.objects.create(name="Edge")
    p.editors.add(User.objects.create_user("editor", password="test-only"))
    monkeypatch.setattr(
        local,
        "gpu",
        lambda: dict(name="Test GPU", used="200", total="4096", util="1", temp="41"),
    )
    with sync_playwright() as api:
        b = api.chromium.launch(channel="msedge", headless=True)
        page = b.new_page()
        page.goto(live_server.url + "/local/")
        page.fill("[name=username]", "editor")
        page.fill("[name=password]", "test-only")
        page.click("button")
        page.locator("summary").first.click()
        page.get_by_text("Запустить обучение", exact=True).click()
        page.get_by_text("Остановить", exact=True).wait_for()
        from concurrent.futures import ThreadPoolExecutor

        from django.db import connections

        def simulate_worker():
            t = local.claim()
            t.progress = dict(
                steps=3,
                total=9,
                history=[
                    dict(epoch=0, val_loss=2, accuracy=0.3),
                    dict(epoch=1, val_loss=1, train_loss=1, accuracy=0.7),
                ],
            )
            t.save()
            connections.close_all()

        with ThreadPoolExecutor(max_workers=1) as pool:
            pool.submit(simulate_worker).result()
        page.locator("svg").first.wait_for(timeout=12000)
        page.get_by_text("Пауза", exact=True).click()
        page.get_by_text("Продолжить", exact=True).click()
        page.get_by_text("Остановить", exact=True).click()
        page.get_by_text("Остановка", exact=True).first.wait_for()
        for width in (1366, 390):
            page.set_viewport_size(dict(width=width, height=900))
            assert page.evaluate("document.documentElement.scrollWidth") <= width
        b.close()


def test_supervisor_lease(tmp_path, monkeypatch):
    from studio import local_runner

    path = tmp_path / "lease"
    assert not local_runner.lease_alive(path)
    path.touch()
    assert local_runner.lease_alive(path)
    monkeypatch.setattr(local_runner.time, "time", lambda: path.stat().st_mtime + 61)
    assert not local_runner.lease_alive(path)


def test_worker_avoids_blocking_stdin(team, settings, tmp_path, monkeypatch):
    p, e, _ = team
    settings.PRIVATE = tmp_path
    submit(p, e, data(p))
    t = local.claim()

    class Process:
        def poll(self):
            return 42

    seen = []

    def spawn(*args, **kwargs):
        seen.append((kwargs["stdin"], kwargs["env"]["DS_TRAIN_LEASE"]))
        local.control(p, e, t.pk, "stop")
        return Process()

    monkeypatch.setattr(local.subprocess, "Popen", spawn)
    local.execute(t)
    t.refresh_from_db()
    assert t.status == "cancelled"
    assert seen[0][0] == local.subprocess.DEVNULL
    assert not list(local.directory(t).glob("lease-*"))
