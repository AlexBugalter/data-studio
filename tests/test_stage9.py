import hashlib
import io
import json
import os

import pytest
from django.contrib.auth.models import User
from django.core.exceptions import PermissionDenied
from playwright.sync_api import sync_playwright

from studio import catalog, local
from studio.center import submit
from studio.models import Adapter, LocalTask, Project, TrainingProfile, TrainingRun


@pytest.fixture
def info(monkeypatch):
    model = dict(
        id="a" * 64,
        repo="team/model",
        revision="b" * 40,
        size=900,
        context=2048,
        layers=20,
        hidden=512,
        vocab=30000,
        architecture="llama",
    )
    monkeypatch.setattr(catalog, "models", lambda: {model["id"]: model.copy()})
    return model


@pytest.fixture
def team(db):
    p = Project.objects.create(name="stage9")
    e, r = [User.objects.create_user(name) for name in ["e", "r"]]
    p.editors.add(e)
    p.reviewers.add(r)
    return p, e, r


@pytest.mark.parametrize(
    "bad",
    ["../model", "http://host/path", "a/b?file", "a/b/c", r"foo\bar", "abc", "a/.."],
)
def test_repo(bad):
    with pytest.raises(ValueError):
        catalog.repository(bad)


def test_download_integrity(tmp_path, monkeypatch):
    monkeypatch.setattr(catalog, "LIBRARY", tmp_path)
    row = dict(rfilename="config.json", blobId="0" * 40, size=2)
    data = dict(
        sha="b" * 40,
        siblings=[
            dict(row, rfilename=n)
            for n in (
                "config.json",
                "tokenizer_config.json",
                "tokenizer.json",
                "model.safetensors",
            )
        ],
    )
    monkeypatch.setattr(
        catalog,
        "open_url",
        lambda url: io.BytesIO(json.dumps(data).encode() if "/api/" in url else b"{}"),
    )
    from studio.local_runner import Runtime

    with pytest.raises(ValueError, match="Checksum mismatch"):
        catalog.download("test/llama", Runtime(tmp_path))
    assert not (tmp_path / catalog.key("test/llama", "b" * 40)).exists()


def test_profiles(team, info, client):
    p, e, r = team
    form = dict(
        project=str(p.pk),
        action="profile",
        engine="qlora",
        model_id=info["id"],
        profile_name="safe",
        epochs=3,
        lr=0.0002,
        accumulation=4,
        max_length=512,
        patience=3,
        min_delta=0.001,
        checkpoint_every=1,
        build="demo",
    )
    submit(p, e, form)
    submit(p, e, dict(form, epochs=4))
    saved = TrainingProfile.objects.get()
    assert saved.config["epochs"] == 4
    assert saved.config["estimate"] < catalog.estimate(info, 512, False)
    with pytest.raises(PermissionDenied):
        submit(p, r, form)
    with pytest.raises(ValueError):
        submit(p, e, dict(form, max_length=3000))
    submit(p, e, dict(form, action="hide"))
    with pytest.raises(ValueError):
        submit(p, e, dict(form, action="train"))
    submit(p, e, dict(form, action="default"))
    task = LocalTask.objects.get(pk=submit(p, e, dict(form, action="train")))
    assert task.config["revision"] == info["revision"]
    submit(p, e, dict(form, action="remove_profile", preset=saved.pk))
    assert not TrainingProfile.objects.exists()
    client.force_login(e)
    assert client.get("/local/results/").status_code == 200


def test_gguf(team, tmp_path, client, settings):
    p, e, r = team
    settings.PRIVATE = tmp_path
    source = LocalTask.objects.create(
        project=p,
        author=e,
        status="done",
        config={"engine": "qlora"},
        run=TrainingRun.objects.create(
            project=p,
            author=e,
            report={"adapter_sha256": "a" * 64},
            digest="abc",
            name="sample",
        ),
    )
    adapter = Adapter.objects.create(run=source.run, archive=b"test", checksum="abc")
    form = dict(action="gguf", project=str(p.pk), task=source.pk)
    with pytest.raises(PermissionDenied):
        submit(p, r, form)
    t = LocalTask.objects.get(pk=submit(p, e, form))
    root = local.directory(t)
    root.mkdir(parents=True)
    local.prepare(t, root)
    assert not list(root.glob("*.jsonl"))
    blob = b"GGUFexample"
    (root / "model.gguf").write_bytes(blob)
    t.status = "done"
    t.progress = dict(checksum=hashlib.sha256(blob).hexdigest())
    t.save()
    url = f"/local/gguf/{t.pk}/"
    client.force_login(r)
    assert client.get(url).status_code == 403
    client.force_login(e)
    assert b"".join(client.get(url).streaming_content) == blob
    (root / "model.gguf").write_bytes(b"broken")
    assert client.get(url).status_code == 409
    adapter.archived = True
    adapter.save()
    assert client.get(url).status_code == 403


@pytest.mark.skipif(not os.getenv("DS_BROWSER"), reason="Edge")
def test_profile_edge(info, live_server, monkeypatch):
    monkeypatch.setattr(local, "gpu", lambda: None)
    p = Project.objects.create(name="Edge9")
    p.editors.add(User.objects.create_user("editor9", password="test-only"))
    with sync_playwright() as api:
        browser = api.chromium.launch(channel="msedge", headless=True)
        page = browser.new_page()
        page.set_default_timeout(9000)
        page.goto(live_server.url + "/local/")
        page.fill("[name=username]", "editor9")
        page.fill("[name=password]", "test-only")
        page.click("button")
        page.locator("summary").first.click()
        assert page.locator("#catalog").count() == 1
        assert page.locator("script#catalog-data").count() == 1
        page.select_option("[name=engine]", "qlora")
        page.fill("[name=profile_name]", "NF4")
        page.fill("[name=epochs]", "7")
        page.click("button[value=profile]")
        page.locator("summary").first.click()
        page.select_option("[name=preset]", label="NF4")
        assert page.input_value("[name=epochs]") == "7"
        assert page.input_value("[name=engine]") == "qlora"
        assert "VRAM" in page.inner_text("#estimate")
        page.set_viewport_size(dict(width=390, height=900))
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        browser.close()
