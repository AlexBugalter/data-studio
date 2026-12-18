import json
import os

import pytest
from django.contrib.auth.models import User
from django.core.files.uploadedfile import SimpleUploadedFile
from playwright.sync_api import sync_playwright

from studio.colab import pack
from studio.models import Event, Project, TrainingRun
from studio.training import LIMIT, normalize, read_report, warning


def sample():
    return dict(
        config=dict(model="Qwen", epochs=3, sha256={"validation": "a" * 64}),
        before=2,
        after=1.2,
        history=[
            dict(epoch=0, val_loss=2, accuracy=0),
            *[
                dict(epoch=i, train_loss=2 - i / 3, val_loss=v, accuracy=0.55)
                for i, v in enumerate([1, 1.1, 1.2], 1)
            ],
        ],
    )


def test_detector():
    rows = normalize(sample())["history"]
    assert warning(rows) == 3
    assert not warning(rows[:-1])
    rows[-1]["train_loss"] = 3
    assert not warning(rows)
    rows[-1]["train_loss"] = 0
    rows[-2]["val_loss"] = 1.001
    rows[-1]["val_loss"] = 1.002
    assert not warning(rows)


@pytest.mark.parametrize(
    "key,bad",
    [
        ("accuracy", 1.2),
        ("accuracy", True),
        ("train_loss", -1),
        ("val_loss", float("nan")),
        ("val_loss", float("inf")),
        ("epoch", 5),
    ],
)
def test_bad_metrics(key, bad):
    data = sample()
    data["history"][1][key] = bad
    with pytest.raises(ValueError):
        normalize(data)


@pytest.mark.parametrize(
    "blob",
    [
        b"bad",
        pack({"report.json": b"x" * (LIMIT + 1)}),
        pack({"../report.json": b"{}"}),
    ],
)
def test_bad_upload(blob):
    with pytest.raises(ValueError):
        read_report(SimpleUploadedFile("test", blob))


@pytest.mark.django_db
def test_import(client):
    p = Project.objects.create(name="Test")
    e = User.objects.create_user("editor")
    r = User.objects.create_user("reviewer")
    p.editors.add(e)
    p.reviewers.add(r)
    url = "/training-lab/"

    def upload(data, project=p.pk):
        return client.post(
            url,
            dict(
                name="demo",
                project=project,
                report=SimpleUploadedFile("report.json", data),
            ),
            follow=True,
        )

    assert client.get(url).status_code == 302
    client.force_login(e)
    data = json.dumps(sample()).encode()
    assert "Проверьте" in upload(b"{}").content.decode()
    upload(data, p.pk + 1)
    assert not TrainingRun.objects.exists()
    response = upload(pack({"report.json": data, "other": b"ignored"}))
    assert "Возможное переобучение с эпохи 3" in response.content.decode()
    assert response.content.count(b"<polyline") == 3
    upload(data)
    assert (
        TrainingRun.objects.count()
        == Event.objects.filter(action="training_import").count()
        == 1
    )
    first = TrainingRun.objects.get()
    legacy = sample()
    del legacy["history"], legacy["config"]["sha256"]
    assert "нет Accuracy" in upload(json.dumps(legacy).encode()).content.decode()
    second = TrainingRun.objects.latest("pk")
    comparison = client.get(url, {"a": first.pk, "b": second.pk})
    assert comparison.content.count(b"<polyline") == 4
    assert "ненадёжно" in comparison.content.decode()
    client.force_login(r)
    assert upload(data).status_code == 403
    assert client.get(url).status_code == 200
    p.reviewers.clear()
    Project.objects.create(name="Another").reviewers.add(r)
    assert b"demo" not in client.get(url, {"a": first.pk}).content


@pytest.mark.skipif(not os.getenv("DS_BROWSER"), reason="Edge")
def test_training_edge(live_server):
    p = Project.objects.create(name="Edge")
    p.editors.add(User.objects.create_user("tester", password="test-only"))
    with sync_playwright() as api:
        browser = api.chromium.launch(channel="msedge", headless=True)
        page = browser.new_page()
        page.goto(live_server.url + "/")
        page.fill("[name=username]", "tester")
        page.fill("[name=password]", "test-only")
        page.locator("button").click()
        page.locator('a[href="/training-lab/"]').click()
        page.set_input_files(
            "input[type=file]",
            dict(
                name="report.json",
                mimeType="application/json",
                buffer=json.dumps(sample()).encode(),
            ),
        )
        page.get_by_text("Импортировать", exact=True).click()
        page.locator("svg").first.wait_for()
        assert page.locator("svg").count() == 2
        assert page.locator("polyline").first.evaluate("el=>el.getTotalLength()") > 400
        for width in (1440, 390):
            page.set_viewport_size(dict(width=width, height=850))
            assert page.evaluate("document.documentElement.scrollWidth") <= width
        browser.close()
