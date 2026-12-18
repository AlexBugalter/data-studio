import json
import os
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import pytest
from django.contrib.auth.models import User
from playwright.sync_api import sync_playwright

from studio.models import Build, Project
from studio.services import current, ingest, process


@pytest.mark.skipif(not os.getenv("DS_BROWSER"), reason="DS_BROWSER required")
def test_end_to_end_version(live_server, tmp_path):
    p = Project.objects.create(name="Контрольная партия")
    e = User.objects.create_user("editor", password="test-only")
    r = User.objects.create_user("reviewer", password="test-only")
    p.editors.add(e)
    p.reviewers.add(r)
    for key, title in [
        ("main", "Основной корпус"),
        ("evaluation", "Оценка"),
        ("revoke", "Отзыв"),
    ]:
        ingest(
            p,
            e,
            title,
            "Data Studio",
            "eval" if key == "evaluation" else "sft",
            Path(f"samples/{key}.jsonl").read_bytes(),
        )
    rows = list(current(p))
    for i in [40, 41, 42, 43]:
        row = rows[i]
        if i == 40:
            row.data[1]["role"] = "assistant"
        elif i == 41:
            row.data[1]["content"] = "Четыре."
        elif i == 42:
            row.data.insert(0, dict(role="system", content="Ответь кратко."))
        else:
            row.data[1]["content"] = "Рим — столица Италии."
        process(p, e, row.item_id, 1, "edit", row.data)
    output = Path(os.getenv("DS_REPORT", tmp_path))
    output.mkdir(exist_ok=True, parents=True)
    with sync_playwright() as driver:
        browser = driver.chromium.launch(channel="msedge")

        def login(name):
            page = browser.new_page(viewport={"width": 1440, "height": 1000})
            page.set_default_timeout(8000)
            page.goto(live_server.url + "/?tab=export")
            page.fill("[name=username]", name)
            page.fill("[name=password]", "test-only")
            page.click("button")
            page.wait_for_selector(".versions")
            return page

        editor = login("editor")
        editor.fill(
            "[name=description]", "Проверка доставки, математики и системной инструкции"
        )
        editor.click("[value=freeze]")
        editor.wait_for_selector("[value=publish]")
        assert editor.is_disabled("[value=publish]")
        editor.screenshot(path=str(output / "candidate.png"), full_page=True)
        reviewer = login("reviewer")
        reviewer.get_by_role("link", name="Открыть очередь").click()
        reviewed = 0
        while reviewer.locator(".record.active").count():
            assert reviewed < 50
            vote = "accept" if reviewer.locator("[value=accept]").count() else "reject"
            with reviewer.expect_navigation():
                reviewer.click(f"button[value={vote}]")
            reviewed += 1
        assert 10 < reviewed <= 50
        editor.reload()
        editor.click("[value=publish]")
        editor.wait_for_selector('a[href*="/training/"]')
        assert not editor.locator('a[href*="/holdout/"]').count()
        editor.get_by_text("Обучение в Google Colab", exact=False).click()
        with editor.expect_download() as colab:
            editor.locator('a[href*="/colab/"]').click()
        assert colab.value.suggested_filename.endswith("-colab.zip")
        editor.screenshot(path=str(output / "release.png"), full_page=True)
        editor.set_viewport_size({"width": 390, "height": 830})
        assert editor.evaluate("document.documentElement.scrollWidth<=innerWidth")
        reviewer.reload()
        assert not reviewer.locator('a[href*="/training/"]').count()
        for tab, kind in [(editor, "training"), (reviewer, "holdout")]:
            with tab.expect_download() as dl:
                tab.click(f'a[href*="/{kind}/"]')
            dl.value.save_as(tmp_path / (kind + ".zip"))
        editor.set_viewport_size({"width": 1440, "height": 1000})
        editor.fill("[name=description]", "Повторная сборка без правок")
        editor.click("[value=freeze]")
        editor.click("[value=publish]")
        editor.wait_for_selector("text=Хеши данных совпадают.")
        editor.screenshot(path=str(output / "compare.png"), full_page=True)
        browser.close()
    first, second = Build.objects.order_by("number")
    assert first.manifest["hashes"] == second.manifest["hashes"]
    assert len(first.manifest["rows"]) == 40
    assert first.manifest["required"] == reviewed
    groups = {}
    for row in first.manifest["rows"]:
        assert groups.setdefault(row["group"], row["split"]) == row["split"]
        if row["source"] == rows[44].item.batch.source_id:
            assert row["split"] == "test"
    for kind in ["training", "holdout"]:
        with ZipFile(tmp_path / (kind + ".zip")) as archive:
            manifest = json.loads(archive.read("manifest.json"))
            for split, h in manifest["sha256"].items():
                data = archive.read(f"{split}.jsonl")
                assert sha256(data).hexdigest() == h
                assert all(json.loads(line)["messages"] for line in data.splitlines())
    result = {
        k: first.manifest[k]
        for k in ["counts", "manual", "required", "data_hash", "hashes"]
    }
    result.update(
        groups=len(groups), sample=sum(r["sample"] for r in first.plan["rows"])
    )
    (output / "version-check.json").write_text(json.dumps(result, indent=2))
    (output / "sample-training.zip").write_bytes(
        (tmp_path / "training.zip").read_bytes()
    )
