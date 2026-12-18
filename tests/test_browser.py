import hashlib
import json
import os
from pathlib import Path

import pytest
from django.contrib.auth.models import User
from playwright.sync_api import sync_playwright

from studio.models import Project
from studio.services import ingest

pytestmark = pytest.mark.skipif(
    not os.getenv("DS_BROWSER"), reason="Set DS_BROWSER=1 to run Edge"
)


def test_browser(live_server, tmp_path):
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
    out = Path(os.environ.get("DS_REPORT", tmp_path))
    out.mkdir(exist_ok=True)
    with sync_playwright() as api:
        browser = api.chromium.launch(channel="msedge", headless=True)

        def login(name):
            page = browser.new_page(viewport={"width": 1440, "height": 940})
            page.set_default_timeout(6500)
            page.goto(live_server.url + "/")
            page.fill("[name=username]", name)
            page.fill("[name=password]", "test-only")
            page.click("button")
            page.wait_for_selector(".queue")
            return page

        page = login("editor")
        colors = page.locator(
            "header select[name=switch_project], header select[name=switch_project] option"
        ).evaluate_all(
            "els => els.map(e => [getComputedStyle(e).color, getComputedStyle(e).backgroundColor])"
        )
        assert len(colors) >= 2 and all(
            fg != bg and bg == "rgb(255, 255, 255)" for fg, bg in colors
        )
        assert page.locator(".record").count() == 50
        page.screenshot(path=str(out / "editor.png"))
        page.set_viewport_size({"width": 390, "height": 820})
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        page.set_viewport_size({"width": 1440, "height": 940})
        for i in (40, 41, 42, 43):
            page.locator(".record").nth(i).click()
            if i == 40:
                page.locator("select[name=role]").last.select_option("assistant")
            elif i == 42:
                page.locator("summary").first.click()
                page.fill("[name=system]", "Ответь кратко.")
            else:
                page.locator("textarea[name=content]").last.fill(
                    "Четыре." if i == 41 else "Рим — столица Италии."
                )
            page.click("button[value=edit]")
            page.wait_for_selector(".success")
            assert "Редакция 2" in page.locator(".paper").inner_text()
        reviewer = login("reviewer")
        for i in range(50):
            assert (
                reviewer.locator(".record.active").inner_text().split()[0]
                == reviewer.locator(".record").nth(i).inner_text().split()[0]
            )
            vote = "reject" if 25 <= i < 30 or 35 <= i < 40 else "accept"
            with reviewer.expect_navigation():
                reviewer.click(f"button[value={vote}]")
            assert reviewer.locator(".error").count() == 0
        page.click('nav a[href*="export"]')
        page.click("button[value=release]")
        with page.expect_download() as pending:
            page.click("a.button")
        pending.value.save_as(out / "sft.jsonl")
        data = (out / "sft.jsonl").read_bytes()
        assert len(data.splitlines()) == 35
        manifest = page.request.get(
            live_server.url + page.locator('a[href*="manifest"]').get_attribute("href")
        ).json()
        assert manifest["sha256"] == hashlib.sha256(data).hexdigest()
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
        page.click('nav a[href*="import"]')
        page.fill("[name=name]", "Дополнение")
        page.fill("[name=owner]", "Оператор")
        page.check("[name=consent]")
        page.fill(
            "[name=text]",
            json.dumps(
                {
                    "messages": [
                        {"role": "user", "content": "hello"},
                        {"role": "assistant", "content": "hi"},
                    ]
                }
            ),
        )
        page.click("button[value=import]")
        page.wait_for_selector(".success")
        assert page.locator(".record").count() == 51
        page.click('nav a[href*="import"]')
        page.fill("[name=name]", "Основной корпус")
        page.fill("[name=owner]", "Data Studio")
        page.select_option("[name=purpose]", "sft")
        page.check("[name=consent]")
        page.set_input_files("input[type=file]", "samples/main.jsonl")
        page.click("button[value=import]")
        assert "уже загружена" in page.locator(".success").inner_text()
        assert page.locator(".record").count() == 51
        browser.close()


def test_stage2_ui(live_server, tmp_path):
    from studio.jobs import run_one

    p = Project.objects.create(name="Контрольная партия")
    e = User.objects.create_user("editor", password="test-only")
    b = User.objects.create_user("other", password="test-only")
    p.editors.add(e, b)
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
    out = Path(os.environ.get("DS_REPORT", tmp_path))
    out.mkdir(exist_ok=True)
    with sync_playwright() as api:
        browser = api.chromium.launch(channel="msedge", headless=True)
        errors = []

        def login(name):
            page = browser.new_page(viewport={"width": 1440, "height": 960})
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.set_default_timeout(7000)
            page.goto(live_server.url + "/")
            page.fill("[name=username]", name)
            page.fill("[name=password]", "test-only")
            page.click("button")
            page.wait_for_selector(".queue")
            return page

        page = login("editor")
        other = login("other")
        page.click("#add")
        assert page.locator(".msg").count() == 5
        page.click("#undo")
        assert page.locator(".msg").count() == 4
        page.fill("[name=domain]", "Доставка")
        page.select_option("[name=language]", "ru")
        page.fill("[name=tags]", "Заказ, пример")
        page.locator(".rating").last.select_option("5")
        page.locator("textarea[name=content]").last.fill("Bearer FAKE_synthetic_KEY")
        page.click("button[value=edit]")
        page.wait_for_selector("#feedback:not(:empty)")
        assert "не сохранены" in page.inner_text("#feedback")
        page.click("#clean")
        page.wait_for_function(
            "document.querySelector('#feedback').textContent.includes('очищен')"
        )
        assert "[TOKEN_" in page.locator("textarea[name=content]").last.input_value()
        page.locator("textarea[name=content]").last.fill(
            "Уточните адрес в карточке заказа."
        )
        page.click("button[value=edit]")
        page.wait_for_selector(".history")
        page.click(".history summary")
        assert page.locator(".added").count() == 1
        assert page.locator(".removed").count() == 1
        page.fill("[name=body]", "Проверить адрес.")
        page.click("button[value=comment]")
        page.wait_for_selector(".info pre")
        assert "Проверить адрес." in page.inner_text(".info")
        assert page.locator(".rating").last.input_value() == "5"
        other.locator("textarea[name=content]").last.fill("Несохранённая правка")
        other.click("button[value=edit]")
        other.wait_for_selector("#feedback:not(:empty)")
        assert "устарела" in other.inner_text("#feedback")
        assert (
            other.locator("textarea[name=content]").last.input_value()
            == "Несохранённая правка"
        )
        page.click('nav a[href*="dashboard"]')
        page.screenshot(path=str(out / "dashboard.png"), full_page=True)
        page.set_viewport_size({"width": 390, "height": 820})
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        page.set_viewport_size({"width": 1440, "height": 960})
        page.click('a[href*="flag=quarantine"]')
        assert page.locator(".record:visible").count() == 5
        page.click('nav a[href*="dashboard"]')
        page.click("button[value=quality]")
        page.wait_for_selector(".queued")
        from concurrent.futures import ThreadPoolExecutor

        from django.db import connections

        def worker():
            try:
                return run_one()
            finally:
                connections.close_all()

        with ThreadPoolExecutor(max_workers=1) as pool:
            task = pool.submit(worker).result(timeout=10)
        assert task.status == "done"
        page.reload()
        response = page.request.get(live_server.url + f"/quality/{task.pk}/")
        result = response.json()
        (out / "quality.json").write_bytes(response.body())
        assert (
            result["flags"]["quarantine"] == 5
            and result["good"] == 1
            and result["total"] == 50
        )
        assert not errors
        browser.close()


def test_preparation_browser(live_server, monkeypatch, tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    from django.db import connections

    from studio import inference_review as ai
    from studio import jobs, services
    from studio.checks import encode

    p = Project.objects.create(name="Подготовка")
    e = User.objects.create_user("prep-editor", password="test-only")
    p.editors.add(e)
    ingest(
        p,
        e,
        "Арифметика",
        "Studio",
        "sft",
        encode(
            [
                dict(role="user", content="17 + 23?"),
                dict(role="assistant", content="50"),
            ]
        ).encode(),
    )
    monkeypatch.setattr(
        ai,
        "choices",
        lambda p: {"local": dict(provider="Тест", label="Pilot", value="local")},
    )
    monkeypatch.setattr(
        ai,
        "infer",
        lambda *a: dict(
            score=5,
            logical="Верно",
            factual="Верно",
            category="Арифметика",
            tags=["сложение"],
            answer="50, верно",
        ),
    )

    def run():
        try:
            return jobs.run_one().status
        finally:
            connections.close_all()

    with sync_playwright() as api:
        browser = api.chromium.launch(channel="msedge", headless=True)
        page = browser.new_page(viewport={"width": 1366, "height": 900})
        page.set_default_timeout(7000)
        page.goto(live_server.url + "/")
        page.fill("[name=username]", e.username)
        page.fill("[name=password]", "test-only")
        page.click("button")
        page.click("text=Проверить моделью")
        page.click("text=Оценить и улучшить")
        page.wait_for_selector("article .pill")
        with ThreadPoolExecutor(1) as pool:
            assert pool.submit(run).result() == "done"
        page.reload()
        assert page.input_value("textarea[name=answer]") == "40"
        page.check("[name=dpo]")
        page.screenshot(
            path=Path(os.getenv("DS_PREP_REPORT", tmp_path)) / "preparation.png",
            full_page=True,
        )
        page.click("text=Сохранить для ревью")
        page.wait_for_selector("text=Сохранено · диалог")
        page.set_viewport_size({"width": 390, "height": 844})
        assert page.evaluate(
            "document.documentElement.scrollWidth <= window.innerWidth"
        )
        browser.close()
    assert services.current(p).get().data[-1]["content"] == "40"
