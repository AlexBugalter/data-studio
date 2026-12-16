import os
from pathlib import Path

import pytest
from django.contrib.auth.models import User
from playwright.sync_api import sync_playwright

from studio.jobs import run_one
from studio.models import Project


@pytest.mark.skipif(not os.getenv("DS_BROWSER"), reason="Set DS_BROWSER=1 to run Edge")
def test_stage4_browser(live_server, tmp_path):
    e = User.objects.create_user("editor", password="test-only")
    p = Project.objects.create(name="Тест")
    p.editors.add(e)
    out = Path(os.getenv("DS_REPORT", tmp_path))
    with sync_playwright() as api:
        browser = api.chromium.launch(channel="msedge", headless=True)
        page = browser.new_page(viewport=dict(width=390, height=850))
        page.goto(live_server.url + "/?tab=import")
        page.fill("[name=username]", "editor")
        page.fill("[name=password]", "test-only")
        page.click("button")
        page.fill("[name=name]", "QA")
        page.fill("[name=owner]", "Demo")
        page.check("[name=consent]")
        page.set_input_files("[name=file]", "samples/stage4/demo.zip")
        page.click("#peek")
        page.wait_for_selector("#sample:has-text('refund')")
        assert "\nuser · " in page.locator("#sample").text_content()
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        page.set_viewport_size(dict(width=1440, height=960))
        page.screenshot(path=str(out / "preview.png"), full_page=True)
        page.set_viewport_size(dict(width=390, height=850))
        page.click("[value=import]")
        page.wait_for_url("**/?tab=dashboard")
        from concurrent.futures import ThreadPoolExecutor

        from django.db import connections

        def worker():
            try:
                return run_one().result
            finally:
                connections.close_all()

        with ThreadPoolExecutor(max_workers=1) as pool:
            assert pool.submit(worker).result(timeout=30)["rows"] == 3
        page.click('nav a[href*="semantic"]')
        page.click("[value=semantic]")
        with ThreadPoolExecutor(max_workers=1) as pool:
            assert pool.submit(worker).result(timeout=30)["indexed"] == 3
        page.goto(live_server.url + "/?tab=semantic")
        page.fill("[name=query]", "Как вернуть деньги за билет?")
        page.click("#meaning button")
        page.wait_for_selector("#results a")
        assert "refund" in page.inner_text("#results")
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        page.screenshot(path=str(out / "mobile-search.png"), full_page=True)
        browser.close()
