import io
import json
import os

import pytest
from django.contrib.auth.models import User
from django.core.exceptions import PermissionDenied
from playwright.sync_api import sync_playwright

from studio import hub
from studio.center import submit
from studio.models import (
    Adapter,
    ChatThread,
    HostedModel,
    Item,
    LocalTask,
    Project,
    TrainingRun,
)


@pytest.fixture
def team(db):
    p = Project.objects.create(name="Chat")
    e, r, other = [User.objects.create_user(k) for k in ("editor", "reviewer", "other")]
    p.editors.add(e, other)
    p.reviewers.add(r)
    return p, e, r, other


@pytest.fixture
def fake(monkeypatch):
    calls = []

    def api(server, path, payload=None, timeout=4):
        if server == "lmstudio":
            return dict(
                models=[
                    dict(type="llm", key="tiny", loaded_instances=[dict(id="tiny")])
                ]
            )
        return dict(data=[dict(id="second")])

    def answer(context, model, **kw):
        calls.append((model, context, kw["port"]))
        return dict(answer=model + " answer", tokens=5, ms=10, finish="stop")

    monkeypatch.setattr(hub, "request_api", api)
    monkeypatch.setattr(hub.experiments.experiment, "ask", answer)
    return calls


def test_full_chat(team, client, fake):
    p, e, r, other = team
    client.force_login(e)
    base = dict(
        project=p.pk,
        action="send",
        first="lmstudio:tiny",
        second="unsloth:second",
        version=1,
        prompt="test@example.org",
        system="Be brief",
    )
    client.post("/talk/", base)
    t = ChatThread.objects.get()
    assert len(fake) == 2
    assert {port for _, _, port in fake} == {8888, 1234}
    assert all("example.org" not in str(c) for c in fake)
    url = f"/talk/{t.pk}/"

    def act(op, **kw):
        t.refresh_from_db()
        return client.post(
            url,
            dict(
                dict(action=op, project=p.pk, version=t.version, turn=0, answer=1), **kw
            ),
        )

    act("choose")
    act("up")
    act("correct", response="Edited answer")
    act("send", first="lmstudio:tiny", prompt="Again")
    assert fake[-1][1][-2]["content"] == "Edited answer"
    assert [m["role"] for m in fake[-1][1]] == ["system", "user", "assistant", "user"]
    t.refresh_from_db()
    assert t.turns[0]["answers"][1]["vote"] == "up"
    assert t.turns[0]["answers"][1]["text"] == "second answer"
    act("promote", turn=1, answer=0, response="Final", owner="Owner")
    assert not Item.objects.exists()
    act("promote", turn=1, answer=0, response="Final", owner="Owner", consent="yes")
    item = Item.objects.get()
    assert item.batch.source.project == p and item.batch.source.purpose == "sft"
    assert json.loads(item.batch.original)["messages"][-1]["content"] == "Final"
    act("promote", turn=1, answer=0, response="Final", owner="Owner", consent="yes")
    assert Item.objects.count() == 1
    client.post(url, base)
    t.refresh_from_db()
    assert len(t.turns) == 2
    act("rename", title="My Chat")
    act("archive")
    t.refresh_from_db()
    assert t.archived and t.title == "My Chat"
    act("restore")
    assert client.get(url).status_code == 200
    client.force_login(other)
    assert client.get(url).status_code == 404
    client.force_login(r)
    assert client.get("/talk/").status_code == client.get("/models/").status_code == 403


def test_partial_failure(team, client, fake, monkeypatch):
    p, e, _, _ = team
    client.force_login(e)

    def answer(data, model, **kwargs):
        if model == "tiny":
            raise TimeoutError
        return dict(answer="ok", tokens=2, ms=2, finish="stop")

    monkeypatch.setattr(hub.experiments.experiment, "ask", answer)
    form = dict(
        project=p.pk, version=1, action="send", prompt="Hello", first="lmstudio:tiny"
    )
    client.post("/talk/", form)
    assert not ChatThread.objects.exists()
    client.post("/talk/", dict(form, second="unsloth:second"))
    turn = ChatThread.objects.get().turns[0]
    assert turn["choice"] == 1 and turn["answers"][0]["error"]


def test_servers(team, monkeypatch):
    p, e, r, _ = team
    loaded = []

    def fake(server, path, payload=None, timeout=4):
        if server != "lmstudio":
            raise OSError
        if path == "/api/v1/models/load":
            loaded.append(payload["model"])
        if path == "/api/v1/models/unload":
            loaded.remove(payload["instance_id"])
        return dict(
            models=[
                dict(
                    type="llm",
                    key="test",
                    loaded_instances=[dict(id=x) for x in loaded],
                )
            ]
        )

    monkeypatch.setattr(hub, "request_api", fake)
    form = dict(project=str(p.pk), action="load", server="lmstudio", model="test")
    with pytest.raises(PermissionDenied):
        hub.manage(p, r, form)
    with pytest.raises(ValueError):
        hub.manage(p, e, dict(form, model="/arbitrary/file"))
    hub.manage(p, e, form)
    assert loaded == ["test"]
    hub.manage(p, e, dict(form, action="unload"))
    assert not loaded


def test_search(monkeypatch):
    payload = [
        dict(
            id="one/two",
            siblings=[
                dict(rfilename=x)
                for x in [
                    "model.safetensors",
                    "config.json",
                    "tokenizer.json",
                    "tokenizer_config.json",
                ]
            ],
        ),
        dict(id="x/y", private=True),
        dict(id="a/b", gated=True),
        dict(id="../foo"),
    ]
    monkeypatch.setattr(
        hub.catalog, "open_url", lambda url: io.BytesIO(json.dumps(payload).encode())
    )
    assert hub.search("one") == [dict(repo="one/two", downloads=0, supported=True)]


def test_quantization(team, fake):
    p, e, r, _ = team
    model = TrainingRun.objects.create(
        project=p, author=e, name="Model", digest="ab", report={}
    )
    adapter = Adapter.objects.create(run=model, archive=b"test", checksum="sha")
    t = LocalTask.objects.create(project=p, author=e, run=model, status="done")
    f = LocalTask.objects.create(
        project=p,
        author=e,
        source=t,
        status="done",
        config=dict(kind="gguf", model="test"),
        progress={"checksum": "sha"},
    )
    params = dict(action="quantize", quant="Q4_K_M", project=str(p.pk), task=f.pk)
    with pytest.raises(PermissionDenied):
        submit(p, r, params)
    with pytest.raises(ValueError):
        submit(p, e, dict(params, quant="bad"))
    for q in ("Q4_K_M", "Q5_K_M", "Q8_0"):
        job = LocalTask.objects.get(pk=submit(p, e, dict(params, quant=q)))
        assert job.config["original"] == f.pk and job.config["quant"] == q
    HostedModel.objects.create(server="unsloth", instance="second", task=f)
    assert hub.servers(p)[1]["instances"]
    assert not hub.servers(Project.objects.create(name="isolated"))[1]["instances"]
    adapter.archived = True
    adapter.save()
    assert not hub.servers(p)[1]["instances"]


@pytest.mark.skipif(not os.getenv("DS_BROWSER"), reason="Edge")
def test_chat_edge(live_server, fake):
    p = Project.objects.create(name="Browser")
    p.editors.add(User.objects.create_user("chatuser", password="test-only"))
    with sync_playwright() as api:
        browser = api.chromium.launch(channel="msedge", headless=True)
        page = browser.new_page()
        page.set_default_timeout(8000)
        page.goto(live_server.url + "/models/")
        page.fill("[name=username]", "chatuser")
        page.fill("[name=password]", "test-only")
        page.click("button")
        page.locator('a.button[href="/talk/"]').click()
        page.select_option("[name=second]", "unsloth:second")
        page.fill("[name=prompt]", "What is a comet?")
        page.click("#composer button")
        page.locator(".answer").last.wait_for()
        assert page.locator(".answer").count() == 2
        page.click("button[value=choose]")
        page.locator(".answer.selected > pre").filter(
            has_text="second answer"
        ).wait_for()
        card = page.locator(".answer.selected")
        card.locator("summary").last.click()
        card.locator("[name=response]").fill(
            "A comet is a small icy Solar System body."
        )
        card.locator("[name=owner]").fill("Test")
        card.locator("[name=consent]").check()
        card.locator("[value=promote]").click()
        page.locator('a[href*="source="]').wait_for()
        for width in (1366, 390):
            page.set_viewport_size(dict(width=width, height=900))
            assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        browser.close()


def test_no_ambiguous_instances(team, monkeypatch):
    p, e, _, _ = team
    calls = []

    def api(server, path, payload=None, timeout=4):
        if server != "lmstudio":
            return {"data": []}
        if payload:
            calls.append(payload)
        return dict(
            models=[
                dict(
                    type="llm",
                    key="qwen",
                    loaded_instances=[{"id": "pilot"}, {"id": "qwen"}],
                )
            ]
        )

    monkeypatch.setattr(hub, "request_api", api)
    for op in ("load", "unload"):
        with pytest.raises(ValueError):
            hub.manage(
                p,
                e,
                dict(project=str(p.pk), server="lmstudio", model="qwen", action=op),
            )
    assert calls == []
