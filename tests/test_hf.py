import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from django.contrib.auth.models import User
from django.http import Http404

from studio import builds, colab, hf_data, hf_publish, hf_review, jobs, services
from studio.checks import encode
from studio.formats import Problem
from studio.models import Adapter, HubOperation, Job, LocalTask, Project, TrainingRun
from studio.planning import live
from studio.preparation import pair

SHA = "a" * 40
REPO = "google-research-datasets/mbpp"
TOKEN = "hf_testing_only".replace("_only", "only")


@pytest.fixture
def setup(db, client):
    p = Project.objects.create(name="Hub")
    e, r = [User.objects.create_user(n) for n in ("editor", "reviewer")]
    p.editors.add(e)
    p.reviewers.add(r)
    client.force_login(e)

    def post(op, tab="import", **kw):
        return client.post("/hf/?tab=" + tab, dict(project=p.pk, op=op, **kw))

    return p, e, r, post


def fake(url, **kwargs):
    if url.endswith("splits"):
        return dict(
            splits=[
                dict(dataset=REPO, config="full", split=s) for s in ("test", "train")
            ]
        ), SHA
    if url.endswith("rows"):
        start = kwargs["offset"]
        return dict(
            num_rows_total=120,
            rows=[
                dict(row_idx=i, row=dict(text=f"question {i}", code=f"result {i}"))
                for i in range(start, min(120, start + kwargs["length"]))
            ],
        ), SHA
    return dict(sha=SHA, cardData=dict(license=["cc-by-4.0"])), None


def test_dashboard_and_import(setup, client, monkeypatch):
    p, e, r, post = setup
    monkeypatch.setattr(hf_data, "fetch", fake)
    for tab in ("import", "cloud", "history", "account", "publish"):
        assert client.get("/hf/?tab=" + tab).status_code == 200
    resp = post("inspect", repo="https://huggingface.co/datasets/" + REPO)
    options = resp.context["options"]
    assert options[0]["split"] == "train"
    for option in options:
        preview = post("preview", ticket=option["ticket"])
        assert "question 0" in preview.content.decode()
        assert preview.context["guess"]["answer"] == "code"
        form = dict(
            ticket=preview.context["ticket"],
            question="text",
            answer="code",
            purpose="sft",
            count=120,
            name=option["split"],
            owner="Test",
        )
        assert post("import", **form).status_code == 200 and not Job.objects.exists()
        assert post("import", **form, rights="on").status_code == 302
        j = jobs.run_one()
        assert j.status == "done", j.result
        assert j.args["purpose"] == ("sft" if option["split"] == "train" else "eval")
        assert j.result["rows"] == 120
        break
    assert services.current(p).count() == 120
    test = post("preview", ticket=options[1]["ticket"])
    post(
        "import",
        **{**form, "ticket": test.context["ticket"], "rights": "on", "name": "eval"},
    )
    assert Job.objects.last().args["purpose"] == "eval"
    monkeypatch.setattr(hf_data, "fetch", lambda *a, **kw: ({}, "b" * 40))
    assert jobs.run_one().status == "failed"
    assert services.current(p).count() == 120
    assert post("preview", ticket="fake").status_code == 200
    assert HubOperation.objects.count() == 1
    client.force_login(r)
    assert client.get("/hf/").status_code == 403


@pytest.mark.parametrize(
    "url",
    [
        "http://localhost/a/b",
        "https://huggingface.co.example/a/b",
        "a/..",
        "org/repo/tree/main",
        "a/b?token=secret",
        "file:///tmp",
    ],
)
def test_invalid_urls(url):
    with pytest.raises(Problem):
        hf_data.repo_id(url)


def test_chat_fields():
    raw = hf_data.dialogue(
        dict(
            messages=[
                dict(from_="x", role="user", content="hello"),
                {"from": "gpt", "value": "world"},
            ]
        ),
        dict(chat="messages"),
        0,
    )
    assert json.loads(raw)["messages"] == pair("hello", "world")
    with pytest.raises(Problem):
        hf_data.dialogue({"q": None, "a": 5}, dict(question="q", answer="a"), 2)


@pytest.fixture
def released(setup):
    p, e, r, post = setup
    raw = "\n".join(
        encode(
            pair(
                hashlib.sha256(str(i).encode()).hexdigest()[:20], f"Example answer {i}."
            )
        )
        for i in range(40)
    ).encode()
    services.ingest(p, e, "SFT", "Team", "sft", raw)
    b = builds.create(p, e, 15, "Release")
    for x in builds.assess(b, live(p))["queue"]:
        services.process(
            p, r, x["item"], x["version"], "accept" if x["split"] else "reject"
        )
    b = builds.release(p, e, b.pk)
    api = Mock()
    api.whoami.return_value = {"name": "demo"}
    api.create_commit.return_value = SimpleNamespace(oid=SHA)
    api.repo_info.return_value = SimpleNamespace(sha=SHA, private=True)
    return p, e, b, api, post


def test_publication_and_jobs(released, monkeypatch, client):
    p, e, b, api, post = released
    monkeypatch.setattr(hf_publish, "client", lambda t: api)

    def send(op, **kwargs):
        return post(op, "publish", **kwargs)

    repo = "demo/my-data"
    form = dict(artifact=f"dataset:{b.pk}", repo=repo, license="cc-by-4.0")
    preview = send("plan", **form)
    assert "Train: 32" in preview.content.decode()
    ticket = preview.context["ticket"]
    assert send("publish", ticket=ticket, token=TOKEN).status_code == 200
    assert not api.create_repo.called
    assert (
        send(
            "publish", ticket=ticket, token=TOKEN, confirm="on", target=repo
        ).status_code
        == 302
    )
    source = HubOperation.objects.get()
    assert source.state == "published" and source.revision == SHA
    assert TOKEN not in str(source.details)
    files = {op.path_in_repo for op in api.create_commit.call_args.kwargs["operations"]}
    assert files == {"README.md", "train.jsonl", "validation.jsonl"}
    assert api.create_repo.call_args.kwargs["private"] is True
    assert post("sync", operation=source.pk, token=TOKEN).status_code == 302
    assert client.get("/hf/?tab=history").status_code == 200
    cfg, _ = hf_publish.plan(p, e, "dataset", b.pk, repo, True, "mit")
    api.repo_info.return_value.sha = "b" * 40
    with pytest.raises(Problem):
        hf_publish.publish(p, e, cfg, "second", api)
    api.repo_info.return_value.sha = SHA
    hf_publish.publish(p, e, cfg, "next", api)
    assert api.create_commit.call_args.kwargs["parent_commit"] == SHA
    assert api.create_repo.call_count == 1
    plan = post(
        "cloud_plan",
        "cloud",
        source=source.pk,
        repo="demo/new-adapter",
        flavor="t4-small",
        epochs=2,
        minutes=30,
    )
    api.run_job.return_value = SimpleNamespace(id="xyz")
    args = dict(
        ticket=plan.context["ticket"],
        confirm="on",
        target="demo/new-adapter",
        token=TOKEN,
    )
    assert post("launch", "cloud", **args).status_code == 302
    op = HubOperation.objects.get(kind="cloud")
    kw = api.run_job.call_args.kwargs
    assert kw["secrets"] == {"HF_TOKEN": TOKEN} and TOKEN not in str(kw["env"])
    assert json.loads(kw["env"]["STUDIO_CONFIG"])["commit"] == SHA
    compile(kw["command"][-1], "cloud", "exec")
    post("launch", "cloud", **args)
    assert api.run_job.call_count == 1
    api.inspect_job.return_value.status.stage = "COMPLETED"
    api.model_info.return_value = SimpleNamespace(sha="f" * 40, private=True)
    hf_publish.manage_cloud(op, api, "status")
    assert op.state == "COMPLETED"
    assert TOKEN not in client.get("/hf/?tab=cloud").content.decode()
    builds.withdraw(p, e, b.pk)
    with pytest.raises(Http404):
        hf_publish.artifacts(p, e, "dataset", b.pk)


def test_artifacts(released, tmp_path, monkeypatch):
    p, e, b, api, post = released
    header = json.dumps({"model.lora_A": {}}).encode()
    weights = len(header).to_bytes(8, "little") + header + b"12"
    sha = hashlib.sha256(weights).hexdigest()
    report = dict(
        validation=b.manifest["hashes"]["validation"],
        adapter_sha256=sha,
        model=colab.MODEL,
    )
    run = TrainingRun.objects.create(
        project=p, author=e, report=report, name="a", digest=SHA
    )
    files = {
        "adapter_config.json": b'{"peft_type":"LORA"}',
        "adapter_model.safetensors": weights,
        "report.json": b"{}",
    }
    adapter = Adapter.objects.create(run=run, archive=colab.pack(files), checksum=sha)
    _, parts = hf_publish.artifacts(p, e, "adapter", run.pk)
    assert set(parts) == {
        "adapter_config.json",
        "adapter_model.safetensors",
        "README.md",
    }
    adapter.archived = True
    adapter.save()
    with pytest.raises(Http404):
        hf_publish.artifacts(p, e, "adapter", run.pk)
    task = LocalTask.objects.create(
        project=p,
        author=e,
        build=b,
        status="done",
        config=dict(kind="gguf", model=colab.MODEL),
        progress=dict(checksum=sha),
    )
    monkeypatch.setattr(hf_publish.local, "directory", lambda task: tmp_path)
    (tmp_path / "model.gguf").write_bytes(weights)
    _, parts = hf_publish.artifacts(p, e, "gguf", task.pk)
    assert set(parts) == {"model.gguf", "README.md"}
    (tmp_path / "model.gguf").write_bytes(b"wrong")
    with pytest.raises(Problem):
        hf_publish.artifacts(p, e, "gguf", task.pk)


@pytest.mark.skipif(not os.getenv("DS_HF_LIVE"), reason="requires Hub access")
def test_live_mbpp(setup):
    p, e, r, post = setup
    assert any(x["id"] == REPO for x in hf_data.search("mbpp", "datasets"))
    meta = post("inspect", repo=REPO)
    ticket = next(
        x["ticket"]
        for x in meta.context["options"]
        if x["config"] == "full" and x["split"] == "train"
    )
    preview = post("preview", ticket=ticket)
    assert preview.context["snapshot"]["total"] == 374
    assert (
        post(
            "import",
            ticket=preview.context["ticket"],
            owner="Google Research",
            name="MBPP",
            purpose="sft",
            count=100,
            question="text",
            answer="code",
            rights="on",
        ).status_code
        == 302
    )
    j = jobs.run_one()
    assert j.status == "done", j.result
    diff = post("compare", "history", operation=HubOperation.objects.get().pk).context[
        "diff"
    ]
    assert (diff["same"], diff["added"], diff["removed"]) == (100, 0, 0)

    assert len(list(services.current(p))) == 100
    assert all(
        row.data == json.loads(line)["messages"]
        for row, line in zip(
            services.current(p),
            Path("private/python_mbpp/pilot100.jsonl")
            .read_text(encoding="utf8")
            .splitlines(),
            strict=True,
        )
    )


def test_cloud_return(released, tmp_path):
    p, e, b, api, post = released
    cfg, _ = hf_publish.plan(p, e, "dataset", b.pk, "demo/source", True, "")
    source = hf_publish.publish(p, e, cfg, "source", api)
    api.run_job.return_value = SimpleNamespace(id="xyz")
    op = hf_publish.launch(
        p, e, source, "demo/out", 1, "t4-small", 20, "nonce", api, TOKEN
    )
    hf_publish.manage_cloud(op, api, "cancel")
    assert api.cancel_job.called and op.state == "stopping"
    params = json.loads(api.run_job.call_args.kwargs["env"]["STUDIO_CONFIG"])[
        "training"
    ]
    header = json.dumps({"model.lora_A": {}}).encode()
    weights = len(header).to_bytes(8, "little") + header + b"12"
    report = dict(
        config=params,
        history=[
            dict(epoch=0, val_loss=1, accuracy=0.3),
            dict(epoch=1, val_loss=0.6, train_loss=0.6, accuracy=0.6),
        ],
        before=1,
        after=0.6,
        completed_epochs=1,
        stopped_early=False,
        best_epoch=1,
        adapter_sha256=hashlib.sha256(weights).hexdigest(),
    )
    files = {
        "adapter_model.safetensors": weights,
        "adapter_config.json": b'{"peft_type":"LORA"}',
        "report.json": json.dumps(report).encode(),
    }
    for k, v in files.items():
        (tmp_path / k).write_bytes(v)
    api.inspect_job.return_value.status.stage = "COMPLETED"
    info = SimpleNamespace(
        private=True,
        sha="f" * 40,
        siblings=[SimpleNamespace(rfilename=k, size=len(v)) for k, v in files.items()],
    )
    api.model_info.return_value = info
    hf_publish.manage_cloud(op, api, "status")
    api.hf_hub_download.side_effect = lambda **kw: str(tmp_path / kw["filename"])
    info.private = False
    with pytest.raises(Problem):
        hf_publish.retrieve(op, e, api)
    info.private = True
    run = hf_publish.retrieve(op, e, api)
    assert hf_publish.retrieve(op, e, api).pk == run.pk
    assert Adapter.objects.filter(run=run).count() == 1


def test_private_and_diff(setup, monkeypatch):
    p, e, _, post = setup

    def locked(url, **kw):
        assert kw.pop("token") == TOKEN
        return fake(url, **kw)

    monkeypatch.setattr(hf_data, "fetch", locked)
    inspect = post("inspect", repo=REPO, token=TOKEN)
    option = inspect.context["options"][0]["ticket"]
    assert not post("preview", ticket=option).context.get("snapshot")
    preview = post("preview", ticket=option, token=TOKEN)
    assert TOKEN not in preview.content.decode()
    form = dict(
        ticket=preview.context["ticket"],
        owner="Google",
        name="Pilot",
        rights="on",
        purpose="sft",
        question="text",
        answer="code",
        count=100,
    )
    assert post("import", **form).status_code == 200 and not Job.objects.exists()
    assert post("import", **form, token=TOKEN).status_code == 302
    j = Job.objects.get()
    assert TOKEN not in str(j.args) and j.raw
    monkeypatch.setattr(
        hf_data, "fetch", lambda *a, **k: pytest.fail("worker accessed Hub")
    )
    assert jobs.run_one().status == "done"
    j.refresh_from_db()
    assert not j.raw
    op = HubOperation.objects.get()
    assert TOKEN not in str(op.details)

    def changed(url, **kw):
        data, sha = locked(url, **kw)
        if not sha:
            data["sha"] = "b" * 40
        if "rows" in data:
            data["rows"][0]["row"]["code"] = "replacement"
            if len(data["rows"]) >= 3:
                data["rows"][1], data["rows"][2] = data["rows"][2], data["rows"][1]
            for i, row in enumerate(data["rows"]):
                row["row_idx"] = i
        return data, "b" * 40

    monkeypatch.setattr(hf_data, "fetch", changed)
    diff = post("compare", "history", operation=op.pk, token=TOKEN).context["diff"]
    assert (diff["same"], diff["added"], diff["removed"]) == (99, 1, 1)
    assert services.current(p).count() == 100


def test_quote(setup):
    *_, post = setup
    for rate in ["-1", "0", "NaN", "1e9"]:
        assert not post(
            "estimate", "cloud", flavor="t4-small", minutes=30, rate=rate
        ).context.get("quote")
    assert (
        post("estimate", "cloud", flavor="t4-small", minutes=30).context["quote"][
            "cost"
        ]
        == "0.20"
    )
    assert (
        post("estimate", "cloud", flavor="l4x1", minutes=90, rate="2.25").context[
            "quote"
        ]["cost"]
        == "3.38"
    )


def test_header_scope(monkeypatch):
    import urllib.request
    from io import BytesIO

    def open_request(req, **kwargs):
        assert req.get_header("Authorization") == "Bearer " + TOKEN
        assert TOKEN not in req.full_url
        redirect = urllib.request.HTTPRedirectHandler().redirect_request(
            req, None, 302, "", {}, "https://example.org/"
        )
        assert not redirect.has_header("Authorization")
        data = BytesIO(b"{}")
        data.headers = {}
        return data

    monkeypatch.setattr(urllib.request, "urlopen", open_request)
    assert hf_data.fetch(hf_data.VIEWER + "/rows", token=TOKEN) == ({}, None)
    with pytest.raises(Problem):
        hf_data.fetch("https://example.org/", token=TOKEN)


def test_private_changed_page(setup, monkeypatch):
    p, e, _, post = setup

    def unstable(url, **kw):
        data, sha = fake(url, **kw)
        return data, ("f" * 40 if kw.get("offset") == 100 else sha)

    monkeypatch.setattr(hf_data, "fetch", unstable)
    meta = post("inspect", repo=REPO, token=TOKEN)
    preview = post("preview", ticket=meta.context["options"][0]["ticket"], token=TOKEN)
    response = post(
        "import",
        ticket=preview.context["ticket"],
        token=TOKEN,
        owner="Google",
        name="Pilot",
        rights="on",
        purpose="sft",
        question="text",
        answer="code",
        count=120,
    )
    assert "Версия набора изменилась" in response.content.decode()
    assert not Job.objects.exists() and not services.current(p).exists()


def test_compare_python_whitespace():
    def line(indent, newline):
        return encode(pair("Python", f"if True:{newline}{indent}pass")).encode()

    batch = SimpleNamespace(original=line("    ", "\n"))
    cfg = dict(repo=REPO, revision=SHA, offset=0, license="cc-by-4.0")
    for indent, same in [("    ", 1), ("  ", 0)]:
        assert (
            hf_review.compare_rows(
                batch, line(indent, "\r\n"), cfg, "pilot", cfg, 1, 0
            )["same"]
            == same
        )


@pytest.mark.skipif(not os.getenv("DS_HF_LIVE"), reason="requires Hub access")
def test_live_existing_pilot(setup):
    p, e, _, post = setup
    pilot = Path("private/python_mbpp/pilot100.jsonl").read_bytes()
    batch, _ = services.ingest(p, e, "Pilot original", "Google", "sft", pilot)
    meta = post("inspect", repo=REPO)
    ticket = next(
        x["ticket"]
        for x in meta.context["options"]
        if x["config"] == "full" and x["split"] == "train"
    )
    preview = post("preview", ticket=ticket)
    check = post(
        "compare_local",
        ticket=preview.context["ticket"],
        batch=batch.pk,
        count=100,
        question="text",
        answer="code",
    )
    assert check.context["diff"]["same"] == 100
    assert services.current(p).count() == 100 and not Job.objects.exists()
