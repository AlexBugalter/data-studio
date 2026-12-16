import io
import json
import zipfile

import pytest
from django.contrib.auth.models import User
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import Client

from studio import semantic
from studio.api import analysis, issue
from studio.builds import create, package
from studio.formats import read_rows
from studio.jobs import run_one
from studio.models import Batch, Item, Job, Project
from studio.services import Problem, current, ingest, process, revoke


def chat(q):
    return {
        "messages": [
            {"role": "user", "content": q},
            {"role": "assistant", "content": "Подробный ответ."},
        ]
    }


def archive(entries):
    blob = io.BytesIO()
    with zipfile.ZipFile(blob, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for k, v in entries.items():
            z.writestr(k, v)
    return blob.getvalue()


@pytest.fixture
def group(db):
    p = Project.objects.create(name="Pilot")
    e, r, x = [User.objects.create_user(n) for n in ["editor", "reviewer", "noaccess"]]
    p.editors.add(e)
    p.reviewers.add(r)
    return p, e, r, x


@pytest.mark.parametrize(
    "path",
    ["../a.csv", "C:/a.json", "/v.json", "evil\\bad.csv", "inner.zip", "readme.md"],
)
def test_archive_paths(path):
    with pytest.raises(Problem):
        list(read_rows(archive({path: "hello"}), "zip"))


def test_adapters():
    raw = b'\xef\xbb\xbfquestion;answer\r\n"Say\nhi";yes\r\n'
    assert list(read_rows(raw, "csv"))[0][2][0][0]["content"] == "Say\nhi"
    csv = "session_id,role,content\nx,user,a\ny,user,c\nx,assistant,b\ny,assistant,d"
    assert len(list(read_rows(csv.encode(), "csv"))) == 2
    single = {
        "conversations": [
            dict(**{"from": "human"}, value="Test"),
            dict(**{"from": "gpt"}, value="OK"),
        ]
    }
    assert (
        list(read_rows(json.dumps({"data": [single]}).encode(), "json"))[0][2][0][1][
            "role"
        ]
        == "assistant"
    )
    assert len(list(read_rows(b"[{},{}]", "json"))) == 2
    for raw, fmt in [
        (b"[]", "json"),
        (b"[{}", "json"),
        (b"x", "zip"),
        (b"a,b\n1,2", "csv"),
        (b"\xff", "jsonl"),
    ]:
        with pytest.raises(Problem):
            list(read_rows(raw, fmt))


def test_real_limit():
    rows = read_rows(b"{}\n" * 50001)
    for n in range(1, 50001):
        assert next(rows)[0] == n
    with pytest.raises(Problem, match="50 000"):
        next(rows)


def test_rollback(group):
    p, e, *_ = group
    raw = archive({"ok.jsonl": "{}\n" * 520, "bad.json": "["})
    with pytest.raises(Problem):
        ingest(p, e, "source", "owner", "sft", raw, fmt="zip")
    assert not Item.objects.exists() and not Batch.objects.exists()


def test_api(group):
    p, e, r, x = group
    url = f"/api/v1/projects/{p.pk}/"
    c = Client(enforce_csrf_checks=True)
    assert c.get(url + "sessions/").status_code == 401
    c.force_login(e)
    assert c.post(url + "quality/").status_code == 403
    c.logout()
    c.defaults["HTTP_AUTHORIZATION"] = "Bearer " + issue(e, p)
    assert c.get(f"/api/v1/projects/{p.pk + 1}/sessions/").status_code == 401

    def post(path, data, key, **headers):
        return c.post(
            url + path,
            data,
            content_type="application/json",
            HTTP_IDEMPOTENCY_KEY=key,
            **headers,
        )

    assert post("sources/", {}, "").status_code == 400
    source = post(
        "sources/", dict(name="A", owner="QA", purpose="sft", consent=True), "s"
    ).json()["id"]
    payload = dict(source_id=source, data=[chat("Один"), chat("Два")], consent=True)
    job = post("imports/", payload, "a")
    assert job.status_code == 202
    assert post("imports/", payload, "a").json() == job.json()
    assert post("imports/", {**payload, "data": []}, "a").status_code == 409
    assert Job.objects.count() == 1
    result = run_one()
    assert c.get(url + f"jobs/{result.pk}/").json()["result"]["rows"] == 2
    page = c.get(url + "sessions/?limit=1").json()
    item = page["next"]
    assert c.get(url + f"sessions/?after={item}").json()["results"][0]["id"] != item
    first = c.get(url + f"sessions/{item}/")
    assert first["ETag"] == '"1"'
    path = f"sessions/{item}/revisions/"
    assert post(path, chat("TEST"), "k").status_code == 412
    updated = post(path, chat("TEST"), "k", HTTP_IF_MATCH=first["ETag"])
    assert updated.status_code == 201
    rid = updated.json()["revision"]
    assert (
        post(path, chat("OLD"), "old", HTTP_IF_MATCH=first["ETag"]).status_code == 412
    )
    c.defaults["HTTP_AUTHORIZATION"] = "Bearer " + issue(r, p)
    assert post("imports/", payload, "another").status_code == 403
    assert (
        post(f"revisions/{rid}/reviews/", dict(decision="accept"), "r").status_code
        == 201
    )
    c.defaults["HTTP_AUTHORIZATION"] = "Bearer " + issue(x, p)
    assert c.get(url + "sessions/").status_code == 403
    c.defaults["HTTP_AUTHORIZATION"] = "Bearer " + issue(e, p)
    assert post(f"grants/{source}/revoke/", {}, "revoke").status_code == 200
    assert c.get(url + f"sessions/{item}/").status_code == 404


def test_mixed_zip(group, client):
    p, e, *_ = group
    client.force_login(e)
    blob = archive(
        {
            "a.csv": "in,out\none,two",
            "b.json": json.dumps([chat("Hello")]),
            "c.jsonl": json.dumps(chat("Hello")) + "\n{",
        }
    )
    args = dict(
        name="test",
        owner="QA",
        purpose="sft",
        consent="yes",
        mapping=json.dumps({"user": "in", "assistant": "out"}),
    )
    response = client.post(
        f"/api/v1/projects/{p.pk}/imports/",
        {**args, "file": SimpleUploadedFile("x.zip", blob)},
        HTTP_IDEMPOTENCY_KEY="zip",
    )
    assert response.status_code == 202
    job = run_one()
    assert (
        job.result["summary"]["duplicates"] == job.result["summary"]["quarantine"] == 1
    )
    assert job.result["rows"] == 4
    assert list(current(p))[2].item.origin == dict(
        row=1, file="c.jsonl", format="jsonl"
    )


def test_meaning(group, client):
    p, e, *_ = group
    questions = [
        "Как вернуть деньги за билет?",
        "How can I get a refund for my ticket?",
        "Столица Италии?",
    ]
    data = json.dumps([chat(q) for q in questions])
    batch, _ = ingest(p, e, "a", "QA", "sft", data.encode(), fmt="json")
    assert semantic.scan(p)["pairs"] == 1
    matches = semantic.search(p, questions[0])
    assert matches[1]["question"] == questions[1] and matches[1]["score"] > 0.80
    plan = create(p, e, 15, "Pilot").plan
    assert plan["rows"][0]["group"] == plan["rows"][1]["group"]
    client.force_login(e)
    assert client.get("/?tab=semantic").status_code == 200
    assert (
        client.post(
            f"/api/v1/projects/{p.pk}/search/", dict(query=questions[0])
        ).json()["results"]
        == matches
    )
    row = current(p).first()
    process(p, e, row.item_id, 1, "edit", chat("New")["messages"])
    assert not semantic.pairs(p).exists()
    assert len(semantic.search(p, questions[0])) == 2
    revoke(p, e, batch.source_id)
    with pytest.raises(Problem):
        semantic.search(p, questions[0])


def test_analysis():
    raw = package(
        {
            "train.jsonl": json.dumps(chat(" =demo")).encode(),
            "validation.jsonl": json.dumps(chat("Пример")).encode(),
        }
    )
    assert len(json.loads(analysis(raw, "json"))) == 2
    assert "' =demo" in analysis(raw, "csv").decode("utf-8-sig")


def test_empty_server_search(group, client):
    p, e, *_ = group
    raw = json.dumps([chat(f"Question {n}") for n in range(101)]).encode()
    ingest(p, e, "Queue", "QA", "sft", raw, fmt="json")
    client.force_login(e)
    response = client.get("/", {"q": "NoMatchXYZ"})
    assert b'id="server-filter"' in response.content
    assert "Нет совпадений" in response.content.decode()
    assert b'id="server-filter"' in client.get("/", {"page": "2"}).content
