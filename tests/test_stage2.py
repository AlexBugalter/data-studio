import pytest
from django.contrib.auth.models import User
from django.core.exceptions import PermissionDenied

from studio import jobs
from studio.checks import encode, parse
from studio.models import Batch, Comment, Job, Project, Revision
from studio.quality import examine, report
from studio.services import Problem, current, ingest, process, publish


def pair(text):
    return [
        {"role": "user", "content": text},
        {"role": "assistant", "content": "Ответ."},
    ]


@pytest.mark.parametrize(
    "text",
    [
        "Bearer FAKE_1234567890",
        "Пароль: abcdEF1234",
        "Меня зовут Анна Синтетическая",
        "My name is Alice Example",
        "Мене звати Ірина Пробна",
        "Тест 192.0.2.42",
        "ИНН: 1234567890",
        "Карта 4111 1111 1111 1111",
        "https://example.invalid/?access_token=fake123456",
        "token = fake12345678",
        "abc\u200b@example.invalid",
    ],
)
def test_mask(text):
    data, issue, n = parse(encode(pair(text)))
    assert issue == "masked" and n >= 1
    assert text.split()[-1] not in data[0]["content"]
    assert parse(encode(data)) == (data, "", 0)


def test_no_damage():
    data = pair("1.2.3.999\n    print(x)\n2026-12-15")
    assert parse(encode(data)) == (data, "", 0)


@pytest.fixture
def group(db):
    p = Project.objects.create(name="sample")
    a, b, r = [
        User.objects.create(username=name) for name in ["first", "second", "review"]
    ]
    p.editors.add(a, b)
    p.reviewers.add(r)
    return p, a, b, r


def test_collaboration(group, client):
    p, a, b, r = group
    ingest(p, a, "batch", "author", "sft", encode(pair("Тест")).encode())
    row = current(p).get()
    pk = row.item_id
    process(p, r, pk, 1, "comment", "Уточнить ответ")
    process(p, r, pk, 1, "accept")
    meta = dict(language="ru", domain="Тема", tags=["demo"], ratings={"1": 4})
    process(p, b, pk, 1, "edit", pair("Другой пример"), meta)
    with pytest.raises(Problem):
        process(p, a, pk, 1, "edit", pair("Конфликт"))
    with pytest.raises(Problem):
        publish(p, a)
    with pytest.raises(Problem):
        process(p, b, pk, 2, "comment", "Bearer test123456")
    assert Comment.objects.count() == 1
    assert Revision.objects.count() == 2
    assert current(p).get().ratings == {"1": 4}
    assert current(p).get().data == pair("Другой пример")
    process(p, r, pk, 2, "accept")
    assert bytes(publish(p, a).payload).decode().strip() == encode(
        pair("Другой пример")
    )
    client.force_login(r)
    assert client.get("/?tab=dashboard").context["metrics"]["good"] == 1
    assert client.post("/action/", {"op": "quality"}).status_code == 403
    with pytest.raises(PermissionDenied):
        process(p, r, pk, 2, "edit", pair("Test"))


def test_secret_blocks_release(group):
    p, a, b, r = group
    ingest(p, a, "demo", "test", "sft", encode(pair("safe")).encode())
    row = current(p).get()
    process(p, r, row.item_id, 1, "accept")
    with pytest.raises(Problem):
        process(p, a, row.item_id, 1, "edit", pair("password: synthetic123"))
    Revision.objects.filter(pk=row.pk).update(data=pair("password: synthetic123"))
    with pytest.raises(Problem):
        publish(p, a)
    rev = current(p).get()
    examine(rev)
    assert "synthetic123" not in str(rev.data)
    assert report([rev])["flags"]["risk"] == 1


def test_worker_interrupt(group, monkeypatch):
    p, a, *_ = group
    args = dict(name="demo", owner="test", purpose="sft")
    raw = encode(pair("Пример")).encode()
    job = jobs.enqueue(p, a, "import", args, raw)
    real = jobs.execute

    def crash(job):
        real(job)
        raise SystemExit(7)

    monkeypatch.setattr(jobs, "execute", crash)
    with pytest.raises(SystemExit):
        jobs.run_one()
    job.refresh_from_db()
    assert job.status == "queued" and bytes(job.raw) == raw
    assert not Batch.objects.exists()
    monkeypatch.setattr(jobs, "execute", real)
    assert jobs.run_one().status == "done"
    jobs.enqueue(p, a, "import", args, raw)
    assert not jobs.run_one().result["created"]
    assert Revision.objects.count() == 1
    jobs.enqueue(p, a, "quality")
    assert jobs.run_one().result["total"] == 1
    assert jobs.run_one() is None


def test_queue_retry_limit(group, monkeypatch):
    p, a, *_ = group
    jobs.enqueue(p, a, "quality")

    def fail(job):
        raise RuntimeError("sensitive")

    monkeypatch.setattr(jobs, "execute", fail)
    assert [jobs.run_one().status for _ in range(3)] == ["queued", "queued", "failed"]
    assert Job.objects.get().result == {"error": "RuntimeError"}


def test_empty_report(group, client):
    p, a, *_ = group
    client.force_login(a)
    assert client.get("/?tab=dashboard").context["metrics"]["total"] == 0
    assert client.get("/").status_code == 200


def test_labeled_token():
    data = pair("Token: [TOKEN_1]")
    assert parse(encode(data)) == (data, "", 0)
    assert parse(encode(pair("Token: sk-test-abcd123")))[0] == data


def test_full_batch(group, monkeypatch):
    monkeypatch.setattr("studio.formats.MAX_ROWS", 500)
    p, a, *_ = group
    raw = "\n".join(encode(pair(f"Пример {n}")) for n in range(500)).encode()
    args = dict(name="500", owner="demo", purpose="sft")
    jobs.enqueue(p, a, "import", args, raw)
    assert jobs.run_one().result["rows"] == 500
    jobs.enqueue(p, a, "quality")
    report_data = jobs.run_one().result
    assert report_data["total"] == 500 and report_data["answers"] == 500
    assert report_data["flags"]["duplicate"] == 0
    jobs.enqueue(p, a, "import", args, raw + b"\n{}")
    assert jobs.run_one().status == "failed"
    assert Revision.objects.count() == 500


def test_no_pairs_skips_revision_joins(group, monkeypatch):
    from studio import semantic

    p, a, *_ = group
    ingest(p, a, "no-pairs", "owner", "sft", encode(pair("Sample")).encode())
    rows = list(current(p))
    assert rows
    monkeypatch.setattr(
        semantic, "pairs", lambda project: pytest.fail("unnecessary joins")
    )
    semantic.connect(p, rows)
    assert rows[0].links == []
