"""Isolated local PostgreSQL benchmark. The live database is never used for writes."""

import csv
import io
import json
import os
import random
import statistics
import sys
import threading
import time
import uuid
import zipfile
from pathlib import Path

import psutil
import psycopg
from psycopg import sql

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings")
from django.conf import settings

OUT = Path("evidence/stage4")
OUT.mkdir(parents=True, exist_ok=True)
STAMP = Path("private/pilot-name")
SIZES = (1000, 10000, 50000)


def corpus(n):
    rng = random.Random(73)
    actions = "заменить получить заказать отправить найти выбрать восстановить исправить перевести сохранить открыть настроить добавить изменить посмотреть скачать".split()
    things = "счёт заказ билет отчёт файл адрес сертификат карту документ профиль пароль посылку договор заявку возврат товар подписку посылку чек запрос".split()
    places = "онлайн лично вечером утром в_офисе после_оплаты по_почте через_сайт в_приложении с_телефона на_складе без_регистрации".split()
    rows = []
    for i in range(n):
        q = f"Как {rng.choice(actions)} {rng.choice(things)} {rng.choice(places).replace('_', ' ')}? Номер {i:06d}"
        if i == 0:
            q = "Как вернуть деньги за билет?"
        if i == 1:
            q = "How can I get a refund for my ticket?"
        if i % 100 == 98:
            q = ""
        entry = {
            "messages": [
                dict(role="user", content=q),
                dict(role="assistant", content=f"Проверьте раздел помощи. Пример {i}."),
            ]
        }
        rows.append(rows[-2] if i % 100 == 99 else entry)
    k = n // 3
    table = io.StringIO()
    writer = csv.writer(table)
    writer.writerow(["question", "answer"])
    for x in rows[2 * k :]:
        writer.writerow([m["content"] for m in x["messages"]])
    z = io.BytesIO()
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("set/a.json", json.dumps(rows[:k], ensure_ascii=False))
        archive.writestr(
            "set/b.jsonl",
            "\n".join(json.dumps(x, ensure_ascii=False) for x in rows[k : 2 * k]),
        )
        archive.writestr("set/c.csv", table.getvalue())
    return z.getvalue()


def measure(fn):
    proc = psutil.Process()
    stop = threading.Event()
    peak = [proc.memory_info().rss]

    def watch():
        while not stop.wait(0.03):
            peak[0] = max(peak[0], proc.memory_info().rss)

    thread = threading.Thread(target=watch)
    thread.start()
    start = time.perf_counter()
    try:
        result = fn()
    finally:
        elapsed = time.perf_counter() - start
        stop.set()
        thread.join()
    return result, dict(
        seconds=round(elapsed, 3),
        peak_rss_mib=round(max(peak[0], proc.memory_info().rss) / 2**20, 1),
    )


def timed(fn, n):
    fn()
    samples = []
    for _ in range(n):
        start = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - start) * 1000)
    return dict(
        samples=n,
        median_ms=round(statistics.median(samples), 2),
        p95_ms=round(statistics.quantiles(samples, n=100, method="inclusive")[94], 2),
    )


def save(rec):
    (OUT / f"pilot-{rec['size']}.json").write_text(json.dumps(rec, indent=2))
    print(rec, flush=True)


def prepare(n):
    from studio.jobs import enqueue, run_one
    from studio.models import Project, User

    p = Project.objects.create(name=f"Bench {n}")
    u = User.objects.create_user(f"pilot{n}")
    p.editors.add(u)
    raw = corpus(n)
    rec = dict(size=n, zip_bytes=len(raw))

    def run(kind):
        enqueue(
            p,
            u,
            kind,
            dict(name="pilot", purpose="sft", owner="pilot", fmt="zip")
            if kind == "import"
            else None,
            raw if kind == "import" else b"",
        )
        job = run_one()
        assert job.status == "done", job.result
        return job.result

    imported, rec["import"] = measure(lambda: run("import"))
    report = rec["balance"] = imported["summary"]
    assert report["rows"] == sum(report["counts"].values()) == n
    assert report["quarantine"] == report["duplicates"] == n // 100
    rec["rows_per_second"] = round(n / rec["import"]["seconds"], 1)
    save(rec)
    info, rec["semantic"] = measure(lambda: run("semantic"))
    assert info["indexed"] == n - 2 * (n // 100)
    rec.update(info)
    save(rec)


def reads(n):
    from django.db.models import Count
    from django.test import Client

    from studio.jobs import enqueue, run_one
    from studio.models import Item, User
    from studio.semantic import search

    rec = json.loads((OUT / f"pilot-{n}.json").read_text())
    u = User.objects.get(username=f"pilot{n}")
    p = u.editing.get()
    breakdown = {}
    for row in (
        Item.objects.filter(batch__source__project=p)
        .values("origin__format", "issue")
        .annotate(total=Count("pk"))
    ):
        breakdown.setdefault(row["origin__format"], {})[row["issue"] or "clean"] = row[
            "total"
        ]
    assert {k: sum(v.values()) for k, v in breakdown.items()} == rec["balance"][
        "formats"
    ]
    rec["verified_by_format"] = breakdown
    if "warm_query" in rec and "baseline_query" not in rec:
        rec["baseline_query"] = rec["query"]
    c = Client(HTTP_HOST="localhost")
    c.force_login(u)
    ids = list(
        Item.objects.filter(batch__source__project=p)
        .order_by("pk")
        .values_list("pk", flat=True)
    )
    rng = random.Random(n)

    def request(path):
        response = c.get(path)
        assert response.status_code == 200, (response.status_code, path)
        return response

    def api():
        r = request(f"/api/v1/projects/{p.pk}/sessions/{rng.choice(ids)}/")
        assert r.json()["id"]

    def editor():
        pk = rng.choice(ids)
        r = request("/?id=" + str(pk))
        assert ("Диалог #" + str(pk).zfill(3)).encode() in r.content

    def semantic():
        assert search(p, "Как получить деньги обратно за билет?")

    def check():
        enqueue(p, u, "quality")
        job = run_one()
        assert job.status == "done" and job.result["total"] == n

    _, rec["quality"] = measure(check)
    for k, func, count in [
        ("api", api, 60),
        ("editor", editor, 30),
        ("query", semantic, 20),
    ]:
        rec[k], metrics = measure(lambda f=func, c=count: timed(f, c))
        rec[k]["peak_rss_mib"] = metrics["peak_rss_mib"]
    save(rec)


def interactive(n):
    from django.core.servers.basehttp import WSGIRequestHandler, WSGIServer
    from django.core.wsgi import get_wsgi_application
    from django.test import Client
    from playwright.sync_api import sync_playwright

    from studio.models import Item, User
    from studio.semantic import search

    u = User.objects.get(username=f"pilot{n}")
    p = u.editing.get()
    rec = json.loads((OUT / f"pilot-{n}.json").read_text())

    def query():
        assert search(p, "Как получить деньги обратно за билет?")

    _, rec["first_query"] = measure(query)
    rec["warm_query"], metrics = measure(lambda: timed(query, 20))
    rec["warm_query"]["peak_rss_mib"] = metrics["peak_rss_mib"]
    save(rec)
    ids = list(
        Item.objects.filter(batch__source__project=p)
        .order_by("pk")
        .values_list("pk", flat=True)
    )
    rng = random.Random(n)
    c = Client()
    c.force_login(u)
    with (
        WSGIServer(("127.0.0.1", 0), WSGIRequestHandler) as server,
        sync_playwright() as api,
    ):
        server.set_app(get_wsgi_application())
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            url = f"http://127.0.0.1:{server.server_port}"
            browser = api.chromium.launch(channel="msedge", headless=True)
            page = browser.new_page(viewport=dict(width=1440, height=960))
            cookie = settings.SESSION_COOKIE_NAME
            page.context.add_cookies(
                [dict(name=cookie, value=c.cookies[cookie].value, url=url)]
            )

            def visit():
                pk = rng.choice(ids)
                assert page.goto(f"{url}/?id={pk}").status == 200
                assert page.locator(".paper h2").inner_text() == f"Диалог #{pk:03d}"
                assert 1 <= page.locator(".record").count() <= 61

            rec["browser"] = timed(visit, 20)
            page.screenshot(path=str(OUT / f"editor-{n}.png"))
            browser.close()
            save(rec)
        finally:
            server.shutdown()


def main(mode):
    db = settings.DATABASES["default"]
    if mode == "prepare":
        name = "ds_pilot_" + uuid.uuid4().hex
        with STAMP.open("x") as marker:
            marker.write(name)
        with psycopg.connect(
            host=db["HOST"],
            port=db["PORT"],
            user=db["USER"],
            password=db["PASSWORD"],
            dbname="postgres",
            autocommit=True,
        ) as conn:
            conn.execute(
                sql.SQL("CREATE DATABASE {} TEMPLATE template0").format(
                    sql.Identifier(name)
                )
            )
    name = STAMP.read_text().strip()
    if name != "ds_pilot_" + uuid.UUID(hex=name.removeprefix("ds_pilot_")).hex:
        raise ValueError("Wrong pilot database")
    db["NAME"] = name
    if mode == "cleanup":
        with psycopg.connect(
            host=db["HOST"],
            port=db["PORT"],
            user=db["USER"],
            password=db["PASSWORD"],
            dbname="postgres",
            autocommit=True,
        ) as conn:
            conn.execute(sql.SQL("DROP DATABASE {}").format(sql.Identifier(name)))
        STAMP.unlink()
        return
    import django

    django.setup()
    from django.core.management import call_command

    if mode == "prepare":
        call_command("migrate", verbosity=0, interactive=False)
    for n in SIZES:
        if mode == "prepare":
            prepare(n)
        elif mode == "reads":
            reads(n)
        elif mode == "interactive":
            interactive(n)
        else:
            raise ValueError(mode)


if __name__ == "__main__":
    main(sys.argv[1])
