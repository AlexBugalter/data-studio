"""Project-scoped Python verification. Only the WASI guest interprets submissions."""

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.http import JsonResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.views.decorators.cache import never_cache
from django.views.decorators.http import require_http_methods

from . import jobs, services
from .formats import Problem
from .models import Job
from .views import context

ROOT = Path(__file__).resolve().parents[1]
MBPP = ROOT / "private/python_mbpp/train.jsonl"
DIGEST = "d8752f39355326355c984a677db9d77aab62c9f32121cb6c5c8b8de306905c58"
EXTENDED = MBPP.with_name("mbpp500.jsonl")
EXTENDED_SHA = "38fa7018b5c062b1b46aea8d364a9dbc59c193fbe22fb5778c8b141c68061c73"
RUNNER = Path(__file__).with_name("python_wasi.py")


def bank_hash(ids):
    return EXTENDED_SHA if any(n is not None and n < 601 for n in ids) else DIGEST


def catalog():
    if not MBPP.is_file():
        return {}
    raw = MBPP.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise Problem("Контрольная сумма MBPP не совпала. Проверьте train.jsonl.")
    if EXTENDED.is_file():
        raw = EXTENDED.read_bytes()
        if hashlib.sha256(raw).hexdigest() != EXTENDED_SHA:
            raise Problem("Нарушена целостность MBPP 500.")
    return {x["text"]: x for x in map(json.loads, raw.splitlines())}


def solve(cases):
    try:
        proc = subprocess.run(
            [sys.executable, "-I", str(RUNNER)],
            input=json.dumps(cases).encode(),
            capture_output=True,
            timeout=30 + sum(max(3, len(case["tests"])) for case in cases),
            cwd=ROOT,
        )
    except subprocess.TimeoutExpired:
        raise Problem("Превышено время работы изолированного процесса.") from None
    if proc.returncode or len(proc.stdout.splitlines()) != len(cases):
        raise Problem(
            "WASI недоступен. Проверьте Wasmtime и пакет CPython командой python studio/python_wasi.py --install."
        )
    return [json.loads(x) for x in proc.stdout.splitlines()]


def rows(p):
    return (
        services.current(p).filter(item__batch__source__revoked=False).exclude(data=[])
    )


def match(row, bank):
    if not row.data or row.data[-1]["role"] != "assistant":
        return None
    prompts = [m["content"] for m in row.data if m["role"] == "user"]
    return bank.get(prompts[0]) if len(prompts) == 1 else None


def code(row):
    text = row.data[-1]["content"]
    block = re.fullmatch(
        r"\s*```(?:python|py)?[ \t]*\r?\n(.*?)\r?\n```\s*", text, re.S | re.I
    )
    return block[1] if block else text


def enqueue(p, u, f, bank):
    if f.get("project") != str(p.pk):
        raise Problem("Проект изменился.")
    action = f.get("action")
    custom = []
    if action == "batch":
        selected = [r for r in rows(p).iterator() if match(r, bank)]
        if not 1 <= len(selected) <= 500:
            raise Problem("Для пакета нужно от 1 до 500 совпадений MBPP.")
    elif action == "single":
        if not f.get("revision", "").isdigit():
            raise Problem("Выберите диалог.")
        row = get_object_or_404(rows(p), pk=int(f["revision"]))
        if not row.data or row.data[-1]["role"] != "assistant":
            raise Problem("Нет ответа для проверки.")
        selected = [row]
        custom = [s.strip() for s in f.get("tests", "").splitlines() if s.strip()]
        if len(custom) > 10 or any(
            not x.startswith("assert ") or len(x) > 1000 or "\x00" in x for x in custom
        ):
            raise Problem("Введите до 10 проверок assert, по одной на строку.")
        if not custom and not match(row, bank):
            raise Problem("Нужен хотя бы один тест assert.")
    else:
        raise Problem("Неизвестное действие.")
    return jobs.enqueue(
        p, u, "python", dict(revisions=[r.pk for r in selected], tests=custom)
    )


def execute(job):
    bank = catalog()
    selected = list(rows(job.project).filter(pk__in=job.args["revisions"]))
    if not selected or len(selected) != len(job.args["revisions"]):
        raise Problem("Редакция изменилась или источник отозван. Повторите проверку.")
    cases = []
    records = []
    for r in selected:
        spec = match(r, bank) or {}
        tests = job.args["tests"] or spec.get("test_list", []) + spec.get(
            "challenge_test_list", []
        )
        if not tests:
            raise Problem("Нет контрольных тестов.")
        cases.append(
            dict(
                code=code(r),
                setup="" if job.args["tests"] else spec["test_setup_code"],
                tests=tests,
            )
        )
        records.append(
            dict(
                item=r.item_id,
                revision=r.pk,
                version=r.number,
                task=None if job.args["tests"] else spec["task_id"],
                tests=tests,
            )
        )
    for rec, out in zip(records, solve(cases), strict=True):
        checks = []
        for test, (phase, error, line) in zip(
            rec.pop("tests"), out["results"], strict=True
        ):
            checks.append(
                dict(
                    test=test,
                    phase=phase,
                    error=error,
                    line=line,
                    ok=phase == "passed" and error == "OK" and line == 0,
                )
            )
        rec.update(
            checks=checks,
            ms=out["ms"],
            passed=sum(x["ok"] for x in checks),
            ok=all(x["ok"] for x in checks),
        )
    return dict(
        rows=records,
        total=len(records),
        passed=sum(r["ok"] for r in records),
        tests=sum(len(r["checks"]) for r in records),
        success=sum(r["passed"] for r in records),
        runtime="CPython 3.15.2 / WASI",
        mbpp=None if job.args["tests"] else bank_hash(rec["task"] for rec in records),
    )


@login_required
@never_cache
@require_http_methods(["GET", "POST"])
def center(request):
    p, _ = context(request)
    u = request.user
    services.access(p, u)
    try:
        bank = catalog()
    except Problem as exc:
        bank = {}
        messages.error(request, str(exc))
    if request.method == "POST":
        try:
            job = enqueue(p, u, request.POST, bank)
            return redirect(f"/python/?job={job.pk}")
        except Problem as exc:
            messages.error(request, str(exc))
    history = Job.objects.filter(project=p, kind="python").order_by("-pk")
    key = request.GET.get("job", "")
    job = get_object_or_404(history, pk=int(key)) if key.isdigit() else history.first()
    current = {
        r.item_id: r
        for r in rows(p).iterator()
        if r.data and r.data[-1]["role"] == "assistant"
    }
    item = request.GET.get("item", "")
    selected = current.get(int(item)) if item.isdigit() else None
    report = job.result if job else {}
    if report.get("rows"):
        for rec in report["rows"]:
            if rec["item"] not in current:
                report = {"error": "Часть источников недоступна. Повторите проверку."}
                break
            rec["stale"] = current[rec["item"]].pk != rec["revision"]
        if request.GET.get("download") and report.get("rows"):
            services.event(p, u, "python_report", job)
            return JsonResponse(
                report,
                headers={
                    "Content-Disposition": f"attachment; filename=python-{job.pk}.json"
                },
            )
    return render(
        request,
        "python_lab.html",
        dict(
            project=p,
            job=job,
            history=history.only("pk", "status", "created")[:20],
            report=report,
            selected=selected,
            items=current.values(),
            count=sum(bool(match(r, bank)) for r in current.values()),
            failed=request.GET.get("failed") == "1",
            matched=match(selected, bank) if selected else None,
        ),
    )
