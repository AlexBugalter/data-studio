"""Blind comparisons and optional follow-up experiments on current MBPP revisions."""

import hashlib
import json
import statistics
from collections import Counter

from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.db import transaction
from django.http import JsonResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.views.decorators.cache import never_cache
from django.views.decorators.http import require_http_methods

from . import (
    jobs,
    preparation,
    services,
)
from . import python_blind as llm
from . import python_lab as lab
from . import python_tasks as tasks
from .formats import Problem
from .models import Job, LocalTask, Proposal
from .preparation import integer
from .views import context

EDGE = "Create five distinct valid Python edge case tests for this function. Include small values, duplicates, zero and boundary inputs where applicable. Only lines of the form assert function(literal_arguments) == literal_expected_value. No code solution. /no_think"
FIX = "Correct the candidate for this task. Return only the complete Python function and any imports. Use the required function name. No tests, examples or explanation. /no_think"


def dataset(p, ids=None):
    bank = lab.catalog()
    qs = lab.rows(p)
    if ids is not None:
        qs = qs.filter(pk__in=ids)
    selected = [(r, lab.match(r, bank)) for r in qs.iterator() if lab.match(r, bank)]
    selected.sort(key=lambda pair: pair[1]["task_id"])
    if ids is not None and [r.pk for r, _ in selected] != ids:
        raise Problem("Изменились редакции или права. Проведите новый запуск.")
    return selected


def passed(check):
    return check == ["passed", "OK", 0]


def evaluate(selected, answers):
    cases = [
        dict(
            code=tasks.extract(answer["raw"]),
            setup=s["test_setup_code"],
            tests=s["test_list"],
        )
        for (_, s), answer in zip(selected, answers, strict=True)
    ]
    ratings = []
    for case, result, answer in zip(cases, lab.solve(cases), answers, strict=True):
        checks = result["results"]
        ok = len(checks) == len(case["tests"]) and all(map(passed, checks))
        error = next((c[1] for c in checks if not passed(c)), "")
        ratings.append(
            dict(
                code=case["code"],
                stop=answer["stop"],
                tokens=answer["tokens"],
                ms=result["ms"],
                stats=tasks.metrics(case["code"]),
                checks=checks,
                success=sum(map(passed, checks)),
                ok=ok,
                error=error,
            )
        )
    return ratings


def summarize(name, ratings):
    correct = sum(r["ok"] for r in ratings)
    return dict(
        name=name,
        passed=correct,
        rate=round(100 * correct / len(ratings), 2),
        tests=sum(r["success"] for r in ratings),
        errors=dict(Counter(r["error"] for r in ratings if not r["ok"])),
        truncated=sum(r["stop"] == "length" for r in ratings),
        median=statistics.median(r["ms"] for r in ratings),
    )


def compare(selected, names, outputs):
    columns = [evaluate(selected, outputs[n]) for n in names]
    return comparison_report(selected, names, columns)


def comparison_report(selected, names, columns):
    report = []
    for (row, s), a, b in zip(selected, *columns, strict=True):
        report.append(
            dict(
                item=row.item_id,
                revision=row.pk,
                task=s["task_id"],
                question=s["text"],
                signature=tasks.interface(s),
                answers=[a, b],
                outcome="both"
                if a["ok"] and b["ok"]
                else "first"
                if a["ok"]
                else "second"
                if b["ok"]
                else "neither",
            )
        )
    return dict(
        mode="bench",
        rows=report,
        summary=[summarize(n, c) for n, c in zip(names, columns, strict=True)],
        counts={
            k: sum(x["outcome"] == k for x in report)
            for k in ["both", "first", "second", "neither"]
        },
        total=len(report),
        tests=sum(len(s["test_list"]) for _, s in selected),
        seed=1729,
        temperature=0,
        limit=448,
        mbpp=lab.bank_hash(s["task_id"] for _, s in selected),
        prompts_sha256=hashlib.sha256(
            json.dumps([tasks.prompt(s) for _, s in selected]).encode()
        ).hexdigest(),
        system=llm.SYSTEM,
    )


def generate(name, prompts, system):
    try:
        return llm.generate(name, prompts, system)
    except (OSError, RuntimeError, ValueError, KeyError, IndexError) as exc:
        raise Problem(
            "Локальная генерация не завершена. Проверьте память, сервер и порт 18963."
        ) from exc


def saved_answer(project, source, revision, side):
    run = get_object_or_404(
        Job,
        project=project,
        pk=source,
        kind="pyreview",
        status="done",
        args__mode="bench",
    )
    row = next((r for r in run.result["rows"] if r["revision"] == revision), None)
    if row is None or side not in (0, 1):
        raise Problem("Нет такого ответа в сравнении.")
    return row["answers"][side]["code"]


def audit(selected, outputs):
    cases = []
    records = []
    for (row, s), answer in zip(selected, outputs, strict=True):
        tests = tasks.edges(s, answer["raw"])
        records.append(
            dict(
                item=row.item_id,
                revision=row.pk,
                task=s["task_id"],
                question=s["text"],
                checks=[],
            )
        )
        if tests:
            cases.append(dict(code=s["code"], setup=s["test_setup_code"], tests=tests))
            records[-1]["index"] = len(cases) - 1
    if not cases:
        raise Problem("Модель не предложила новых проверок.")
    results = lab.solve(cases)
    for rec in records:
        if "index" in rec:
            i = rec.pop("index")
            rec["checks"] = [
                dict(test=t, valid=passed(c), error=c[1])
                for t, c in zip(cases[i]["tests"], results[i]["results"], strict=True)
            ]
        rec["suspect"] = any(not c["valid"] for c in rec["checks"])
    return dict(
        mode="audit",
        rows=records,
        total=len(records),
        covered=len(cases),
        tests=sum(len(r["checks"]) for r in records),
        disputed=sum(not c["valid"] for r in records for c in r["checks"]),
        suspect=sum(r["suspect"] for r in records),
    )


def gguf(project, pk):
    from . import builds, local

    task = get_object_or_404(
        LocalTask,
        project=project,
        pk=pk,
        status="done",
        config__kind="gguf",
        build__state="released",
    )
    local.authorize(task)
    builds.verify(task.build, "training")
    path = local.directory(task) / "model.gguf"
    if path.is_symlink() or not path.is_file():
        raise Problem("Нет локального GGUF.")
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != task.progress.get(
            "checksum"
        ):
            raise Problem("Изменился файл GGUF.")
    return path, {
        x["revision"] for x in task.build.manifest["rows"] if x["split"] == "test"
    }


def execute(job):
    args = job.args
    selected = dataset(job.project, args["revisions"])
    names = args["models"]
    prompts = [tasks.prompt(s) for _, s in selected]
    if args.get("gguf"):
        path, holdout = gguf(job.project, args["gguf"])
        if not set(args["revisions"]) <= holdout:
            raise Problem("Нужны только задачи Test.")
        outputs = {names[0]: generate(names[0], prompts, llm.SYSTEM)}
        outputs[names[1]] = llm.generate(
            names[1], prompts, llm.SYSTEM, verified_path=path
        )
        return compare(selected, names, outputs)
    if args["mode"] == "audit":
        return audit(selected, generate(names[0], prompts, EDGE))
    if args["mode"] == "bench":
        return compare(
            selected, names, {n: generate(n, prompts, llm.SYSTEM) for n in names}
        )
    ((row, s),) = selected
    original = (
        saved_answer(job.project, args["source"], row.pk, args["side"])
        if args.get("source")
        else lab.code(row)
    )
    if args["mode"] == "edges":
        raw = generate(names[0], prompts, EDGE)[0]["raw"]
        tests = tasks.edges(s, raw)
        if not tests:
            raise Problem(
                "Модель не предложила новых допустимых проверок с литералами."
            )
        ref, candidate = lab.solve(
            [
                dict(code=code, setup=s["test_setup_code"], tests=tests)
                for code in (s["code"], original)
            ]
        )
        return dict(
            mode="edges",
            item=row.item_id,
            task=s["task_id"],
            checks=[
                dict(test=t, valid=passed(a), ok=passed(b), error=b[1])
                for t, a, b in zip(
                    tests, ref["results"], candidate["results"], strict=True
                )
            ],
        )
    extra = args.get("extra", [])
    if extra:
        selected = [(row, dict(s, test_list=s["test_list"] + extra))]
    previous = evaluate(selected, [dict(raw=original, stop="source", tokens=0)])[0]
    if previous["ok"]:
        raise Problem("Исходный ответ уже проходит тесты MBPP.")
    question = (
        prompts[0] + "\nCandidate:\n" + original + "\nFailure: " + previous["error"]
    )
    if extra:
        question += "\nVerified additional tests:\n" + "\n".join(extra)
    fixed = evaluate(selected, generate(names[0], [question], FIX))[0]
    return dict(
        mode="fix", item=row.item_id, task=s["task_id"], before=previous, after=fixed
    )


@transaction.atomic
def draft(p, user, job):
    if (
        job.project_id != p.pk
        or job.args.get("source")
        or job.status != "done"
        or job.result.get("mode") != "fix"
        or not job.result["after"]["ok"]
        or job.result["before"]["ok"]
    ):
        raise Problem("Нужно исправление, прошедшее все тесты.")
    row = preparation.check_source(p, job.args["revisions"][0])
    answer = job.result["after"]["code"]
    if not answer or answer == lab.code(row):
        raise Problem("Нет нового ответа.")
    proposal, created = Proposal.objects.get_or_create(
        job=job,
        defaults=dict(
            original=row,
            status="pending",
            payload=dict(
                answer=answer,
                score=5,
                category="code",
                tags=["python", "mbpp"],
                combined_tags=list(dict.fromkeys([*row.tags, "python", "mbpp"])),
                factual="Пройдены тесты MBPP",
                logical="Проверьте дополнительные случаи перед принятием.",
            ),
        ),
    )
    if created:
        services.event(p, user, "python_draft", proposal)
    return proposal


def enqueue(p, u, f):
    mode = f.get("mode")
    if mode not in ("bench", "edges", "fix", "audit"):
        raise Problem("Неизвестный режим.")
    names = [f.get("first")]
    if mode == "bench":
        names.append(f.get("second"))
    if (
        len(set(names)) != len(names)
        or not llm.EXE.exists()
        or any(n not in llm.MODELS or not llm.weights(n).is_file() for n in names)
    ):
        raise Problem("Выберите доступные разные модели.")
    selected = dataset(
        p, None if mode in ("bench", "audit") else [integer(f.get("revision"))]
    )
    if not 1 <= len(selected) <= 500 or len({s["task_id"] for _, s in selected}) != len(
        selected
    ):
        raise Problem("Нужны от 1 до 500 уникальных задач MBPP.")
    source = None
    side = None
    extra = []
    if mode == "fix" and f.get("extra", "").strip():
        extra = tasks.edges(selected[0][1], f["extra"])
        if (
            len(extra) != len([x for x in f["extra"].splitlines() if x.strip()])
            or f.get("confirmed") != "on"
        ):
            raise Problem("Подтвердите до пяти новых проверок assert с литералами.")
    if f.get("source") and mode in ("edges", "fix"):
        source = integer(f.get("source"))
        side = integer(f.get("side"), 0, 1)
        saved_answer(p, source, selected[0][0].pk, side)
    elif mode == "fix":
        preparation.check_source(p, selected[0][0].pk)
    return jobs.enqueue(
        p,
        u,
        "pyreview",
        dict(
            mode=mode,
            extra=extra,
            source=source,
            side=side,
            models=names,
            revisions=[r.pk for r, _ in selected],
            label="Python · " + names[0],
            model=names[0],
            template=FIX
            if mode == "fix"
            else EDGE
            if mode in ("edges", "audit")
            else llm.SYSTEM,
        ),
    )


@login_required
@never_cache
@require_http_methods(["GET", "POST"])
def center(request):
    p, _ = context(request)
    u = request.user
    services.access(p, u)
    history = Job.objects.filter(project=p, kind="pyreview").order_by("-pk")
    selected = []
    job = None
    result = {}
    try:
        selected = dataset(p)
        if request.method == "POST":
            f = request.POST
            if f.get("project") != str(p.pk):
                raise Problem("Сменился проект.")
            if f.get("mode") == "draft":
                draft(p, u, get_object_or_404(history, pk=integer(f.get("job"))))
                return redirect("/prep/?status=pending")
            job = enqueue(p, u, f)
            return redirect(f"/python/review/?job={job.pk}")
        job = (
            get_object_or_404(history, pk=integer(request.GET["job"]))
            if "job" in request.GET
            else history.first()
        )
        if job and job.status == "done":
            if not set(job.args["revisions"]).issubset({r.pk for r, _ in selected}):
                raise Problem("Состав или доступ изменился. Повторите проверку.")
            result = job.result
            if request.GET.get("download"):
                services.event(p, u, "python_analysis", job)
                return JsonResponse(
                    result,
                    headers={
                        "Content-Disposition": f"attachment; filename=python-lab-{job.pk}.json"
                    },
                )
    except Problem as exc:
        messages.error(request, str(exc))
    return render(
        request,
        "python_review.html",
        dict(
            project=p,
            selected=selected,
            models=[n for n in llm.MODELS if llm.weights(n).exists()],
            job=job,
            result=result,
            history=history.only("pk", "status", "created", "args")[:20],
            filter=request.GET.get("filter", ""),
        ),
    )
