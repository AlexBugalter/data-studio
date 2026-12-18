"""Project-scoped independent checks, adjudication, and release-aware curation."""

import hashlib
import io
import zipfile
from collections import Counter

from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.db import transaction
from django.http import HttpResponse, JsonResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.views.decorators.cache import never_cache
from django.views.decorators.http import require_http_methods

from . import (
    builds,
    jobs,
    services,
)
from . import python_oracle as oracle
from . import python_review as review
from . import python_rules as rules
from .checks import encode
from .formats import Problem
from .models import Job, LocalTask, PythonVerdict
from .preparation import integer
from .views import context


def source(p, pk, mode):
    return get_object_or_404(
        Job, pk=pk, project=p, kind="pyreview", status="done", args__mode=mode
    )


def inputs(p, args):
    audit = source(p, args["source"], "audit")
    model = args["model"]
    if model in audit.args["models"] or model not in review.llm.MODELS:
        raise Problem("Для проверки нужна другая локальная модель.")
    selected = review.dataset(p, args["revisions"])
    rows = audit.result["rows"]
    if [(r.item_id, s["task_id"]) for r, s in selected] != [
        (x["item"], x["task"]) for x in rows
    ]:
        raise Problem("Набор задач изменился.")
    blind = None
    if args.get("bench"):
        b = source(p, args["bench"], "bench")
        if (
            model not in b.args["models"]
            or b.args["revisions"] != audit.args["revisions"]
        ):
            raise Problem("Выберите сравнение тех же редакций с проверяющей моделью.")
        side = b.args["models"].index(model)
        blind = {x["task"]: x["answers"][side] for x in b.result["rows"]}
    return selected, rows, blind


def execute(job):
    selected, rows, blind = inputs(job.project, job.args)
    try:
        predictions = oracle.predict(job.args["model"], rows)
    except (OSError, RuntimeError, ValueError, KeyError, IndexError) as exc:
        raise Problem(
            "Проверьте GGUF, память и порт локального сервера 18963."
        ) from exc
    return oracle.report(selected, rows, predictions, blind)


def queue(p, u, f):
    a = source(p, integer(f.get("source")), "audit")
    items = [r["item"] for r in a.result["rows"]]
    current = {r.item_id: r.pk for r, s in review.dataset(p)}
    if not all(i in current for i in items):
        raise Problem("Не все задачи доступны.")
    args = dict(
        source=a.pk,
        model=f.get("model"),
        revisions=[current[i] for i in items],
        bench=integer(f["bench"]) if f.get("bench") else None,
    )
    inputs(p, args)
    return jobs.enqueue(p, u, "pyquality", args)


def enrich(run, history):
    latest = {(v.task, v.position): v for v in history}
    counts = Counter()
    for row in run.result["rows"]:
        for i, c in enumerate(row["checks"]):
            v = latest.get((row["task"], i))
            rule = rules.verdict(row["task"], c["test"])
            automatic = (
                "pending" if rule is None else "accept" if rule["valid"] else "reject"
            )
            action = v.decision if v else automatic
            c.update(
                position=i,
                rule=rule,
                action=action,
                label=oracle.LABELS[c["category"]],
                last=v.pk if v else 0,
            )
            counts[action] += 1
        checks = row["checks"]
        row["approved"] = [c["test"] for c in checks if c["action"] == "accept"]
        if row["baseline"] != row["base"] or any(
            not c["ok"] and c["action"] == "accept" for c in checks
        ):
            status = "defect"
        elif any(c["action"] == "pending" for c in checks):
            status = "review"
        elif not row["approved"]:
            status = "uncovered"
        else:
            status = "clean"
        row["status"] = status
        counts[status] += 1
    run.result.update(stats=dict(counts), rules=rules.VERSION)
    return run.result


def decisions(run):
    if not run.args.get("source"):
        return run.verdicts.all()
    return PythonVerdict.objects.filter(
        run__project=run.project,
        run__kind="pyquality",
        run__args__source=run.args["source"],
    )


def validated(p, run):
    if run.status != "done" or run.result.get("mbpp") not in (
        review.lab.DIGEST,
        review.lab.EXTENDED_SHA,
    ):
        raise Problem("Нет актуальной проверки.")
    selected = review.dataset(p, run.args["revisions"])
    if [r.pk for r, s in selected] != [x["revision"] for x in run.result["rows"]]:
        raise Problem("Изменился набор редакций.")
    return enrich(run, list(decisions(run).order_by("pk")))


def tests_of(result):
    return [
        dict(task=r["task"], tests=r["approved"])
        for r in result["rows"]
        if r["approved"]
    ]


@transaction.atomic
def action(p, u, f):
    run = get_object_or_404(
        Job.objects.select_for_update(),
        project=p,
        kind="pyquality",
        pk=integer(f.get("run")),
    )
    if run.args.get("source"):
        get_object_or_404(
            Job.objects.select_for_update(),
            project=p,
            pk=run.args["source"],
            kind="pyreview",
        )
    result = validated(p, run)
    op = f.get("op")
    if op == "train":
        build = get_object_or_404(
            p.build_set, state="released", pk=integer(f.get("build"))
        )
        blob = builds.fetch(p, u, build.pk, "training")
        allowed = {r["revision"] for r in result["rows"] if r["status"] == "clean"}
        train = [e for e in build.manifest["rows"] if e["split"] == "train"]
        with zipfile.ZipFile(io.BytesIO(blob)) as z:
            lines = z.read("train.jsonl").splitlines()
        if len(lines) != len(train):
            raise Problem("Не совпадает размер Train.")
        selected = {
            encode(r.data).encode()
            for r in review.lab.rows(p).filter(
                pk__in=allowed.intersection(e["revision"] for e in train)
            )
        }
        raw = b"".join(line + b"\n" for line in lines if line in selected)
        if not raw:
            raise Problem("Нет проверенных задач в Train этого выпуска.")
        services.event(p, u, "python_clean_train", run)
        return HttpResponse(
            raw,
            content_type="application/x-ndjson",
            headers={
                "Content-Disposition": f'attachment; filename="clean-{build.number}-{run.pk}.jsonl"',
                "X-Content-SHA256": hashlib.sha256(raw).hexdigest(),
            },
        )
    row = next((r for r in result["rows"] if r["task"] == integer(f.get("task"))), None)
    if not row:
        raise Problem("Задача не найдена.")
    if op == "fix":
        if row["status"] != "defect":
            raise Problem("Нет подтверждённой ошибки.")
        job = review.enqueue(
            p,
            u,
            dict(
                mode="fix",
                first=f.get("model"),
                revision=row["revision"],
                extra="\n".join(row["approved"]),
                confirmed="on",
            ),
        )
        return redirect(f"/python/review/?job={job.pk}")
    i = integer(f.get("position"), 0, len(row["checks"]) - 1)
    if integer(f.get("last"), 0) != row["checks"][i]["last"]:
        raise Problem("Решение изменилось. Обновите страницу.")
    note = f.get("comment", "").strip()
    if op not in ("accept", "reject", "pending") or not 1 <= len(note) <= 500:
        raise Problem("Укажите основание решения до 500 символов.")
    obj = PythonVerdict.objects.create(
        run=run, task=row["task"], position=i, author=u, decision=op, comment=note
    )
    services.event(p, u, "python_verdict", obj)
    return redirect(f"/python/quality/?run={run.pk}&task={row['task']}#case")


def compare(p, a, b, side_a, side_b):
    x = source(p, a, "bench")
    y = source(p, b, "bench")
    if (x.pk, side_a) == (y.pk, side_b):
        raise Problem("Выберите два разных результата.")
    for key in ("mbpp", "prompts_sha256", "system", "temperature", "seed", "limit"):
        if not x.result.get(key) == y.result.get(key) or key not in x.result:
            raise Problem("Несовместимые условия эксперимента.")
    review.dataset(p, x.args["revisions"])
    review.dataset(p, y.args["revisions"])

    def solved(job, index):
        return {r["task"]: r["answers"][index]["ok"] for r in job.result["rows"]}

    old, new = solved(x, side_a), solved(y, side_b)
    if old.keys() != new.keys() or not old:
        raise Problem("Выборки различаются.")
    return dict(
        before=x.args["models"][side_a],
        after=y.args["models"][side_b],
        total=len(old),
        a=sum(old.values()),
        b=sum(new.values()),
        delta=round(100 * (sum(new.values()) - sum(old.values())) / len(old), 2),
        gained=[k for k in old if new[k] and not old[k]],
        lost=[k for k in old if old[k] and not new[k]],
    )


@login_required
@never_cache
@require_http_methods(["GET", "POST"])
def center(request):
    p, _ = context(request)
    u = request.user
    services.access(p, u)
    history = Job.objects.filter(project=p, kind="pyquality").order_by("-pk")
    prev = (
        Job.objects.filter(project=p, kind="pyreview", status="done")
        .defer("result")
        .order_by("-pk")
    )
    ctx = dict(
        project=p,
        history=history.defer("result")[:30],
        audits=prev.filter(args__mode="audit"),
        benches=prev.filter(args__mode="bench"),
        models=[m for m in review.llm.MODELS if review.llm.weights(m).is_file()],
        ggufs=LocalTask.objects.filter(
            project=p, status="done", config__kind="gguf", build__state="released"
        ),
        builds=p.build_set.filter(state="released").only("number"),
    )
    try:
        if request.method == "POST":
            f = request.POST
            if f.get("project") != str(p.pk):
                raise Problem("Проект изменился.")
            if f.get("op") == "gguf":
                pk = integer(f.get("gguf"))
                base = f.get("model")
                if (
                    base not in review.llm.MODELS
                    or not review.llm.weights(base).is_file()
                ):
                    raise Problem("Укажите локальную базовую модель.")
                _, holdout = review.gguf(p, pk)
                ids = [r.pk for r, s in review.dataset(p) if r.pk in holdout]
                if not 1 <= len(ids) <= 500:
                    raise Problem("В Test сборки нужны от 1 до 500 задач MBPP.")
                job = jobs.enqueue(
                    p,
                    u,
                    "pyreview",
                    dict(
                        mode="bench",
                        models=[base, f"GGUF-{pk}"],
                        gguf=pk,
                        revisions=ids,
                    ),
                )
                return redirect(f"/python/review/?job={job.pk}")
            if f.get("op") == "refresh":
                old = get_object_or_404(
                    history, pk=integer(f.get("run")), status="done"
                )
                run = queue(p, u, old.args)
                return redirect(f"/python/quality/?run={run.pk}")
            if f.get("op") == "start":
                run = queue(p, u, f)
                return redirect(f"/python/quality/?run={run.pk}")
            if f.get("op") == "compare":
                ctx["comparison"] = compare(
                    p,
                    integer(f.get("before")),
                    integer(f.get("after")),
                    integer(f.get("a"), 0, 1),
                    integer(f.get("b"), 0, 1),
                )
            else:
                return action(p, u, f)
        q = request.GET
        run = (
            get_object_or_404(history, pk=integer(q["run"]))
            if "run" in q
            else history.first()
        )
        ctx["run"] = run
        if run and run.status == "done":
            result = validated(p, run)
            if q.get("download"):
                services.event(p, u, "python_qc_export", run)
                tests = q["download"] == "tests"
                return JsonResponse(
                    dict(
                        run=run.pk,
                        mbpp=result["mbpp"],
                        rules=rules.VERSION,
                        rows=tests_of(result),
                    )
                    if tests
                    else result,
                    headers={
                        "Content-Disposition": f"attachment; filename=python-{'checks' if tests else 'qc'}-{run.pk}.json"
                    },
                )
            rows = result["rows"]
            ctx.update(
                result=result,
                rows=[
                    r for r in rows if not q.get("status") or r["status"] == q["status"]
                ],
            )
            if q.get("task"):
                task = integer(q["task"])
                ctx.update(
                    case=next((r for r in rows if r["task"] == task), None),
                    reviews=decisions(run)
                    .filter(task=task)
                    .select_related("author")
                    .order_by("-pk"),
                )
    except Problem as exc:
        messages.error(request, str(exc))
    return render(request, "python_quality.html", ctx)
