from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.http import JsonResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.views.decorators.cache import never_cache
from django.views.decorators.http import require_http_methods

from . import jobs, python_review, services
from . import python_independent as verify
from .formats import Problem
from .models import Job
from .preparation import integer
from .views import context


def launch(project, user, form):
    selected = verify.select(project)
    ids = [r.pk for r, s in selected]
    if form.get("item"):
        item = integer(form.get("item"))
        ids = [r.pk for r, s in selected if r.item_id == item]
        if not ids:
            raise Problem("Задача недоступна.")
    bench = None
    if form.get("bench"):
        base = get_object_or_404(
            Job,
            project=project,
            kind="pyreview",
            status="done",
            pk=integer(form["bench"]),
            args__mode="bench",
        )
        if set(base.args["revisions"]) != set(ids):
            raise Problem("Выберите сравнение тех же задач и редакций.")
        bench = base.pk
    return jobs.enqueue(
        project,
        user,
        "pyverify",
        dict(
            revisions=ids,
            tests=[],
            bench=bench,
            budget=integer(form.get("budget", "12"), 5, 50),
        ),
    )


def valid_report(project, job):
    result = job.result
    if job.status != "done" or result.get("mbpp") != verify.lab.EXTENDED_SHA:
        raise Problem("Отчёт ещё не готов или изменился снимок.")
    selected = verify.select(project, job.args["revisions"])
    if [r.pk for r, s in selected] != [r["revision"] for r in result["rows"]]:
        raise Problem("Нарушен состав отчёта.")
    return result


@login_required
@never_cache
@require_http_methods(["GET", "POST"])
def center(request):
    p, _ = context(request)
    user = request.user
    services.access(p, user)
    history = Job.objects.filter(project=p, kind="pyverify").order_by("-pk")
    benches = (
        Job.objects.filter(
            project=p, kind="pyreview", args__mode="bench", status="done"
        )
        .order_by("-pk")
        .defer("result")
    )
    ctx = dict(
        project=p,
        history=history.defer("result")[:30],
        benches=benches,
        models=[
            n
            for n in python_review.llm.MODELS
            if python_review.llm.weights(n).is_file()
        ],
    )
    try:
        if request.method == "POST":
            f = request.POST
            if f.get("project") != str(p.pk):
                raise Problem("Сменился проект.")
            if f.get("op") == "run":
                job = launch(p, user, f)
                return redirect(f"/python/verify/?job={job.pk}")
            if f.get("op") != "fix" or f.get("confirm") != "on":
                raise Problem("Подтвердите ожидаемый результат вручную.")
            job = get_object_or_404(history, pk=integer(f.get("job")))
            data = valid_report(p, job)
            row = next(
                (r for r in data["rows"] if r["task"] == integer(f.get("task"))), None
            )
            if not row or row["grade"] != "counterexample" or row["split"] != "train":
                raise Problem("Нет подтверждаемого контрпримера.")
            fix = python_review.enqueue(
                p,
                user,
                dict(
                    mode="fix",
                    first=f.get("model"),
                    revision=row["revision"],
                    extra=row["prop"]["example"],
                    confirmed="on",
                ),
            )
            return redirect(f"/python/review/?job={fix.pk}")
        q = request.GET
        job = (
            get_object_or_404(history, pk=integer(q.get("job")))
            if "job" in q
            else history.first()
        )
        ctx["job"] = job
        if job and job.status == "done":
            result = valid_report(p, job)
            if q.get("download"):
                services.event(p, user, "verification_export", job)
                return JsonResponse(
                    result,
                    headers={
                        "Content-Disposition": f"attachment; filename=mbpp-{job.pk}.json"
                    },
                )
            grade = q.get("grade", "")
            split = q.get("split", "")
            all_rows = list(verify.response_rows(result))
            rows = [
                r
                for r in all_rows
                if (not grade or r["grade"] == grade)
                and (not split or r["split"] == split)
            ]
            rows.sort(key=lambda r: (r["score"], r["task"]))
            ctx.update(
                result=result,
                rows=rows,
                grades=[
                    (k, label, result["counts"].get(k, 0))
                    for k, label in verify.GRADES.items()
                ],
                grade=grade,
                split=split,
            )
            if q.get("task"):
                task = integer(q.get("task"))
                case = next((r for r in all_rows if r["task"] == task), None)
                if case:
                    ctx.update(
                        case=case,
                        code=verify.lab.code(
                            verify.lab.rows(p).get(pk=case["revision"])
                        ),
                    )
    except Problem as exc:
        messages.error(request, str(exc))
    return render(request, "python_verification.html", ctx)
