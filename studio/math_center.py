from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.core.paginator import Paginator
from django.db import transaction
from django.db.models import Count, F, IntegerField, Sum
from django.db.models.functions import Cast
from django.shortcuts import get_object_or_404, redirect, render
from django.views.decorators.cache import never_cache
from django.views.decorators.http import require_http_methods

from . import inference_review as ai
from . import jobs
from . import services as s
from .formats import Problem
from .math_blind import predict
from .models import MathCheck
from .preparation import check_source, eligible, integer
from .views import context

STATES = {
    "conflict": "Расхождение",
    "verified": "Пересчитано",
    "consistent": "Согласовано",
    "unknown": "Без вывода",
}


def execute(job):
    from .math_verify import verify

    obj = MathCheck.objects.get(job=job)
    row = check_source(job.project, obj.revision_id)
    q, a = [x["content"] for x in row.data[-2:]]
    keys = job.args["models"]
    available = ai.choices(job.project) if keys else {}
    predictions = []
    for key in keys:
        if key in available:
            predictions.append(predict(available[key], q))
        else:
            predictions.append(dict(model=key, error="Экземпляр недоступен"))
    check_source(job.project, row.pk)
    obj.report = verify(q, a, predictions)
    obj.save(update_fields=["report"])
    return {"check": obj.pk, "state": obj.report["state"]}


def metrics(rows):
    counts = {k: 0 for k in STATES}
    tp = fp = fn = labelled = 0
    for entry in rows.values("report__state", "truth").annotate(n=Count("pk")):
        state = entry["report__state"]
        if state not in STATES:
            continue
        n = entry["n"]
        counts[state] += n
        truth = entry["truth"]
        if not truth:
            continue
        labelled += n
        if state == "conflict":
            if truth == "error":
                tp += n
            else:
                fp += n
        elif truth == "error":
            fn += n

    def ratio(n, d):
        return f"{100 * n / d:.1f}%" if d else "—"

    totals = rows.aggregate(
        steps=Sum(Cast("report__checked_steps", IntegerField())),
        bad=Sum(Cast("report__bad_steps", IntegerField())),
    )
    return dict(
        steps=totals["steps"] or 0,
        bad=totals["bad"] or 0,
        total=sum(counts.values()),
        cards=[(k, STATES[k], v) for k, v in counts.items()],
        labelled=labelled,
        tp=tp,
        fp=fp,
        fn=fn,
        precision=ratio(tp, tp + fp),
        recall=ratio(tp, tp + fn),
    )


@transaction.atomic
def submit(p, u, f, models):
    keys = list(dict.fromkeys(f.getlist("models")))
    if len(keys) > 3 or any(k not in models for k in keys):
        raise Problem("Выберите до трёх доступных моделей.")
    rows = eligible(p)
    if f.get("item"):
        rows = rows.filter(item_id=integer(f["item"]))
    else:
        rows = rows.filter(
            item__batch__source_id=integer(f.get("source")),
            item_id__gt=integer(f.get("after", "0"), 0),
        )
    ids = list(
        rows.values_list("pk", flat=True)[: integer(f.get("limit", "1"), 1, 100)]
    )
    if not ids:
        raise Problem("Нет подходящих диалогов.")
    for pk in ids:
        job = jobs.enqueue(p, u, "math", dict(models=keys))
        MathCheck.objects.create(job=job, revision_id=pk)
    return len(ids)


@transaction.atomic
def revise(p, u, rows, f):
    from .math_verify import verify
    from .models import Project

    Project.objects.select_for_update().get(pk=p.pk)
    obj = get_object_or_404(
        rows.select_for_update(of=("self",)),
        pk=integer(f.get("check")),
        job__status="done",
    )
    rev = check_source(p, obj.revision_id)
    q, a = [m["content"] for m in rev.data[-2:]]
    source = verify(q, a)
    if (
        not source.get("draft")
        or not obj.report.get("draft")
        or f.get("confirm") != "on"
    ):
        raise Problem("Подтвердите ручную проверку доступного исправления.")
    answer = ai.safe(f.get("answer"))
    check = verify(q, answer)
    if (
        check["state"] not in ("consistent", "verified")
        or check["proof"] != source["proof"]
        or check["method"] != source["method"]
    ):
        raise Problem("Правка не прошла повторный расчёт. Исходная редакция сохранена.")
    new = s.process(
        p,
        u,
        rev.item_id,
        rev.number,
        "edit",
        rev.data[:-1] + [dict(role="assistant", content=answer)],
    )
    s.event(p, u, "math_revision", obj)
    return new.item_id


@login_required
@never_cache
@require_http_methods(["GET", "POST"])
def center(request):
    p, _ = context(request)
    u = request.user
    s.access(p, u)
    rows = MathCheck.objects.filter(
        job__project=p,
        revision__item__batch__source__project=p,
        revision__item__batch__source__revoked=False,
        revision__number=F("revision__item__version"),
    )
    if request.method == "POST":
        f = request.POST
        try:
            if f.get("project") != str(p.pk):
                raise Problem("Сменился проект.")
            if f.get("op") == "queue":
                n = submit(p, u, f, ai.choices(p) if f.getlist("models") else {})
                messages.success(request, f"В очереди — {n}.")
            elif f.get("op") == "manual":
                from .math_verify import verify

                result = verify(
                    ai.safe(f.get("question"), 2000), ai.safe(f.get("answer"), 6000)
                )
                messages.info(
                    request,
                    f"{STATES[result['state']]} · {result['note']} Итог {result['final'] or '—'}, расчёт {result['proof'] or '—'}.",
                )
            elif f.get("op") == "revise":
                item = revise(p, u, rows, f)
                messages.success(
                    request, "Создана новая редакция для независимого ревью."
                )
                return redirect(f"/?id={item}")
            elif f.get("truth") in ("ok", "error", ""):
                with transaction.atomic():
                    obj = get_object_or_404(
                        rows.select_for_update(of=("self",)),
                        pk=integer(f.get("check")),
                        job__status="done",
                    )
                    check_source(p, obj.revision_id)
                    obj.truth = f["truth"]
                    obj.reviewer = u
                    obj.save(update_fields=["truth", "reviewer"])
                    s.event(p, u, "math_label", obj)
            else:
                raise Problem("Неизвестная операция.")
        except Problem as exc:
            messages.error(request, str(exc))
        return redirect(request.get_full_path())
    latest = rows.order_by("revision_id", "-pk").distinct("revision_id").values("pk")
    rows = rows.filter(pk__in=latest)
    summary = metrics(rows)
    if request.GET.get("download") == "json":
        from django.http import JsonResponse

        data = list(
            rows.filter(job__status="done")
            .order_by("revision__item_id")
            .values("revision__item_id", "revision_id", "job_id", "truth", "report")
        )
        s.event(p, u, "math_export", p)
        response = JsonResponse(
            dict(project=p.pk, summary=summary, rows=data),
            json_dumps_params={"ensure_ascii": False},
        )
        response["Content-Disposition"] = f'attachment; filename="math-{p.pk}.json"'
        return response
    state = request.GET.get("state", "")
    if state == "draft":
        rows = rows.filter(report__version="11.2").exclude(report__draft="")
    elif state == "steps":
        rows = rows.filter(report__bad_steps__gt=0)
    elif state in STATES:
        rows = rows.filter(report__state=state)
    elif state in ("queued", "failed"):
        rows = rows.filter(job__status=state)
    page = Paginator(
        rows.select_related("revision", "job", "reviewer").order_by(
            "revision__item_id"
        ),
        15,
    ).get_page(request.GET.get("page"))
    for obj in page:
        obj.label = STATES.get(
            obj.report.get("state"),
            "Ошибка" if obj.job.status == "failed" else "В очереди",
        )
        obj.question = obj.revision.data[-2]["content"]
        obj.solution = obj.revision.data[-1]["content"].split("</think>")[-1]
    return render(
        request,
        "math.html",
        dict(
            project=p,
            page=page,
            summary=summary,
            state=state,
            item=request.GET.get("item", ""),
            sources=p.source_set.filter(purpose="sft", revoked=False),
            models=ai.choices(p).values(),
        ),
    )
