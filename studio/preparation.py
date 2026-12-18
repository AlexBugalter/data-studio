import json

from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.core.paginator import Paginator
from django.db import transaction
from django.http import HttpResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.utils import timezone
from django.views.decorators.cache import never_cache
from django.views.decorators.http import require_http_methods

from . import builds, jobs, planning
from . import inference_review as ai
from . import services as s
from .checks import BLOCKED, encode, parse
from .formats import Problem
from .models import Assignment, PrepTemplate, Project, Proposal
from .views import context


def integer(value, low=1, high=2147483647):
    if (
        not str(value).isascii()
        or not str(value).isdigit()
        or len(str(value)) > 10
        or not low <= int(value) <= high
    ):
        raise Problem(f"Ожидается число от {low} до {high}.")
    return int(value)


def eligible(p):
    return (
        s.current(p)
        .filter(item__batch__source__revoked=False, item__batch__source__purpose="sft")
        .exclude(item__issue__in=BLOCKED | {"order"})
        .exclude(decision__critical=True)
    )


def check_source(p, pk):
    row = eligible(p).filter(pk=pk).first()
    if not row or parse(encode(row.data)) != (row.data, "", 0):
        raise Problem("Редакция устарела, отозвана или содержит ошибки.")
    if Assignment.objects.filter(
        project=p, key__in=planning.identifiers(row), split__in=["validation", "test"]
    ).exists():
        raise Problem("Контрольные данные исключены из подготовки.")
    return row


def check_new(p, data):
    key = planning.digest(["prompt", planning.prompt(data)])
    if (
        parse(encode(data)) != (data, "", 0)
        or not planning.prompt(data)
        or Assignment.objects.filter(project=p, key=key).exists()
    ):
        raise Problem("Недопустимый или уже использованный вопрос.")
    if any(
        planning.prompt(other) == planning.prompt(data)
        for other in s.current(p).values_list("data", flat=True).iterator()
    ):
        raise Problem("Такой вопрос уже есть в проекте.")


def pair(q, a):
    return [dict(role="user", content=q), dict(role="assistant", content=a)]


def execute(job):
    proposal = Proposal.objects.get(job=job)
    args = job.args
    model = ai.choices(job.project).get(args["model"])
    if not model:
        raise Problem("Модель недоступна. Проверьте центр моделей.")
    if proposal.original_id:
        row = check_source(job.project, proposal.original_id)
        payload = ai.analyze(model, args["template"], row.data)
        check_source(job.project, row.pk)
        payload["combined_tags"] = list(dict.fromkeys([*row.tags, *payload["tags"]]))
    else:
        payload = ai.generate(model, args["template"], args["topic"], args["index"])
        check_new(job.project, pair(payload["question"], payload["answer"]))
    proposal.payload = payload
    proposal.status = "pending"
    proposal.save()
    return dict(proposal=proposal.pk)


def templates(p, u):
    return PrepTemplate.objects.filter(project=p, author=u)


def queue(p, u, f, models):
    key = f.get("model")
    if key not in models:
        raise Problem("Выберите доступную локальную модель.")
    template = ai.DEFAULT
    if f.get("template"):
        template = get_object_or_404(templates(p, u), pk=integer(f["template"])).body
    args = dict(model=key, label=models[key]["label"], template=template)
    limit = integer(f.get("limit", "1"), 1, 100)
    if f.get("mode") == "synthetic":
        args["topic"] = ai.safe(f.get("topic"), 500)
        ids = [None] * limit
    elif f.get("mode") == "review":
        rows = eligible(p)
        if f.get("item"):
            rows = rows.filter(item_id=integer(f["item"]))
        else:
            rows = rows.filter(
                item__batch__source_id=integer(f.get("source")),
                item_id__gt=integer(f.get("after", "0"), 0),
            )
        ids = list(rows.values_list("pk", flat=True)[:limit])
        if not ids:
            raise Problem("Нет подходящих диалогов для обработки.")
    else:
        raise Problem("Выберите режим.")
    with transaction.atomic():
        for index, pk in enumerate(ids, 1):
            job = jobs.enqueue(p, u, "prep", dict(args, index=index))
            Proposal.objects.create(job=job, original_id=pk)
    return len(ids)


@transaction.atomic
def decide(p, u, f):
    Project.objects.select_for_update().get(pk=p.pk)
    s.access(p, u)
    obj = get_object_or_404(
        Proposal.objects.select_for_update(of=("self",)),
        pk=integer(f.get("proposal")),
        job__project=p,
    )
    if obj.status != "pending":
        raise Problem("Предложение недоступно или уже рассмотрено.")
    if f["op"] == "reject":
        obj.status = "rejected"
    else:
        answer = ai.safe(f.get("answer"))
        if obj.original_id:
            row = check_source(p, obj.original_id)
            ai.check_answer(row.data[-2]["content"], answer)
            data = row.data[:-1] + [dict(role="assistant", content=answer)]
            obj.dpo = f.get("dpo") == "on"
            if obj.dpo and data == row.data:
                raise Problem("Для DPO ответы должны различаться.")
            meta = dict(
                domain=ai.safe(f.get("domain"), 60),
                tags=list(
                    dict.fromkeys(
                        ai.safe(t, 32)
                        for t in f.get("tags", "").split(",")
                        if t.strip()
                    )
                ),
                language=row.language,
                ratings={} if data != row.data else row.ratings,
            )
            obj.output = s.process(p, u, row.item_id, row.number, "edit", data, meta)
        else:
            if f.get("rights") != "on":
                raise Problem("Подтвердите права на обучение.")
            q = ai.safe(f.get("question"))
            ai.check_answer(q, answer)
            data = pair(q, answer)
            check_new(p, data)
            batch, created = s.ingest(
                p,
                u,
                f"Синтетика · {obj.job_id}",
                ai.safe(f.get("owner"), 100),
                "sft",
                encode(data).encode(),
            )
            if not created or batch.item_set.get().issue:
                raise Problem("Синтетический пример не прошёл проверку импорта.")
            obj.output = s.current(p).get(item__batch=batch)
        obj.status = "applied"
    obj.decided_by = u
    obj.decided = timezone.now()
    obj.save()
    s.event(p, u, "prep_" + obj.status, obj)
    return obj


@transaction.atomic
def export(p, u, pk):
    Project.objects.select_for_update().get(pk=p.pk)
    build = get_object_or_404(p.build_set, pk=pk)
    builds.fetch(p, u, pk, "training")
    ids = [e["revision"] for e in build.manifest["rows"] if e["split"] == "train"]
    lines = []
    for obj in (
        Proposal.objects.filter(
            job__project=p,
            status="applied",
            dpo=True,
            output_id__in=ids,
            output__decision__accepted=True,
            original__item__batch__source__revoked=False,
        )
        .exclude(original__decision__critical=True)
        .select_related("original", "output")
        .order_by("pk")
    ):
        old, new = obj.original.data, obj.output.data
        if (
            old[:-1] != new[:-1]
            or old == new
            or obj.original.item_id != obj.output.item_id
            or any(
                s.body_hash(r.data) != r.body_hash for r in (obj.original, obj.output)
            )
        ):
            raise Problem("Нарушена целостность пары.")
        lines.append(
            json.dumps(
                dict(prompt=old[:-1], chosen=new[-1:], rejected=old[-1:]),
                ensure_ascii=False,
            )
        )
        s.event(p, u, "dpo_export", obj)
    if not lines:
        raise Problem("Нет пар Train с независимым одобрением новой редакции.")
    return HttpResponse(
        "\n".join(lines) + "\n",
        content_type="application/x-ndjson",
        headers={"Content-Disposition": f'attachment; filename="dpo-{pk}.jsonl"'},
    )


@login_required
@never_cache
@require_http_methods(["GET", "POST"])
def prep(request):
    p, _ = context(request)
    u = request.user
    s.access(p, u)
    f = request.POST
    if request.method == "POST":
        try:
            if f.get("project") != str(p.pk):
                raise Problem("Проект изменился. Обновите страницу.")
            op = f.get("op")
            if op == "template":
                obj, _ = PrepTemplate.objects.update_or_create(
                    project=p,
                    author=u,
                    name=ai.safe(f.get("name"), 60),
                    defaults={"body": ai.safe(f.get("body"), 2000)},
                )
                s.event(p, u, "prep_template", obj)
                messages.success(request, "Шаблон сохранён.")
            elif op == "queue":
                count = queue(p, u, f, ai.choices(p))
                messages.success(request, f"Добавлено заданий в очередь — {count}.")
            elif op in ("apply", "reject"):
                obj = decide(p, u, f)
                messages.success(
                    request,
                    "Создана редакция для ревью."
                    if obj.output_id
                    else "Предложение отклонено.",
                )
            elif op == "export":
                return export(p, u, integer(f.get("build")))
            else:
                raise Problem("Неизвестная операция.")
        except Problem as exc:
            messages.error(request, str(exc))
        return redirect("/prep/")
    rows = (
        Proposal.objects.filter(job__project=p)
        .exclude(original__item__batch__source__revoked=True)
        .exclude(output__item__batch__source__revoked=True)
    )
    status = request.GET.get("status", "")
    if status == "failed":
        rows = rows.filter(job__status="failed")
    elif status in ("pending", "rejected", "applied"):
        rows = rows.filter(status=status)
    page = Paginator(
        rows.select_related(
            "original", "output", "job", "job__author", "decided_by"
        ).order_by("-pk"),
        10,
    ).get_page(request.GET.get("page"))
    return render(
        request,
        "prep.html",
        dict(
            project=p,
            models=ai.choices(p).values(),
            templates=templates(p, u),
            default=ai.DEFAULT,
            sources=p.source_set.filter(purpose="sft", revoked=False),
            builds=p.build_set.filter(state="released").only("number"),
            page=page,
            status=status,
            item=request.GET.get("item", ""),
        ),
    )
