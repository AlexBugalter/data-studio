from difflib import ndiff

from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.core.exceptions import PermissionDenied
from django.core.paginator import Paginator
from django.db import transaction
from django.http import HttpResponse, JsonResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.views.decorators.cache import never_cache
from django.views.decorators.http import require_POST

from . import builds, semantic
from . import services as svc
from .api import export
from .checks import encode, parse
from .formats import MAX_BYTES, detect
from .jobs import enqueue
from .models import Build, Comment, Item, Job, Release, Source
from .pages import page_data
from .quality import FLAGS, examine, report


def context(request):
    user = request.user
    selected = request.session.get("project_id")
    project = (
        user.editing.filter(pk=selected).first()
        or user.reviewing.filter(pk=selected).first()
    )
    project = project or user.editing.first() or user.reviewing.first()
    if not project:
        raise PermissionDenied
    return project, project.editors.filter(pk=user.pk).exists()


@login_required
@never_cache
def workspace(request):
    project, editor = context(request)
    if request.method == "GET" and request.GET.get("project"):
        from django.db.models import Q

        from .models import Project

        chosen = get_object_or_404(
            Project.objects.filter(
                Q(editors=request.user) | Q(reviewers=request.user)
            ).distinct(),
            pk=request.GET["project"],
        )
        request.session["project_id"] = chosen.pk
        return redirect("/")
    if request.method == "POST" and request.POST.get("switch_project"):
        from django.db.models import Q

        from .models import Project

        chosen = get_object_or_404(
            Project.objects.filter(
                Q(editors=request.user) | Q(reviewers=request.user)
            ).distinct(),
            pk=request.POST["switch_project"],
        )
        request.session["project_id"] = chosen.pk
        return redirect("/")
    tab = request.GET.get("tab", "editor")
    if tab == "experiments":
        from .experiments import page as experiments_page

        return experiments_page(request, project, editor)
    page = None
    params = ""
    pair_page = None
    if tab == "semantic":
        pair_page = Paginator(
            semantic.pairs(project)
            .select_related("left", "right")
            .order_by("-score", "pk"),
            30,
        ).get_page(request.GET.get("page"))
        for pair in pair_page:
            for r in (pair.left, pair.right):
                cleaned, _, _ = parse(encode(r.data))
                r.preview = semantic.text_of(cleaned)[:400]
    if (
        tab in ("editor", "import", "semantic")
        and not request.GET.get("review")
        and Item.objects.filter(batch__source__project=project)[100:101].exists()
    ):
        rows, totals, page, params = page_data(project, request)
        total_rows = totals["total"]
        summary = dict(
            flags={
                **dict.fromkeys(FLAGS, ""),
                "ready": totals["ready"],
                "pending": totals["pending"],
            }
        )
    else:
        rows = list(svc.current(project))
        semantic.connect(project, rows)
        for row in rows:
            examine(row)
        summary = report(rows)
        total_rows = len(rows)
    versions = (
        project.build_set.defer("training", "holdout")
        .select_related("author", "parent", "publisher")
        .order_by("-number")
    )
    candidate = versions.filter(state="draft").first() if page is None else None
    status = (
        builds.assess(candidate, [r for r in rows if not r.item.batch.source.revoked])
        if candidate
        else {}
    )
    review = request.GET.get("review")
    if review:
        if (
            not candidate
            or str(candidate.pk) != review
            or status.get("stale")
            or not status.get("queue")
        ):
            return redirect("/?tab=export")
        waiting = {r["item"] for r in status["queue"]}
        rows = [r for r in rows if r.item_id in waiting]
    history_versions = list(versions[:1]) if tab == "dashboard" else []
    diff = None
    detail = None
    journal = []
    if tab == "export":
        history_versions = list(versions)
        journal = project.event_set.select_related("actor").order_by("-pk")[:100]
        published = [v for v in history_versions if v.released]
        if published:
            detail = next(
                (b for b in published if str(b.pk) == request.GET.get("version")),
                published[0],
            )
            base = next(
                (b for b in published if str(b.pk) == request.GET.get("base")),
                detail.parent,
            )
            if base:
                diff = dict(base=base, **builds.compare(base, detail))
    pending = summary["flags"]["pending"]
    accepted = summary["flags"]["ready"]
    flag = request.GET.get("flag", "")
    source = request.GET.get("source", "")
    matches = [
        r
        for r in rows
        if (not flag or flag in r.flags)
        and (not source or str(r.item.batch.source_id) == source)
    ]
    active = next((r for r in rows if str(r.item_id) == request.GET.get("id")), None)
    if not active:
        active = next(
            (r for r in matches if r.state == "На проверке"),
            matches[0] if matches else None,
        )
    history = []
    notes = []
    languages = {
        "ru": "Русский",
        "uk": "Українська",
        "en": "English",
        "mixed": "Смешанный",
        "other": "Другой",
    }
    counts = [(key, label, summary["flags"][key]) for key, label in FLAGS.items()]
    jobs = (
        list(project.job_set.defer("raw").order_by("-pk")[:10])
        if tab == "dashboard"
        else []
    )
    for job in jobs:
        job.stale = (
            job.result.get("fingerprint", summary["fingerprint"])
            != summary["fingerprint"]
        )

    related = None
    if active and not active.item.batch.source.revoked:
        notes = (
            Comment.objects.filter(revision__item=active.item)
            .select_related("author", "revision")
            .order_by("-pk")
        )
        history = list(
            active.item.revisions.filter(number__lt=active.number)
            .select_related("author")
            .order_by("-number")
        )

        def lines(data):
            return [m["role"] + " · " + m["content"] for m in data]

        for old in history:
            old.data = parse(encode(old.data))[0]
            old.diff = [
                x
                for x in ndiff(lines(old.data), lines(active.data))
                if not x.startswith("?")
            ]
        active.messages = [
            dict(**m, score=active.ratings.get(str(i), 0))
            for i, m in enumerate(active.data)
        ]
        related = next((r for r in rows if r.item_id == active.item.related_id), None)
        if active.item.related_id and not related:
            related = (
                svc.current(project)
                .filter(
                    item_id=active.item.related_id, item__batch__source__revoked=False
                )
                .first()
            )
            if related:
                examine(related)
    releases = (
        list(project.release_set.defer("payload").order_by("-pk"))
        if tab == "export"
        else []
    )
    for item in releases:
        item.revoked = item.sources.filter(revoked=True).exists()
    return render(
        request,
        "workspace.html",
        dict(
            project=project,
            page=page,
            params=params,
            pair_page=pair_page,
            index_count=semantic.embeddings(project).count()
            if tab == "semantic"
            else 0,
            total_rows=total_rows,
            candidate=candidate,
            status=status,
            review=review,
            versions=history_versions,
            detail=detail,
            diff=diff,
            journal=journal,
            editor=editor,
            rows=rows,
            notes=notes,
            metrics=summary,
            counts=counts,
            languages=languages,
            jobs=jobs,
            flag=flag,
            source=source,
            active=active,
            history=history,
            related=related,
            tab=tab,
            pending=pending,
            accepted=accepted,
            sources=project.source_set.all().order_by("pk"),
            releases=releases,
        ),
    )


@login_required
@require_POST
def action(request):
    project, editor = context(request)
    form = request.POST
    op = form.get("op")
    back = "/"
    try:
        if op in ("freeze", "publish", "withdraw"):
            back = "/?tab=export"
            if op == "freeze":
                builds.create(
                    project, request.user, int(form["rate"]), form["description"]
                )
                messages.success(request, "Состав версии зафиксирован.")
            else:
                selected = get_object_or_404(project.build_set, pk=int(form["build"]))
                if op == "publish":
                    builds.release(project, request.user, selected.pk)
                    messages.success(request, "Выпущены учебный и тестовый пакеты.")
                else:
                    builds.withdraw(project, request.user, selected.pk)
                    messages.success(request, "Доступ к версии закрыт.")
            return redirect(back)
        if op == "semantic":
            enqueue(project, request.user, "semantic")
            messages.success(request, "Индексация поставлена в очередь.")
            return redirect("/?tab=dashboard")
        if op == "dismiss":
            svc.access(project, request.user)
            with transaction.atomic():
                project = type(project).objects.select_for_update().get(pk=project.pk)
                pair = get_object_or_404(semantic.pairs(project), pk=int(form["pair"]))
                pair.dismissed = True
                pair.save(update_fields=["dismissed"])
                svc.event(project, request.user, "dismiss_pair", pair)
            return redirect("/?tab=semantic")
        if op == "quality":
            enqueue(project, request.user, "quality")
            messages.success(request, "Проверка поставлена в очередь.")
            return redirect("/?tab=dashboard")
        if op == "import":
            back = "/?tab=import"
            uploaded = request.FILES.get("file")
            text = form.get("text", "")
            if bool(uploaded) == bool(text.strip()) or form.get("consent") != "yes":
                raise svc.Problem("Выберите один способ ввода и подтвердите права.")
            raw = uploaded.read(MAX_BYTES + 1) if uploaded else text.encode()
            fmt = detect(uploaded.name) if uploaded else form.get("format", "jsonl")
            mapping = {
                k: form[k].strip()
                for k in ("user", "assistant", "system", "messages")
                if form.get(k, "").strip()
            }
            if form.get("background") or len(raw) > 1000000 or fmt == "zip":
                enqueue(
                    project,
                    request.user,
                    "import",
                    dict(
                        name=form["name"],
                        owner=form["owner"],
                        purpose=form["purpose"],
                        fmt=fmt,
                        mapping=mapping,
                    ),
                    raw,
                )
                messages.success(request, "Импорт поставлен в очередь.")
                return redirect("/?tab=dashboard")
            batch, new = svc.ingest(
                project,
                request.user,
                form["name"],
                form["owner"],
                form["purpose"],
                raw,
                fmt,
                mapping,
            )
            messages.success(
                request,
                f"Строк в партии — {batch.item_set.count()}."
                if new
                else "Эта партия уже загружена.",
            )
            return redirect("/?id=" + str(batch.item_set.order_by("line").first().pk))
        if op == "release":
            back = "/?tab=export"
            svc.publish(project, request.user)
            messages.success(request, "Сборка готова для скачивания.")
        elif op == "revoke":
            back = "/?tab=export"
            svc.revoke(project, request.user, int(form["source"]))
            messages.success(
                request, "Источник отозван. Зависимые сборки заблокированы."
            )
        else:
            pk = int(form["item"])
            back = f"/?id={pk}"
            data = None
            meta = None
            if op == "comment":
                data = form["body"]
            if op in ("edit", "preview"):
                svc.access(project, request.user)
                data = [
                    dict(role=r, content=c)
                    for r, c in zip(
                        form.getlist("role"), form.getlist("content"), strict=True
                    )
                ]
                if form.get("system", "").strip():
                    data.insert(0, dict(role="system", content=form["system"]))
                if op == "preview":
                    cleaned, issue, n = parse(encode(data))
                    return JsonResponse(dict(data=cleaned, issue=issue, count=n))
                if "domain" in form:
                    offset = int(bool(form.get("system", "").strip()))
                    ratings = {
                        str(i + offset): int(x)
                        for i, x in enumerate(form.getlist("rating"))
                        if x
                    }
                    meta = dict(
                        domain=form["domain"].strip(),
                        language=form.get("language", ""),
                        tags=list(
                            dict.fromkeys(
                                t.strip()
                                for t in form.get("tags", "").split(",")
                                if t.strip()
                            )
                        ),
                        ratings=ratings,
                    )
            svc.process(project, request.user, pk, int(form["version"]), op, data, meta)
            if op == "edit":
                messages.success(
                    request, "Создана новая редакция. Нужно повторное ревью."
                )
                if request.headers.get("X-Editor"):
                    return JsonResponse({"next": back})
            elif op == "comment":
                messages.success(request, "Комментарий добавлен.")
            else:
                back = (
                    "/?review=" + str(int(form["review"]))
                    if form.get("review", "").isdigit()
                    else "/"
                )
                messages.success(request, "Решение сохранено.")
    except Build.DoesNotExist:
        return HttpResponse(status=404)
    except svc.Problem as err:
        if request.headers.get("X-Editor"):
            return JsonResponse({"error": str(err)}, status=409)
        messages.error(request, str(err))
    except (ValueError, KeyError, Source.DoesNotExist):
        return HttpResponse("Некорректная форма", status=400)
    return redirect(back)


@login_required
@never_cache
def artifact(request, pk):
    project, _ = context(request)
    release = get_object_or_404(Release, project=project, pk=pk)
    try:
        payload = svc.download(project, request.user, pk)
    except svc.Problem as err:
        return HttpResponse(str(err), status=409)
    if "manifest" in request.GET:
        return JsonResponse({"sha256": release.digest, "rows": release.manifest})
    return HttpResponse(
        payload,
        content_type="application/x-ndjson",
        headers={"Content-Disposition": f'attachment; filename="sft-{pk}.jsonl"'},
    )


@login_required
@never_cache
def quality_file(request, pk):
    project, _ = context(request)
    job = get_object_or_404(Job, project=project, kind="quality", status="done", pk=pk)
    response = JsonResponse(
        job.result, json_dumps_params={"ensure_ascii": False, "indent": 2}
    )
    response["Content-Disposition"] = f'attachment; filename="quality-{pk}.json"'
    return response


@login_required
@never_cache
def package(request, pk, kind):
    project, _ = context(request)
    b = get_object_or_404(project.build_set.only("number"), pk=pk)
    try:
        if kind in ("csv", "json", "colab"):
            from .controls import parameters

            return export(
                project,
                request.user,
                pk,
                kind,
                parameters(request.GET) if kind == "colab" else None,
            )
        data = builds.fetch(project, request.user, pk, kind)
    except PermissionDenied:
        svc.event(project, request.user, "deny_package", b)
        raise
    except svc.Problem as exc:
        svc.event(project, request.user, "integrity_failed", b)
        return HttpResponse(str(exc), status=409)
    return HttpResponse(
        data,
        content_type="application/zip",
        headers={
            "Content-Disposition": f'attachment; filename="dataset-v{b.number}-{kind}.zip"'
        },
    )
