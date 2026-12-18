import time
from types import SimpleNamespace

from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.core.exceptions import PermissionDenied
from django.db import transaction
from django.shortcuts import get_object_or_404, redirect, render
from django.views.decorators.cache import never_cache
from django.views.decorators.http import require_http_methods

from . import catalog, local, services
from .colab import MODEL, REVISION
from .controls import parameters
from .models import LocalTask, TrainingProfile
from .training import chart
from .views import context

LABELS = dict(
    queued="В очереди",
    running="В работе",
    pausing="Запрошена пауза",
    paused="На паузе",
    stopping="Остановка",
    done="Завершено",
    cancelled="Остановлено",
    failed="Ошибка",
)


@transaction.atomic
def submit(project, user, form):
    if form.get("project") != str(project.pk):
        raise PermissionDenied
    action = form.get("action")
    if action in ("hide", "show", "default"):
        services.access(project, user)
        item = form.get("model_id")
        if item not in catalog.models():
            raise services.Problem("Модель не найдена")
        project = type(project).objects.select_for_update().get(pk=project.pk)
        pref = project.model_preferences
        hidden = set(pref.get("hidden", []))
        if action == "hide":
            hidden.add(item)
            if pref.get("default") == item:
                pref.pop("default")
        else:
            hidden.discard(item)
        if action == "default":
            pref["default"] = item
        pref["hidden"] = sorted(hidden)
        project.save(update_fields=["model_preferences"])
        services.event(project, user, "model_" + action, project)
        return None
    if action == "remove_profile":
        services.access(project, user)
        profile = get_object_or_404(
            TrainingProfile,
            project=project,
            author=user,
            pk=int(form.get("preset", "")),
        )
        services.event(project, user, "profile_delete", profile)
        profile.delete()
        return None
    if action == "download":
        services.access(project, user)
        try:
            repo = catalog.repository(form.get("repo", "").strip())
        except ValueError as exc:
            raise services.Problem(str(exc)) from exc
        task = LocalTask.objects.create(
            project=project, author=user, config=dict(kind="download", model=repo)
        )
    elif action in ("train", "profile"):
        project = type(project).objects.select_for_update().get(pk=project.pk)
        services.access(project, user)
        cfg = parameters(form)
        engine = form.get("engine")
        if engine not in ("unsloth", "peft", "qlora", "unsloth4"):
            raise services.Problem("Неизвестный движок")
        available = catalog.models()
        model_id = form.get(
            "model_id",
            project.model_preferences.get("default", catalog.key(MODEL, REVISION)),
        )
        if model_id not in available or model_id in project.model_preferences.get(
            "hidden", []
        ):
            raise services.Problem("Выберите установленную модель.")
        info = available[model_id]
        if cfg["max_length"] > info["context"]:
            raise services.Problem("Длина превышает контекст модели.")
        cfg.update(
            model=info["repo"],
            revision=info["revision"],
            engine=engine,
            model_id=model_id,
            estimate=catalog.estimate(
                info, cfg["max_length"], engine in ("qlora", "unsloth4")
            ),
        )
        if action == "profile":
            name = form.get("profile_name", "").strip()
            if not 1 <= len(name) <= 90 or "\x00" in name:
                raise services.Problem("Укажите имя профиля.")
            profile, _ = TrainingProfile.objects.update_or_create(
                project=project, author=user, name=name, defaults=dict(config=cfg)
            )
            services.event(project, user, "profile_save", profile)
            return None
        value = form.get("build", "")
        build = (
            None
            if value == "demo"
            else get_object_or_404(project.build_set, state="released", pk=int(value))
        )
        task = LocalTask.objects.create(
            project=project, author=user, config=dict(cfg, engine=engine), build=build
        )
    else:
        pk = int(form.get("task", ""))
        if action == "quantize":
            services.access(project, user)
            fmt = form.get("quant")
            if fmt not in ("Q4_K_M", "Q5_K_M", "Q8_0"):
                raise services.Problem("Неизвестный формат GGUF.")
            original = get_object_or_404(
                LocalTask,
                project=project,
                pk=pk,
                status="done",
                config__kind="gguf",
                source__run__adapter__archived=False,
            )
            if original.config.get("quant") or (
                original.build_id and original.build.state != "released"
            ):
                raise services.Problem("Выберите доступный GGUF F16.")
            cfg = dict(
                original.config,
                quant=fmt,
                original=pk,
                original_sha=original.progress["checksum"],
            )
            task = LocalTask.objects.create(
                project=project,
                author=user,
                build=original.build,
                source=original.source,
                config=cfg,
            )
        elif action in ("evaluate", "gguf"):
            services.access(project, user, review=action == "evaluate")
            source = get_object_or_404(
                LocalTask,
                project=project,
                pk=pk,
                status="done",
                source=None,
                run__adapter__archived=False,
            )
            if source.build_id and source.build.state != "released":
                raise PermissionDenied
            task = LocalTask.objects.create(
                project=project,
                author=user,
                build=source.build,
                source=source,
                config=dict(
                    source.config,
                    kind=action,
                    model=source.config.get("model", MODEL),
                    revision=source.config.get("revision", REVISION),
                ),
            )
        else:
            local.control(project, user, pk, action)
            return pk
    services.event(project, user, "local_" + action, task)
    return task.pk


@login_required
@never_cache
@require_http_methods(["GET", "POST"])
def center(request):
    project, editor = context(request)
    if request.method == "POST":
        try:
            pk = submit(project, request.user, request.POST)
        except (ValueError, LocalTask.DoesNotExist) as exc:
            messages.error(
                request,
                str(exc)
                if isinstance(exc, services.Problem)
                else "Проверьте выбранную задачу.",
            )
            return redirect("/local/")
        if pk is None:
            messages.success(request, "Изменения сохранены")
            return redirect("/local/")
        return redirect(f"/local/?task={pk}")
    reviewer = project.reviewers.filter(pk=request.user.pk).exists()
    query = (
        LocalTask.objects.filter(project=project)
        .select_related("build")
        .defer("build__training", "build__holdout", "build__plan", "build__manifest")
        .order_by("-pk")
    )
    tasks = list(query[:30])
    selected = request.GET.get("task", "")
    focus = next((t for t in tasks if str(t.pk) == selected), None)
    if not focus and selected.isdecimal() and len(selected) < 16:
        focus = query.filter(pk=int(selected)).first()
        if focus:
            tasks.append(focus)
    focus = (
        focus
        or next((t for t in tasks if t.status in local.ACTIVE), None)
        or next(iter(tasks), None)
    )
    for t in tasks:
        t.label = LABELS[t.status]
        t.own = t.author_id == request.user.pk
        t.percent = min(
            100,
            round(
                t.progress.get("steps", 0) * 100 / max(1, t.progress.get("total", 1))
            ),
        )
        if t.status == "done":
            t.percent = 100
    loss = accuracy = None
    if focus:
        history = focus.progress.get("history", [])
        if len(history) > 1:
            run = SimpleNamespace(
                color="#007461", last=history[-1], report=dict(history=history)
            )
            loss = chart([run])
            accuracy = chart([run], True)
    marker = local.settings.PRIVATE / "local-worker.ready"
    online = marker.exists() and time.time() - marker.stat().st_mtime < 30
    installed = list(catalog.models().values())
    for m in installed:
        m["hidden"] = m["id"] in project.model_preferences.get("hidden", [])
        m["default"] = m["id"] == project.model_preferences.get("default")
        m["lora"] = catalog.estimate(m, 2048, False)
        m["qlora"] = catalog.estimate(m, 2048, True)
    profiles = list(
        TrainingProfile.objects.filter(project=project, author=request.user).values(
            "id", "name", "config"
        )
    )
    device = local.gpu()
    if device and device["total"].isdigit() and device["used"].isdigit():
        device["free"] = int(device["total"]) - int(device["used"])
    return render(
        request,
        "local_status.html" if request.GET.get("live") else "local.html",
        dict(
            project=project,
            editor=editor,
            reviewer=reviewer,
            tasks=tasks,
            focus=focus,
            gpu=device,
            online=online,
            installed=installed,
            profiles=profiles,
            loss=loss,
            accuracy=accuracy,
            builds=project.build_set.filter(state="released").only("number"),
            ready=local.PYTHON.is_file() and bool(installed),
        ),
    )


@login_required
@never_cache
@require_http_methods(["GET"])
def gguf(request, pk):
    import hashlib

    from django.http import FileResponse, Http404, HttpResponse

    project, _ = context(request)
    services.access(project, request.user)
    task = get_object_or_404(
        LocalTask, project=project, pk=pk, status="done", config__kind="gguf"
    )
    local.authorize(task)
    path = local.directory(task) / "model.gguf"
    if not path.is_file():
        raise Http404
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != task.progress.get(
            "checksum"
        ):
            return HttpResponse("Контрольная сумма GGUF не совпадает.", status=409)
    services.event(project, request.user, "gguf_download", task)
    return FileResponse(
        path.open("rb"),
        as_attachment=True,
        filename=f"studio-{task.source_id}-{task.config.get('quant', 'f16')}.gguf",
    )


@login_required
@never_cache
@require_http_methods(["GET"])
def results(request):
    from itertools import groupby

    project, _ = context(request)
    query = LocalTask.objects.filter(project=project, status="done")
    scores = {}
    for row in (
        query.filter(source__isnull=False, progress__adapter__isnull=False)
        .order_by("pk")
        .values("progress", "source_id")
    ):
        scores[row["source_id"]] = row["progress"]
    runs = list(
        query.filter(run__isnull=False)
        .select_related("run", "build")
        .defer("build__training", "build__holdout", "build__plan", "build__manifest")
    )
    for t in runs:
        report = t.run.report
        t.model = t.config.get("model", MODEL)
        t.point = report["history"][report["best_epoch"]]
        t.score = scores.get(t.pk)
        t.key = (
            t.build_id or 0,
            t.model,
            t.config.get("revision", REVISION),
            report.get("validation", ""),
        )
    runs.sort(key=lambda t: (t.key, t.point["val_loss"], t.pk))
    groups = [list(rows) for _, rows in groupby(runs, key=lambda t: t.key)]
    return render(request, "results.html", dict(project=project, groups=groups))
