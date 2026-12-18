"""Project controls for local inference servers and public Hub search."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
from threading import Lock
from urllib.parse import urlencode

from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.shortcuts import redirect, render
from django.views.decorators.cache import never_cache
from django.views.decorators.http import require_http_methods

from . import catalog, experiments, local, services
from .models import HostedModel, LocalTask
from .views import context

Problem = services.Problem
_management_lock = Lock()


def request_api(server, path, payload=None, timeout=4):
    port = experiments.SERVERS[server][1]
    conn = HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request(
            "GET" if payload is None else "POST",
            path,
            None if payload is None else json.dumps(payload).encode(),
            {"Content-Type": "application/json", **experiments.headers(server)},
        )
        response = conn.getresponse()
        if response.status not in (200, 201, 204):
            raise Problem(
                f"{experiments.SERVERS[server][0]} · HTTP {response.status}. Проверьте доступ и состояние модели."
            )
        return json.loads(response.read() or b"{}")
    finally:
        conn.close()


def inventory(server):
    label, port, path = experiments.SERVERS[server]
    result = dict(
        label=label,
        server=server,
        port=port,
        loaded=[],
        available=[],
        blocked=[],
        titles={},
    )
    try:
        data = request_api(server, path)
        if server == "lmstudio":
            for item in data["models"]:
                if item["type"] != "llm":
                    continue
                ids = [i["id"] for i in item["loaded_instances"]]
                if len(ids) > 1:
                    result["blocked"].extend(ids)
                if (
                    not ids
                    and item.get("architecture", True)
                    and item.get("architecture")
                    not in (
                        "wan",
                        "ltxv",
                    )
                ):
                    result["available"].append(item["key"])
                    result["titles"][item["key"]] = (
                        item.get("display_name") or item["key"]
                    )
                result["loaded"].extend(ids)
        else:
            result["loaded"] = [i["id"] for i in data["data"]]
    except (*experiments.ERRORS, Problem):
        result["error"] = "Нет подключения. Проверьте сервер и ключ API."
    return result


def allowed_task(project, pk):
    return (
        LocalTask.objects.filter(
            project=project,
            pk=pk,
            status="done",
            config__kind="gguf",
            source__run__adapter__archived=False,
        )
        .exclude(build__state__in=["withdrawn", "invalid"])
        .first()
    )


def servers(project):
    with ThreadPoolExecutor(max_workers=2) as pool:
        rows = list(pool.map(inventory, experiments.SERVERS))
    bindings = {(h.server, h.instance): h.task_id for h in HostedModel.objects.all()}
    for row in rows:
        row["choices"] = [dict(key=k, title=row["titles"][k]) for k in row["available"]]
        row["instances"] = []
        row["inactive"] = []
        for name in row["loaded"]:
            task_id = bindings.get((row["server"], name))
            label = name
            if task_id:
                task = allowed_task(project, task_id)
                if not task or (task.build_id and task.build.state != "released"):
                    if LocalTask.objects.filter(pk=task_id, project=project).exists():
                        row["inactive"].append(name)
                    continue
                label = f"{task.config['model']} · {task.config.get('quant', 'F16')} · №{task_id}"
            row["instances"].append(
                dict(
                    id=name,
                    label=label,
                    value=f"{row['server']}:{name}"
                    + (f"@{task_id}" if task_id else ""),
                    server=row["server"],
                    provider=row["label"],
                )
            )
    return rows


def search(query):
    params = urlencode(
        dict(
            search=query,
            filter="text-generation",
            sort="downloads",
            direction=-1,
            limit=25,
            full="true",
        )
    )
    with catalog.open_url("https://huggingface.co/api/models?" + params) as response:
        rows = json.loads(response.read(5 * 1024**2))
    results = []
    for item in rows:
        if item.get("private") or item.get("gated"):
            continue
        try:
            repo = catalog.repository(item["id"])
        except ValueError:
            continue
        files = {f["rfilename"] for f in item.get("siblings", [])}
        supported = {
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
        } <= files and any(catalog.WEIGHT.fullmatch(f) for f in files)
        results.append(
            dict(repo=repo, downloads=item.get("downloads", 0), supported=supported)
        )
    return results


def manage(project, user, form):
    with _management_lock:
        return _manage(project, user, form)


def _manage(project, user, form):
    services.access(project, user)
    if form.get("project") != str(project.pk):
        raise Problem("Проект изменился. Перезагрузите страницу.")
    action = form.get("action")
    server = form.get("server")
    if server not in experiments.SERVERS:
        raise Problem("Недопустимый сервер.")
    status = next(s for s in servers(project) if s["server"] == server)
    if status.get("error"):
        raise Problem(status["error"])
    value = form.get("model", "")
    if action == "unload":
        if value in status["blocked"]:
            raise Problem(
                "У модели несколько экземпляров. Выберите экземпляр в LM Studio."
            )
        if value not in [i["id"] for i in status["instances"]] + status["inactive"]:
            raise Problem("Модель недоступна.")
        if server == "lmstudio":
            request_api(server, "/api/v1/models/unload", {"instance_id": value}, 60)
        else:
            request_api(server, "/api/inference/unload", {"model_path": value}, 60)
        after = inventory(server)
        if after.get("error") or set(after["loaded"]) != set(status["loaded"]) - {
            value
        }:
            raise Problem("Модель ещё загружена. Проверьте сервер.")
        HostedModel.objects.filter(server=server, instance=value).delete()
    elif action == "load" and server == "lmstudio" and value in status["available"]:
        result = request_api(
            server, "/api/v1/models/load", {"model": value, "context_length": 2048}, 180
        )
        if result.get("instance_id", value) not in inventory(server)["loaded"]:
            raise Problem("LM Studio не подтвердила загрузку.")
    elif action == "load" and server == "unsloth":
        if status["loaded"]:
            raise Problem("Сначала выгрузите текущую модель Unsloth.")
        task = None
        if value.startswith("gguf-"):
            task = allowed_task(project, int(value[5:]))
            if not task:
                raise Problem("Архив недоступен.")
            local.authorize(task)
            path = local.directory(task) / "model.gguf"
            with path.open("rb") as stream:
                if (
                    hashlib.file_digest(stream, "sha256").hexdigest()
                    != task.progress["checksum"]
                ):
                    raise Problem("Нарушена целостность GGUF.")
        else:
            info = catalog.models().get(value)
            if not info or value in project.model_preferences.get("hidden", []):
                raise Problem("Модель недоступна.")
            path = catalog.folder(info["repo"], info["revision"])
        request_api(
            server,
            "/api/inference/load",
            dict(
                model_path=str(path.resolve()),
                max_seq_length=2048,
                trust_remote_code=False,
            ),
            180,
        )
        current = inventory(server)
        if not current["loaded"]:
            raise Problem("Сервер не подтвердил загрузку.")
        for name in current["loaded"]:
            if task:
                HostedModel.objects.update_or_create(
                    server=server, instance=name, defaults=dict(task=task)
                )
            else:
                HostedModel.objects.filter(server=server, instance=name).delete()
    else:
        raise Problem("Проверьте выбранную модель.")
    services.event(project, user, "hub_" + action, project)


@login_required
@never_cache
@require_http_methods(["GET", "POST"])
def hub(request):
    project, editor = context(request)
    services.access(project, request.user)
    if request.method == "POST":
        try:
            manage(project, request.user, request.POST)
            messages.success(request, "Состояние моделей обновлено.")
        except Problem as exc:
            messages.error(request, str(exc))
        except experiments.ERRORS:
            messages.error(
                request,
                "Ошибка локального API. Проверьте сервер, память GPU и формат модели.",
            )
        return redirect("/models/")
    query = request.GET.get("q", "").strip()[:100]
    found = []
    if query:
        try:
            found = search(query)
        except experiments.ERRORS:
            messages.error(request, "Не удалось выполнить поиск на Hugging Face.")
    files = (
        LocalTask.objects.filter(
            project=project,
            status="done",
            config__kind="gguf",
            source__run__adapter__archived=False,
        )
        .select_related("build")
        .defer("build__training", "build__holdout")
        .order_by("-pk")
    )
    gpu = local.gpu()
    free = (
        int(gpu["total"]) - int(gpu["used"])
        if gpu and gpu["total"].isdigit() and gpu["used"].isdigit()
        else None
    )
    entries = []
    for task in files:
        if task.build_id and task.build.state != "released":
            continue
        task.estimate = task.progress.get("mib", 0) + 768
        task.fits = free is not None and task.estimate <= free
        entries.append(task)
    installed = []
    for item in catalog.models().values():
        if item["id"] not in project.model_preferences.get("hidden", []):
            item["estimate"] = catalog.estimate(item, 2048, True)
            item["fits"] = free is not None and item["estimate"] <= free
            installed.append(item)
    return render(
        request,
        "hub.html",
        dict(
            project=project,
            servers=servers(project),
            files=entries,
            installed=installed,
            free=free,
            query=query,
            found=found,
            gpu=gpu,
        ),
    )
