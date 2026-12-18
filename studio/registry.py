import hashlib
import json
import zipfile
from concurrent.futures import ThreadPoolExecutor

from django.contrib.auth.decorators import login_required
from django.http import HttpResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.views.decorators.cache import never_cache
from django.views.decorators.http import require_POST

from . import experiments, services
from .colab import pack
from .models import Adapter
from .views import context


def bundle(file, report):
    with zipfile.ZipFile(file) as z:
        parts = {}
        for name, limit in (
            ("adapter_config.json", 65536),
            ("adapter_model.safetensors", 64 * 1024**2),
            ("report.json", 512 * 1024),
        ):
            (entry,) = [e for e in z.infolist() if e.filename == name]
            if entry.file_size > limit or entry.compress_type not in (0, 8):
                raise ValueError
            parts[name] = z.read(entry)
    cfg = json.loads(parts["adapter_config.json"])
    weights = parts["adapter_model.safetensors"]
    length = int.from_bytes(weights[:8], "little")
    if not 1 <= length <= min(len(weights) - 9, 1024 * 1024):
        raise ValueError
    header = json.loads(weights[8 : 8 + length])
    if (
        not isinstance(header, dict)
        or not any("lora_" in key for key in header)
        or cfg["peft_type"] != "LORA"
    ):
        raise ValueError
    digest = hashlib.sha256(weights).hexdigest()
    if digest != report["adapter_sha256"]:
        raise ValueError
    cfg["base_model_name_or_path"] = report["model"]
    parts["adapter_config.json"] = json.dumps(cfg, ensure_ascii=False).encode()
    return pack(parts), digest


@login_required
@never_cache
def artifact(request, pk):
    project, _ = context(request)
    services.access(project, request.user)
    adapter = get_object_or_404(Adapter, run__project=project, run_id=pk)
    if request.method == "POST":
        adapter.archived = request.POST["state"] == "archive"
        adapter.save(update_fields=["archived"])
        services.event(
            project,
            request.user,
            "archive_adapter" if adapter.archived else "restore_adapter",
            adapter,
        )
        return redirect(f"/training-lab/?a={pk}")
    if adapter.archived:
        return HttpResponse(status=409)
    services.event(project, request.user, "export_adapter", adapter)
    return HttpResponse(
        bytes(adapter.archive),
        content_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="lora-{pk}.zip"'},
    )


def reply(server, model, prompt):
    try:
        if server not in experiments.SERVERS or model not in experiments.models(server):
            return dict(error="Модель не загружена на выбранном сервере.")
        result = experiments.experiment.ask(
            [dict(role="user", content=prompt)],
            model,
            port=experiments.SERVERS[server][1],
            headers=experiments.headers(server),
            max_tokens=512,
        )
        return result
    except (*experiments.ERRORS, RuntimeError, services.Problem):
        return dict(error="Проверьте локальный сервер и доступ к модели.")


@login_required
@require_POST
@never_cache
def compare(request):
    project, _ = context(request)
    services.access(project, request.user)
    prompt = request.POST.get("prompt", "").strip()
    if not 0 < len(prompt) <= 4000 or request.POST.get("project") != str(project.pk):
        return HttpResponse(status=400)
    choices = [
        (request.POST.get("server" + i, ""), request.POST.get("model" + i, "").strip())
        for i in ("1", "2")
    ]
    with ThreadPoolExecutor(max_workers=2) as pool:
        answers = list(pool.map(lambda pair: reply(*pair, prompt), choices))
    return render(
        request,
        "compare.html",
        dict(prompt=prompt, results=zip(choices, answers, strict=True)),
    )
