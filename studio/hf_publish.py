"""Explicit, project-scoped Hub writes. Credentials only live for one HTTP request."""

import hashlib
import io
import json
import re
import zipfile
from pathlib import Path

from django.db import IntegrityError, transaction
from django.shortcuts import get_object_or_404
from huggingface_hub import CommitOperationAdd, HfApi

from . import builds, colab, hf_cloud, local, registry, services, training
from .formats import Problem
from .hf_data import HUB, fetch, repo_id
from .models import Adapter, HubOperation, LocalTask


def client(token):
    if not re.fullmatch(r"hf_[A-Za-z0-9]{8,180}", token):
        raise Problem("Введите токен Hugging Face для этой операции.")
    return HfApi(endpoint=HUB, token=token)


def owner(api, repo):
    name = api.whoami()["name"]
    if name != repo.split("/")[0]:
        raise Problem("Получатель должен совпадать с владельцем токена.")
    return name


def dataset(p, u, pk):
    b = get_object_or_404(p.build_set, pk=pk, state="released")
    blob = builds.fetch(p, u, pk, "training")
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        files = {k + ".jsonl": z.read(k + ".jsonl") for k in ("train", "validation")}
    for k in ("train", "validation"):
        if hashlib.sha256(files[k + ".jsonl"]).hexdigest() != b.manifest["hashes"][k]:
            raise Problem("Нарушена целостность сборки.")
    return b, files


def card(kind, number, base=None, counts=None, license_id=None):
    if kind == "dataset":
        header = "configs:\n- config_name: default\n  data_files:\n  - split: train\n    path: train.jsonl\n  - split: validation\n    path: validation.jsonl"
        text = f"# Data Studio · Dataset v{number}\n\nChat messages in UTF-8 JSONL. Train: {counts['train']}. Validation: {counts['validation']}. Test is excluded."
    else:
        header = (
            "base_model: "
            + repo_id(base)
            + "\n"
            + ("library_name: peft" if kind == "adapter" else "tags: [gguf]")
        )
        text = f"# Data Studio · {('LoRA' if kind == 'adapter' else 'GGUF')}\n\nBase model: {base}. Source release: {number}. Check the base model license and evaluate before deployment."
    if license_id:
        header += "\nlicense: " + license_id
    return "---\n" + header + "\n---\n\n" + text + "\n"


def artifacts(p, u, kind, pk, license_id=""):
    services.access(p, u)
    if license_id and not re.fullmatch("[a-z0-9][a-z0-9.-]{0,50}", license_id):
        raise Problem("Неверное обозначение лицензии.")
    if kind == "dataset":
        b, files = dataset(p, u, pk)
        info = card(
            kind,
            b.number,
            counts={
                k: len(files[k + ".jsonl"].splitlines())
                for k in ("train", "validation")
            },
            license_id=license_id,
        )
    elif kind == "adapter":
        a = get_object_or_404(Adapter, run__project=p, run_id=pk, archived=False)
        report = a.run.report
        b = next(
            (
                v
                for v in p.build_set.filter(state="released").only("number", "manifest")
                if v.manifest["hashes"]["validation"] == report.get("validation")
            ),
            None,
        )
        if not b:
            raise Problem(
                "Адаптер не связан с выпущенной сборкой по SHA-256 Validation."
            )
        dataset(p, u, b.pk)
        data, sha = registry.bundle(io.BytesIO(bytes(a.archive)), report)
        if sha != a.checksum:
            raise Problem("Хеш адаптера не совпадает.")
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            files = {
                k: z.read(k)
                for k in ("adapter_model.safetensors", "adapter_config.json")
            }
        info = card(kind, b.number, report["model"], license_id=license_id)
    elif kind == "gguf":
        task = get_object_or_404(
            LocalTask, pk=pk, project=p, status="done", config__kind="gguf"
        )
        local.authorize(task)
        if not task.build_id:
            raise Problem("GGUF без выпущенной сборки недоступен.")
        b, _ = dataset(p, u, task.build_id)
        path = local.directory(task) / "model.gguf"
        if path.is_symlink() or not path.is_file():
            raise Problem("Файл GGUF недоступен.")
        with path.open("rb") as f:
            if (
                hashlib.file_digest(f, "sha256").hexdigest()
                != task.progress["checksum"]
            ):
                raise Problem("Нарушена целостность GGUF.")
        files = {"model.gguf": path}
        info = card(kind, b.number, task.config["model"], license_id=license_id)
    else:
        raise Problem("Выберите тип артефакта.")
    files["README.md"] = info.encode()
    return b, files


def fingerprint(files):
    return {
        k: hashlib.sha256(v).hexdigest() if isinstance(v, bytes) else file_hash(v)
        for k, v in files.items()
    }


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def typ(kind):
    return "dataset" if kind == "dataset" else "model"


def latest(p, kind, repo):
    return (
        HubOperation.objects.filter(project=p, kind=kind, repo=repo, state="published")
        .order_by("-pk")
        .first()
    )


def plan(p, u, kind, pk, repo, private, license_id):
    repo = repo_id(repo)
    b, files = artifacts(p, u, kind, pk, license_id)
    old = latest(p, kind, repo)
    if old and old.details["private"] != private:
        raise Problem(
            "Видимость привязанного репозитория нельзя менять при синхронизации."
        )
    return dict(
        repo=repo,
        kind=kind,
        pk=pk,
        build=b.pk,
        private=private,
        license=license_id,
        hashes=fingerprint(files),
        parent=old.revision if old else "",
    ), files


def start(p, u, cfg, nonce):
    services.access(p, u)
    try:
        with transaction.atomic():
            op = HubOperation.objects.create(
                project=p,
                author=u,
                kind=cfg["kind"],
                repo=cfg["repo"],
                request_id=nonce,
                details=cfg,
            )
            services.event(p, u, "hf_start", op)
            return op
    except IntegrityError:
        raise Problem("Эта заявка уже отправлена. Проверьте журнал.") from None


def finish(op, state):
    op.state = state
    op.save()
    services.event(op.project, op.author, "hf_" + state.lower()[:25], op)
    return op


def sync_check(op, api=None, token=""):
    if op.kind == "import":
        meta, _ = fetch(HUB + "/api/datasets/" + op.repo, token=token)
        sha = meta["sha"]
    else:
        info = api.repo_info(op.repo, repo_type=typ(op.kind))
        if info.private != op.details["private"]:
            raise Problem("Видимость на Hub изменилась.")
        sha = info.sha
    if not re.fullmatch("[a-f0-9]{40}", sha):
        raise Problem("Нет версии Hub.")
    op.details = {**op.details, "checked": sha}
    op.save(update_fields=["details", "updated"])
    return sha == op.revision


def publish(p, u, cfg, nonce, api):
    cur, files = plan(
        p, u, cfg["kind"], cfg["pk"], cfg["repo"], cfg["private"], cfg["license"]
    )
    if cur != cfg:
        raise Problem("Состав или версия изменились. Обновите предпросмотр.")
    repo = cfg["repo"]
    owner(api, repo)
    kind = typ(cfg["kind"])
    old = latest(p, cfg["kind"], repo)
    if old:
        if not sync_check(old, api):
            raise Problem("На Hub есть новые изменения. Перезапись заблокирована.")
        if old.details["hashes"] == cfg["hashes"]:
            return old
    op = start(p, u, cfg, nonce)
    try:
        if not old:
            api.create_repo(
                repo, repo_type=kind, private=cfg["private"], exist_ok=False
            )
        ops = [
            CommitOperationAdd(path_in_repo=k, path_or_fileobj=v)
            for k, v in files.items()
        ]
        commit = api.create_commit(
            repo,
            repo_type=kind,
            operations=ops,
            parent_commit=cfg["parent"] or None,
            commit_message="Data Studio · " + cfg["kind"] + " #" + str(cfg["pk"]),
        )
        op.revision = commit.oid
        return finish(op, "published")
    except Exception:
        finish(op, "check_remote")
        raise


def launch(
    p, u, source, output, epochs, flavor, minutes, nonce, api, token, quote=None
):
    services.access(p, u)
    if (
        source.project_id != p.pk
        or source.kind != "dataset"
        or source.state != "published"
        or not source.revision
    ):
        raise Problem("Выберите опубликованную версию.")
    output = repo_id(output)
    if not (
        1 <= epochs <= 100
        and 10 <= minutes <= 360
        and flavor in ("t4-small", "l4x1", "a10g-small")
    ):
        raise Problem("Проверьте параметры Jobs.")
    owner(api, output)
    owner(api, source.repo)
    b, files = dataset(p, u, source.details["build"])
    if any(
        hashlib.sha256(data).hexdigest() != source.details["hashes"][key]
        for key, data in files.items()
    ):
        raise Problem("Версия данных не совпадает.")
    if not all(files.values()):
        raise Problem("Нужны непустые Train и Validation.")
    cfg = dict(
        kind="cloud",
        quote=quote,
        repo=output,
        namespace=output.split("/")[0],
        private=True,
        build=b.pk,
        source=source.pk,
        epochs=epochs,
        minutes=minutes,
        flavor=flavor,
    )
    params = dict(
        version=b.number,
        model=colab.MODEL,
        revision=colab.REVISION,
        sha256={k: b.manifest["hashes"][k] for k in ("train", "validation")},
        lr=0.0002,
        epochs=epochs,
        accumulation=4,
        max_length=1024,
        seed=1729,
        patience=3,
        min_delta=0.001,
        checkpoint_every=1,
    )
    args = dict(
        training=params,
        repo=source.repo,
        commit=source.revision,
        output=output,
        card=card("adapter", b.number, colab.MODEL),
    )
    op = start(p, u, cfg, nonce)
    try:
        api.create_repo(output, repo_type="model", private=True, exist_ok=False)
        result = api.run_job(
            image="pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime",
            command=["python", "-c", hf_cloud.script()],
            env={"STUDIO_CONFIG": json.dumps(args)},
            secrets={"HF_TOKEN": token},
            flavor=flavor,
            timeout=minutes * 60,
            attempts=1,
            name="studio-" + nonce[:12],
        )
        op.remote = result.id
        return finish(op, "SCHEDULING")
    except Exception:
        finish(op, "check_remote")
        raise


def manage_cloud(op, api, action):
    if not op.remote or op.kind != "cloud":
        raise Problem("Нет ID задания.")
    name = owner(api, op.repo)
    if action == "cancel":
        api.cancel_job(job_id=op.remote, namespace=name)
        return finish(op, "stopping")
    job = api.inspect_job(job_id=op.remote, namespace=name)
    stage = job.status.stage
    state = getattr(stage, "value", stage)
    if state == "COMPLETED":
        info = api.model_info(op.repo)
        if not info.private:
            raise Problem("Проверьте видимость результата.")
        if op.revision and op.revision != info.sha:
            raise Problem("Удалённый результат изменился.")
        op.revision = info.sha
    return finish(op, state)


def retrieve(op, u, api):
    if op.kind != "cloud" or op.state != "COMPLETED" or not op.revision:
        raise Problem("Обучение ещё не завершено.")
    owner(api, op.repo)
    b, _ = dataset(op.project, u, op.details["build"])
    info = api.model_info(op.repo, revision=op.revision, files_metadata=True)
    if not info.private or info.sha != op.revision:
        raise Problem("Изменились доступ или версия результата.")
    files = {}
    for name, limit in [
        ("adapter_model.safetensors", 64 * 1024**2),
        ("adapter_config.json", 65536),
        ("report.json", training.LIMIT),
    ]:
        entry = next((f for f in info.siblings if f.rfilename == name), None)
        if not entry or not 0 < entry.size <= limit:
            raise Problem("Проверьте размер и состав результата.")
        path = api.hf_hub_download(repo_id=op.repo, filename=name, revision=op.revision)
        files[name] = Path(path).read_bytes()
        if len(files[name]) != entry.size:
            raise Problem("Размер изменился.")
    raw = json.loads(files["report.json"])
    report = training.normalize(raw)
    if (
        raw["config"].get("sha256")
        != {k: b.manifest["hashes"][k] for k in ("train", "validation")}
        or raw["config"].get("revision") != colab.REVISION
        or report.get("planned") != op.details["epochs"]
        or report["model"] != colab.MODEL
    ):
        raise Problem("Результат не соответствует запуску.")
    weights = registry.bundle(io.BytesIO(colab.pack(files)), report)
    run, _ = training.record(op.project, u, "HF Jobs " + str(op.pk), report, weights)
    op.details = {**op.details, "run": run.pk}
    op.save()
    return run
