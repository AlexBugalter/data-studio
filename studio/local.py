"""Local trainer queue and GPU telemetry."""

import hashlib
import io
import json
import os
import subprocess
import time
import zipfile
from pathlib import Path

from django.conf import settings
from django.core.exceptions import PermissionDenied
from django.core.files import File
from django.db import transaction

from . import builds, services
from .colab import MODEL, REVISION
from .models import LocalTask
from .registry import bundle
from .training import read_report, record

ACTIVE = ("running", "paused", "stopping", "pausing")
PYTHON = Path(
    os.getenv(
        "DS_TRAIN_PYTHON",
        Path.home() / ".unsloth/studio/unsloth_studio/Scripts/python.exe",
    )
)


def gpu():
    try:
        line = subprocess.check_output(
            [
                "nvidia-smi",
                "--id=0",
                "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            timeout=4,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        name, used, total, util, temp = line.split(", ")
        return dict(name=name, used=used, total=total, util=util, temp=temp)
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def directory(task):
    return settings.PRIVATE / "local-training" / str(task.pk)


def demo(name):
    start, n = {"train": (1, 12), "validation": (13, 4), "test": (17, 4)}[name]
    return b"".join(
        json.dumps(
            dict(
                messages=[
                    dict(
                        role="user", content=f"Answer only with a number. {i} + 3 = ?"
                    ),
                    dict(role="assistant", content=str(i + 3)),
                ]
            )
        ).encode()
        + b"\n"
        for i in range(start, start + n)
    )


def authorize(task):
    services.access(
        task.project,
        task.author,
        review=bool(task.source_id) and task.config.get("kind") != "gguf",
    )
    if (
        task.build_id
        and not task.project.build_set.filter(
            pk=task.build_id, state="released"
        ).exists()
    ):
        raise PermissionDenied
    if (
        task.source_id
        and not LocalTask.objects.filter(
            pk=task.source_id,
            project=task.project,
            build_id=task.build_id,
            status="done",
            run__adapter__archived=False,
        ).exists()
    ):
        raise PermissionDenied


def prepare(task, root):
    authorize(task)
    if task.config.get("kind") in ("download", "gguf"):
        cfg = task.config.copy()
        if task.source_id:
            cfg.update(
                source=task.source_id,
                adapter_sha256=task.source.run.report["adapter_sha256"],
            )
        (root / "config.json").write_text(json.dumps(cfg), encoding="utf8")
        return 1
    names = ("test",) if task.source_id else ("train", "validation")
    if task.build_id:
        blob = builds.fetch(
            task.project,
            task.author,
            task.build_id,
            "holdout" if task.source_id else "training",
        )
        with zipfile.ZipFile(io.BytesIO(blob)) as archive:
            parts = {name: archive.read(name + ".jsonl") for name in names}
    else:
        parts = {name: demo(name) for name in names}
    cfg = dict(
        task.config,
        model=task.config.get("model", MODEL),
        revision=task.config.get("revision", REVISION),
        seed=1729,
        sha256={k: hashlib.sha256(v).hexdigest() for k, v in parts.items()},
    )
    if task.source_id:
        cfg.update(
            source=task.source_id,
            adapter_sha256=task.source.run.report["adapter_sha256"],
        )
    for name, raw in parts.items():
        (root / (name + ".jsonl")).write_bytes(raw)
    (root / "config.json").write_text(json.dumps(cfg), encoding="utf8")
    return (
        2 * len(parts["test"].splitlines())
        if task.source_id
        else (
            (len(parts["train"].splitlines()) + cfg["accumulation"] - 1)
            // cfg["accumulation"]
        )
        * cfg["epochs"]
    )


@transaction.atomic
def control(project, user, pk, action):
    task = LocalTask.objects.select_for_update().get(project=project, pk=pk)
    services.access(
        project, user, review=bool(task.source_id) and task.config.get("kind") != "gguf"
    )
    if user.pk != task.author_id:
        raise PermissionDenied
    target = {
        "pause": {"running": "pausing"},
        "resume": {"paused": "running", "pausing": "running"},
        "stop": {
            "queued": "cancelled",
            "running": "stopping",
            "paused": "stopping",
            "pausing": "stopping",
        },
        "retry": {"failed": "queued"},
    }.get(action, {}).get(task.status)
    if not target:
        raise services.Problem("Действие недоступно. Обновите состояние очереди.")
    task.status = target
    task.error = ""
    task.save()
    services.event(project, user, "local_" + action, task)


def heartbeat():
    (settings.PRIVATE / "local-worker.ready").touch()


def cleanup(task):
    for name in ("train", "validation", "test"):
        (directory(task) / (name + ".jsonl")).unlink(missing_ok=True)


def monitor(task, proc, root, total, lease):
    query = LocalTask.objects.filter(pk=task.pk)
    previous = None
    while True:
        heartbeat()
        lease.touch()
        task.refresh_from_db(fields=["status"])
        authorize(task)
        if task.status == "stopping":
            (root / "cancel").touch()
            (root / "pause").unlink(missing_ok=True)
        elif task.status in ("pausing", "paused"):
            (root / "pause").touch()
            if (root / "paused").exists():
                query.filter(status="pausing").update(status="paused")
        else:
            (root / "pause").unlink(missing_ok=True)
        code = proc.poll()
        path = root / "progress.json"
        state = json.loads(path.read_text()) if path.exists() else {}
        if state != previous:
            query.update(progress=dict({"total": total}, **state))
            previous = state
        if code is not None:
            if task.status == "stopping":
                return False
            if code:
                raise RuntimeError("GPU process failed")
            return True
        time.sleep(0.6)


@transaction.atomic
def complete(task, root, success):
    task = LocalTask.objects.select_for_update().get(pk=task.pk)
    authorize(task)
    if not success or task.status == "stopping":
        task.status = "cancelled"
    else:
        if not task.source_id and task.config.get("kind") != "download":
            with (root / "best.zip").open("rb") as f:
                file = File(f)
                report = read_report(file)
                label = (
                    f"{task.config['engine']} · "
                    + (f"v{task.build.number}" if task.build_id else "синтетика")
                    + f" · #{task.pk}"
                )
                task.run, _ = record(
                    task.project, task.author, label, report, bundle(file, report)
                )
        task.status = "done"
    task.save()
    services.event(task.project, task.author, "local_" + task.status, task)


def execute(task):
    root = directory(task)
    root.mkdir(parents=True, exist_ok=True)
    proc = None
    import uuid

    lease = root / ("lease-" + uuid.uuid4().hex)
    try:
        for name in ("cancel", "paused", "pause", "progress.json"):
            (root / name).unlink(missing_ok=True)
        total = prepare(task, root)
        cache = settings.BASE_DIR / ".cache/hf-local"
        lease.touch()
        env = dict(
            os.environ,
            DS_TRAIN_LEASE=str(lease),
            HF_HOME=str(cache),
            HF_HUB_CACHE=str(cache / "hub"),
            HF_HUB_OFFLINE="0" if task.config.get("kind") == "download" else "1",
            UNSLOTH_DISABLE_STATISTICS="1",
            UNSLOTH_COMPILE_DISABLE="1",
            UNSLOTH_RETURN_LOGITS="1",
            PYTHONUTF8="1",
        )
        with (root / "worker.log").open("wb") as log:
            proc = subprocess.Popen(
                [str(PYTHON), "-u", "-m", "studio.local_runner", str(root)],
                cwd=settings.BASE_DIR,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            success = monitor(task, proc, root, total, lease)
        complete(task, root, success)
    except Exception as exc:
        import traceback

        traceback.print_exc()
        msg = (
            "Доступ отозван"
            if isinstance(exc, PermissionDenied)
            else f"{type(exc).__name__} · private/local-training/{task.pk}/worker.log"
        )
        LocalTask.objects.filter(pk=task.pk).update(status="failed", error=msg)
    finally:
        if proc and proc.poll() is None:
            (root / "cancel").touch()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        lease.unlink(missing_ok=True)
        cleanup(task)


@transaction.atomic
def claim():
    task = (
        LocalTask.objects.select_for_update()
        .filter(status="queued")
        .order_by("pk")
        .first()
    )
    if task:
        task.status = "running"
        task.save()
    return task
