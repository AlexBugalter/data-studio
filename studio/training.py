"""Project-scoped training metrics. Never extract adapter files."""

import hashlib
import json
import math
import re
import zipfile
import zlib

from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.db import transaction
from django.shortcuts import redirect, render
from django.views.decorators.http import require_http_methods

from . import services
from .colab import selection, warning
from .models import Adapter, TrainingRun
from .registry import bundle
from .views import context

LIMIT = 512 * 1024


def metric(value, maximum=1e6):
    if type(value) not in (float, int) or not 0 <= value <= maximum:
        raise ValueError
    return float(value)


def normalize(raw):
    cfg = raw["config"]
    model, epochs = cfg["model"], cfg["epochs"]
    if (
        not isinstance(model, str)
        or not model.strip()
        or len(model) > 150
        or "\x00" in model
    ):
        raise ValueError
    if type(epochs) is not int or not 1 <= epochs <= 1000:
        raise ValueError
    model.encode("utf-8")
    planned = epochs
    epochs = raw.get("completed_epochs", planned)
    if type(epochs) is not int or not 1 <= epochs <= planned:
        raise ValueError
    validation = cfg.get("sha256", {}).get("validation", "")
    if not isinstance(validation, str) or (
        validation and not re.fullmatch("[0-9a-f]{64}", validation)
    ):
        raise ValueError
    before, after = metric(raw["before"]), metric(raw["after"])
    history = [{"epoch": 0, "val_loss": before}, {"epoch": epochs, "val_loss": after}]
    if "history" in raw:
        rows = raw["history"]
        if not isinstance(rows, list) or len(rows) != epochs + 1:
            raise ValueError
        history = []
        for i, row in enumerate(rows):
            if type(row["epoch"]) is not int or row["epoch"] != i:
                raise ValueError
            point = dict(
                epoch=i,
                val_loss=metric(row["val_loss"]),
                accuracy=metric(row["accuracy"], 1),
            )
            if i:
                point["train_loss"] = metric(row["train_loss"])
            history.append(point)
        if history[0]["val_loss"] != before or history[-1]["val_loss"] != after:
            raise ValueError
    counts = {}
    if "counts" in raw:
        for split in ("train", "validation"):
            size = raw["counts"][split]
            if type(size) is not int or not 1 <= size <= 10**9:
                raise ValueError
            counts[split] = size
    report = dict(model=model, validation=validation, history=history, counts=counts)
    if "completed_epochs" in raw:
        patience = cfg.get("patience", 3)
        delta = metric(cfg.get("min_delta", 0.001), 10)
        if (
            type(patience) is not int
            or not 0 <= patience <= 1000
            or "history" not in raw
        ):
            raise ValueError
        best, stop = selection(history, patience, delta)
        if (
            raw["best_epoch"] != best
            or raw["stopped_early"] is not (epochs < planned)
            or (epochs < planned and not stop)
            or not re.fullmatch("[a-f0-9]{64}", raw["adapter_sha256"])
        ):
            raise ValueError
        report.update(
            planned=planned,
            best_epoch=best,
            stopped_early=epochs < planned,
            patience=patience,
            min_delta=delta,
            adapter_sha256=raw["adapter_sha256"],
        )
    elif epochs != planned:
        raise ValueError
    return report


def read_report(file):
    if file.size > 64 * 1024 * 1024:
        raise ValueError
    if zipfile.is_zipfile(file):
        with zipfile.ZipFile(file) as archive:
            (entry,) = [e for e in archive.infolist() if e.filename == "report.json"]
            if entry.file_size > LIMIT or entry.compress_type not in (0, 8):
                raise ValueError
            data = archive.read(entry)
    else:
        file.seek(0)
        data = file.read(LIMIT + 1)
    if len(data) > LIMIT:
        raise ValueError
    return normalize(json.loads(data.decode("utf-8-sig")))


@transaction.atomic
def record(project, user, name, report, weights=None):
    services.access(project, user)
    digest = hashlib.sha256(json.dumps(report, sort_keys=True).encode()).hexdigest()
    run, created = TrainingRun.objects.get_or_create(
        project=project,
        digest=digest,
        defaults=dict(author=user, name=name or report["model"][:100], report=report),
    )
    if created:
        services.event(project, user, "training_import", run)
    if weights:
        data, checksum = weights
        adapter, added = Adapter.objects.get_or_create(
            run=run, defaults=dict(archive=data, checksum=checksum)
        )
        if added:
            services.event(project, user, "register_adapter", adapter)
            created = True
    return run, created


def chart(runs, accuracy=False):
    keys = ["accuracy"] if accuracy else ["val_loss", "train_loss"]
    end = max(r.last["epoch"] for r in runs)
    series = []
    for run in runs:
        for key in keys:
            points = [(p["epoch"], p[key]) for p in run.report["history"] if key in p]
            if points:
                series.append(
                    dict(color=run.color, dashed=key == "train_loss", points=points)
                )
    if not series:
        return None
    high = (
        1
        if accuracy
        else max(
            0.01, math.ceil(max(y for s in series for x, y in s["points"]) * 100) / 100
        )
    )
    for s in series:
        s["dots"] = [
            dict(
                x=round(58 + 416 * x / end, 2),
                y=round(204 - 180 * y / high, 2),
                epoch=x,
                value=round(y * (100 if accuracy else 1), 4),
            )
            for x, y in s["points"]
        ]
    return dict(
        series=series,
        ticks=[
            (24 + i * 45, round(high * (4 - i) / 4 * (100 if accuracy else 1), 3))
            for i in range(5)
        ],
        end=end,
        epochs=[
            (round(58 + 416 * i / end, 2), i)
            for i in range(1, end)
            if i % max(1, math.ceil(end / 6)) == 0 and i < end * 0.94
        ],
    )


@login_required
@require_http_methods(["GET", "POST"])
def laboratory(request):
    project, editor = context(request)
    if request.method == "POST":
        services.access(project, request.user)
        try:
            name = request.POST.get("name", "").strip()
            if (
                request.POST.get("project") != str(project.pk)
                or len(name) > 100
                or "\x00" in name
            ):
                raise ValueError
            file = request.FILES["report"]
            report = read_report(file)
            weights = bundle(file, report) if request.POST.get("register") else None
        except (
            ValueError,
            TypeError,
            KeyError,
            AttributeError,
            RuntimeError,
            zipfile.BadZipFile,
            zlib.error,
            EOFError,
        ):
            messages.error(
                request,
                "Проверьте проект и формат report.json. Для регистрации весов нужен ZIP нового ноутбука с верным SHA-256. Допустим отчёт до 512 КБ или ZIP до 64 МБ.",
            )
            return redirect("/training-lab/")
        run, new = record(project, request.user, name, report, weights)
        messages.success(request, "Отчёт добавлен" if new else "Такой отчёт уже есть")
        return redirect(f"/training-lab/?a={run.pk}")
    query = TrainingRun.objects.filter(project=project).order_by("-pk")
    options = list(query.values("pk", "name"))
    ids = [str(row["pk"]) for row in options]
    selected = []
    for key in ("a", "b"):
        value = request.GET.get(key, ids[0] if ids and key == "a" else "")
        if value in ids and value not in selected:
            selected.append(value)
    runs = []
    for pk, color in zip(selected, ["#007461", "#7950b8"], strict=False):
        run = query.get(pk=pk)
        history = run.report["history"]
        run.color = color
        run.last = history[-1]
        run.best = min(history, key=lambda p: p["val_loss"])
        run.selected = (
            history[run.report["best_epoch"]] if "best_epoch" in run.report else None
        )
        run.registered = (
            Adapter.objects.defer("archive").filter(run=run).first() if editor else None
        )
        run.alert = warning(history)
        run.enough = len(history) >= 4
        runs.append(run)
    mismatch = len(runs) == 2 and (
        not runs[0].report["validation"]
        or runs[0].report["validation"] != runs[1].report["validation"]
    )
    return render(
        request,
        "training.html",
        dict(
            project=project,
            editor=editor,
            options=options,
            releases=project.build_set.filter(state="released")
            .only("pk", "number")
            .order_by("-number")
            if editor
            else [],
            runs=runs,
            mismatch=mismatch,
            loss=chart(runs) if runs else None,
            accuracy=chart(runs, True) if runs else None,
        ),
    )
