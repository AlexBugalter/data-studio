"""Read-only comparisons against original imports, and Jobs estimates."""

import hashlib
import json
import re
from collections import Counter
from decimal import ROUND_HALF_UP, Decimal

from django.shortcuts import get_object_or_404

from . import hf_data
from .checks import Chat
from .formats import Problem
from .models import Batch
from .preparation import integer

# HF Jobs catalog, 2026-12-17, hourly equivalents rounded to cents.
RATES = {"t4-small": "0.40", "l4x1": "0.80", "a10g-small": "1.00"}


def estimate(form):
    flavor = form.get("flavor")
    minutes = integer(form.get("minutes"), 10, 360)
    if flavor not in RATES:
        raise Problem("Выберите GPU.")
    rate = form.get("rate", "").strip() or RATES[flavor]
    if not re.fullmatch(r"[0-9]{1,4}([.,][0-9]{1,6})?", rate):
        raise Problem("Проверьте ставку в USD за час.")
    rate = Decimal(rate.replace(",", "."))
    if rate <= 0:
        raise Problem("Ставка должна быть больше нуля.")
    cost = (rate * minutes / 60).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    return dict(
        flavor=flavor,
        minutes=minutes,
        rate=str(rate),
        cost=str(cost),
        custom=bool(form.get("rate", "").strip()),
    )


def compare(op, token):
    if op.kind != "import":
        raise Problem("Выберите импорт датасета.")
    cfg = op.details.copy()
    batch = get_object_or_404(
        Batch, pk=cfg["batch"], source__project=op.project, source__revoked=False
    )
    if hashlib.sha256(batch.original).hexdigest() != cfg["sha256"]:
        raise Problem("Не совпадает хеш исходной партии.")
    meta = hf_data.inspect_dataset(op.repo, token)
    if dict(config=cfg["config"], split=cfg["split"]) not in meta["splits"]:
        raise Problem("Раздел отсутствует в новой версии.")
    cfg.update(revision=meta["revision"])
    total, _ = hf_data.page(cfg, 0, 1, token)
    cfg["count"] = min(cfg["count"], max(0, total - cfg["offset"]))
    new = hf_data.download(cfg, token)

    return compare_rows(batch, new, cfg, op.revision, meta, total, cfg["offset"])


def compare_local(project, pk, cfg, token):
    batch = get_object_or_404(
        Batch, pk=pk, source__project=project, source__revoked=False
    )
    if hashlib.sha256(batch.original).hexdigest() != batch.digest:
        raise Problem("Нарушена целостность партии.")
    new = hf_data.download(cfg, token)
    return compare_rows(batch, new, cfg, f"Партия #{pk}", cfg, cfg["total"], 0)


def compare_rows(batch, new, cfg, old, meta, total, old_offset):
    def hashes(raw):
        try:
            result = []
            for line in bytes(raw).splitlines():
                if not line.strip():
                    continue
                chat = Chat(messages=json.loads(line)["messages"])
                result.append(hashlib.sha256(chat.model_dump_json().encode()).digest())
            return result
        except (ValueError, KeyError, TypeError, RecursionError):
            raise Problem("Выберите партию JSONL с полем messages.") from None

    left, right = hashes(batch.original), hashes(new)

    def changes(rows, other, start):
        remaining = Counter(other)
        indices = []
        for i, h in enumerate(rows, start):
            if remaining[h]:
                remaining[h] -= 1
            else:
                indices.append(i)
        return indices

    removed = changes(left, right, old_offset)
    added = changes(right, left, cfg["offset"])
    return dict(
        repo=cfg["repo"],
        old=old,
        new=meta["revision"],
        same=len(left) - len(removed),
        removed=len(removed),
        added=len(added),
        old_indices=removed[:30],
        new_indices=added[:30],
        offset=cfg["offset"],
        count=len(left),
        total=total,
        license=meta["license"],
        old_license=cfg["license"] if "batch" in cfg else "локальная партия",
    )
