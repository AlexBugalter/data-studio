"""Hub catalog and revision-checked Dataset Viewer imports."""

import hashlib
import json
import re
import ssl
import urllib.parse
import urllib.request
from http.client import HTTPException
from urllib.error import URLError

import truststore
from django.db import transaction

from . import services
from .catalog import repository
from .checks import encode
from .formats import MAX_BYTES, Problem
from .models import HubOperation

HUB = "https://huggingface.co"
VIEWER = "https://datasets-server.huggingface.co"


def repo_id(raw):
    raw = raw.strip().rstrip("/")
    for prefix in (HUB + "/datasets/", HUB + "/"):
        if raw.startswith(prefix):
            raw = raw[len(prefix) :]
            break
    try:
        raw = repository(raw)
        if (
            len(raw) > 96
            or "--" in raw
            or any(x.endswith(("-", ".")) for x in raw.split("/"))
        ):
            raise ValueError
        return raw
    except ValueError:
        raise Problem(
            "Введите автор/название или ссылку на корень репозитория Hugging Face."
        ) from None


def fetch(endpoint, *, token="", **params):
    url = endpoint + "?" + urllib.parse.urlencode(params)
    try:
        request = urllib.request.Request(url)
        context = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        if token:
            if not endpoint.startswith(
                (HUB + "/api/datasets/", VIEWER + "/")
            ) or not re.fullmatch(r"hf_[A-Za-z0-9]{8,180}", token):
                raise Problem("Проверьте токен и адрес Hub.")
            request.add_unredirected_header("Authorization", "Bearer " + token)
        with urllib.request.urlopen(request, timeout=25, context=context) as res:
            data = res.read(12 * 1024**2 + 1)
            if len(data) > 12 * 1024**2:
                raise Problem("Ответ слишком большой. Уменьшите выборку.")
            return json.loads(data), res.headers.get("x-revision")
    except Problem:
        raise
    except (URLError, HTTPException, OSError, ValueError, RecursionError):
        raise Problem(
            "Hub недоступен или Dataset Viewer не поддерживает набор. Проверьте права токена и готовность индекса."
        ) from None


def search(term, kind):
    if not 1 <= len(term.strip()) <= 100 or kind not in ("datasets", "models"):
        raise Problem("Проверьте запрос.")
    rows, _ = fetch(
        HUB + "/api/" + kind,
        search=term.strip(),
        limit=12,
        sort="downloads",
        direction=-1,
    )
    return [
        dict(id=row["id"], downloads=row.get("downloads", 0), likes=row.get("likes", 0))
        for row in rows
    ]


def inspect_dataset(raw, token=""):
    repo = repo_id(raw)
    meta, _ = fetch(HUB + "/api/datasets/" + repo, token=token)
    data, sha = fetch(VIEWER + "/splits", token=token, dataset=repo)
    if not sha or sha != meta["sha"] or not re.fullmatch("[a-f0-9]{40}", sha):
        raise Problem("Версия Viewer отличается от Hub. Дождитесь обновления индекса.")
    license = (meta.get("cardData") or {}).get("license") or "не указана"
    splits = [
        dict(config=s["config"], split=s["split"])
        for s in data["splits"]
        if s["dataset"] == repo
    ]
    if not splits:
        raise Problem("Нет доступных разделов.")
    return dict(
        repo=repo,
        authenticated=bool(token),
        revision=sha,
        license=", ".join(license) if isinstance(license, list) else str(license),
        splits=sorted(splits, key=lambda x: x["split"] != "train"),
    )


def page(cfg, start, count, token=""):
    if cfg.get("authenticated") and not token:
        raise Problem("Введите токен чтения для этой операции.")
    data, sha = fetch(
        VIEWER + "/rows",
        token=token,
        dataset=cfg["repo"],
        config=cfg["config"],
        split=cfg["split"],
        offset=start,
        length=count,
    )
    if sha != cfg["revision"]:
        raise Problem("Версия набора изменилась. Повторите предпросмотр.")
    total = data["num_rows_total"]
    rows = data["rows"]
    if len(rows) != min(count, total - start) or not rows:
        raise Problem("Нет строк в выбранном диапазоне.")
    for i, x in enumerate(rows, start):
        if (
            x["row_idx"] != i
            or x.get("truncated_cells")
            or not isinstance(x["row"], dict)
        ):
            raise Problem(f"Строка {i} обрезана или пропущена. Импорт остановлен.")
    return total, [r["row"] for r in rows]


def mapping(row):
    for key in ["messages", "conversations"]:
        if isinstance(row.get(key), list):
            return dict(chat=key)
    for q, a in [
        ("text", "code"),
        ("instruction", "output"),
        ("question", "answer"),
        ("prompt", "completion"),
        ("prompt", "response"),
        ("input", "output"),
        ("problem", "solution"),
    ]:
        if q in row and a in row:
            return dict(
                question=q,
                answer=a,
                extra="input" if q == "instruction" and "input" in row else "",
            )
    return {}


def dialogue(row, cfg, index):
    try:
        if cfg.get("chat"):
            messages = []
            for m in row[cfg["chat"]]:
                role = m.get("role", m.get("from"))
                messages.append(
                    dict(
                        role={"human": "user", "gpt": "assistant"}.get(role, role),
                        content=m.get("content", m.get("value")),
                    )
                )
        else:
            if not cfg["question"] or cfg["question"] == cfg["answer"]:
                raise ValueError
            q = row[cfg["question"]]
            if cfg.get("extra") and row[cfg["extra"]]:
                q += "\n\n" + row[cfg["extra"]]
            messages = [
                dict(role="user", content=q),
                dict(role="assistant", content=row[cfg["answer"]]),
            ]
            if cfg.get("system") and row[cfg["system"]]:
                messages.insert(0, dict(role="system", content=row[cfg["system"]]))
        if not messages or any(
            m["role"] not in ("system", "user", "assistant")
            or not isinstance(m["content"], str)
            or not m["content"].strip()
            or len(m["content"]) > 16000
            for m in messages
        ):
            raise ValueError
        return encode(messages).encode() + b"\n"
    except (ValueError, KeyError, TypeError, AttributeError):
        raise Problem(
            f"Строка {index} не соответствует выбранным полям. Проверьте сопоставление."
        ) from None


def download(cfg, token=""):
    raw = bytearray()
    start = cfg["offset"]
    end = start + cfg["count"]
    for pos in range(start, end, 100):
        total, rows = page(cfg, pos, min(100, end - pos), token)
        if end > total:
            raise Problem("Недостаточно записей в разделе.")
        for i, row in enumerate(rows, pos):
            raw.extend(dialogue(row, cfg, i))
            if len(raw) > MAX_BYTES:
                raise Problem("Превышен лимит 64 МиБ. Уменьшите партию.")
    return bytes(raw)


def execute(job):
    cfg = job.args
    if cfg.get("authenticated"):
        raw = bytes(job.raw)
        if not raw or hashlib.sha256(raw).hexdigest() != cfg["payload_sha"]:
            raise Problem("Повреждена закрытая партия.")
    else:
        raw = download(cfg)
    with transaction.atomic():
        batch, created = services.ingest(
            job.project,
            job.author,
            cfg["name"],
            cfg["owner"],
            cfg["purpose"],
            bytes(raw),
        )
        op = HubOperation.objects.create(
            project=job.project,
            author=job.author,
            request_id="import-" + str(job.pk),
            kind="import",
            repo=cfg["repo"],
            state="done",
            revision=cfg["revision"],
            details=dict(cfg, batch=batch.pk, sha256=hashlib.sha256(raw).hexdigest()),
        )
        services.event(job.project, job.author, "hf_import", op)
    return dict(
        batch=batch.pk,
        created=created,
        rows=cfg["count"],
        summary=batch.summary.get("counts", {}),
    )
