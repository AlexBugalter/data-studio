"""UTF-8 import adapters. Never extract ZIP members onto the filesystem."""

import csv
import io
import json
import stat
import time
import zipfile
import zlib
from pathlib import PurePosixPath

import ijson

from .checks import REASONS, encode, parse

MAX_BYTES = 64 * 1024 * 1024
MAX_ROWS = 50000
MAX_EXPANDED = 128 * 1024 * 1024
MAX_MEMBERS = 100
FORMATS = {"jsonl", "json", "csv", "zip"}


class Problem(ValueError):
    pass


def detect(name):
    ext = name.lower().rsplit(".", 1)[-1]
    if ext in ("txt", "ndjson"):
        return "jsonl"
    if ext not in FORMATS:
        raise Problem("Поддерживаются JSONL, JSON, CSV и ZIP.")
    return ext


def normalize(obj):
    if (
        isinstance(obj, dict)
        and set(obj) == {"conversations"}
        and isinstance(obj["conversations"], list)
    ):
        turns = []
        for m in obj["conversations"]:
            if (
                not isinstance(m, dict)
                or set(m) != {"from", "value"}
                or not isinstance(m["from"], str)
            ):
                return "{}"
            turns.append(
                dict(
                    role={"human": "user", "gpt": "assistant"}.get(
                        m["from"], m["from"]
                    ),
                    content=m["value"],
                )
            )
        return encode(turns)
    return json.dumps(obj, ensure_ascii=False)


def csv_rows(stream, mapping):
    sample = stream.read(16384)
    stream.seek(0)
    line = sample.splitlines()[0] if sample else ""
    sep = max([",", ";", "\t"], key=line.count)
    reader = csv.DictReader(stream, delimiter=sep, strict=True)
    fields = reader.fieldnames or []
    if len(fields) != len(set(fields)) or any(not col.strip() for col in fields):
        raise Problem("В CSV нужны непустые уникальные заголовки.")
    lookup = {k.strip().lower(): k for k in fields}

    def col(key, *aliases):
        if mapping.get(key):
            if mapping[key] not in fields:
                raise Problem("Указанный столбец отсутствует в CSV.")
            return mapping[key]
        return next((lookup[n] for n in (key, *aliases) if n in lookup), None)

    explicit = bool(mapping.get("user") or mapping.get("assistant"))
    packed = None if explicit else col("messages")
    user = col("user", "prompt", "question", "instruction", "вопрос")
    answer = col("assistant", "answer", "response", "output", "ответ")
    system = col("system")
    grouped = (
        {"session_id", "role", "content"}.issubset(lookup)
        and not explicit
        and not packed
    )
    if not (grouped or packed or (user and answer and user != answer)):
        raise Problem(
            "Нужны messages, столбцы user/assistant либо session_id,role,content."
        )
    groups = {}
    for row in reader:
        n = reader.line_num
        if None in row or None in row.values():
            if grouped:
                raise Problem("Неполная строка CSV с репликами.")
            yield n, "{}"
        elif grouped:
            sid = row[lookup["session_id"]].strip()
            if not sid or n > 250001:
                raise Problem("Проверьте session_id и лимит 250 000 реплик.")
            groups.setdefault(sid, (n, []))[1].append(
                dict(role=row[lookup["role"]], content=row[lookup["content"]])
            )
        elif packed:
            yield n, '{"messages":' + row[packed] + "}"
        else:
            messages = (
                [dict(role="system", content=row[system])]
                if system and row[system].strip()
                else []
            )
            messages.extend(
                [
                    dict(role="user", content=row[user]),
                    dict(role="assistant", content=row[answer]),
                ]
            )
            yield n, encode(messages)
    yield from ((n, encode(turns)) for n, turns in groups.values())


def records(raw, fmt, mapping):
    stream = io.BytesIO(raw)
    if fmt == "json":
        if raw.startswith(b"\xef\xbb\xbf"):
            stream.seek(3)
        offset = stream.tell()
        if raw[offset:].lstrip().startswith(b"["):
            for n, obj in enumerate(ijson.items(stream, "item", use_float=True), 1):
                yield n, normalize(obj)
        else:
            obj = json.loads(raw.decode("utf-8-sig"))
            if (
                isinstance(obj, dict)
                and set(obj) == {"data"}
                and isinstance(obj["data"], list)
            ):
                for n, entry in enumerate(obj["data"], 1):
                    yield n, normalize(entry)
            else:
                yield 1, normalize(obj)
    elif fmt in ("jsonl", "csv"):
        text = io.TextIOWrapper(stream, encoding="utf-8-sig", newline="")
        if fmt == "csv":
            yield from csv_rows(text, mapping)
        else:
            for n, line in enumerate(text, 1):
                if line.strip():
                    yield n, line
    else:
        raise Problem("Неизвестный формат.")


def members(raw, fmt):
    if fmt != "zip":
        yield "", fmt, raw
        return
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        files = z.infolist()
        if len(files) > MAX_MEMBERS or sum(f.file_size for f in files) > MAX_EXPANDED:
            raise Problem(
                "ZIP превышает лимит 100 элементов или 128 МиБ после распаковки."
            )
        names = set()
        for f in files:
            path = PurePosixPath(f.filename)
            if (
                f.flag_bits & 1
                or stat.S_ISLNK(f.external_attr >> 16)
                or path.is_absolute()
                or ".." in path.parts
                or "\\" in f.filename
                or ":" in f.filename
                or len(f.filename) > 300
                or str(path).casefold() in names
                or f.file_size > MAX_BYTES
                or f.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
            ):
                raise Problem("Недопустимый путь, тип, размер или повтор элемента ZIP.")
            names.add(str(path).casefold())
            if not f.is_dir() and detect(f.filename) == "zip":
                raise Problem("Вложенные ZIP запрещены.")
        for f in files:
            if not f.is_dir():
                with z.open(f) as file:
                    data = file.read(MAX_BYTES + 1)
                if len(data) != f.file_size or data.startswith(b"PK\x03\x04"):
                    raise Problem("Некорректный размер или вложенный ZIP.")
                yield f.filename, detect(f.filename), data


def read_rows(raw, fmt="jsonl", mapping=None):
    if not raw or len(raw) > MAX_BYTES:
        raise Problem("Нужен непустой файл до 64 МиБ.")
    start = time.monotonic()
    total = 0
    try:
        for member, kind, data in members(raw, fmt):
            before = total
            for n, line in records(data, kind, mapping or {}):
                total += 1
                if total > MAX_ROWS:
                    raise Problem("Лимит 50 000 диалогов на импорт.")
                if fmt == "zip" and time.monotonic() - start > 300:
                    raise Problem("Превышено время обработки ZIP.")
                yield (
                    (total if fmt == "zip" else n),
                    dict(file=member, format=kind, row=n),
                    parse(line),
                )
            if before == total:
                raise Problem("Обнаружен пустой файл.")
    except Problem:
        raise
    except (
        UnicodeError,
        ValueError,
        OverflowError,
        RecursionError,
        csv.Error,
        ijson.JSONError,
        zipfile.BadZipFile,
        EOFError,
        zlib.error,
        NotImplementedError,
    ) as err:
        raise Problem(
            "Файл повреждён или не соответствует формату. Проверьте структуру и UTF-8."
        ) from err
    if not total:
        raise Problem("Нет записей.")


def preview(raw, fmt, mapping):
    from itertools import islice

    return [
        dict(
            row=n,
            format=origin["format"],
            reason=REASONS[issue],
            masked=count,
            messages=[
                dict(role=m["role"], content=m["content"][:240]) for m in data[:4]
            ],
        )
        for n, origin, (data, issue, count) in islice(read_rows(raw, fmt, mapping), 5)
    ]
