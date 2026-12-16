from collections import Counter
from hashlib import sha256

from .checks import BLOCKED, MARKER, REASONS, encode, parse

FLAGS = {
    "risk": "Нужна очистка",
    "quarantine": "Карантин",
    "order": "Порядок ролей",
    "duplicate": "Точные копии",
    "similar": "Похожие вопросы",
    "masked": "Есть маски",
    "short": "Короткий ответ",
    "long": "Длинное сообщение",
    "repeat": "Повтор ответа",
    "low": "Оценка 1–2",
    "semantic": "Похожий смысл",
    "pending": "На проверке",
    "accepted": "Принято",
    "rejected": "Исключено",
    "ready": "Для обучения",
    "eval": "Только оценка",
    "edited": "Есть правки",
    "notes": "С комментариями",
}


def examine(row):
    item = row.item
    source = item.batch.source
    row.reason = REASONS[item.issue]
    row.locked = item.issue in BLOCKED
    row.blocked = row.locked or item.issue == "order"
    row.flags = []
    row.mask_types = []
    if source.revoked:
        row.state = "Отозвано"
        row.data = []
        row.title = "Источник отозван"
        row.reason = ""
        return
    if getattr(row, "links", []):
        row.flags.append("semantic")
    if row.data:
        clean, issue, count = parse(encode(row.data))
        if count or clean != row.data or issue not in ("", "order"):
            row.flags.append("risk")
            row.blocked = True
            row.data = clean
            row.reason = FLAGS["risk"]
    row.title = next(
        (m["content"] for m in row.data if m["role"] == "user"), row.reason
    )
    if item.issue in ("order", "duplicate", "similar"):
        row.flags.append(item.issue)
    elif row.locked:
        row.flags.append("quarantine")
    row.mask_types = sorted(
        {label for msg in row.data for label, _ in MARKER.findall(msg["content"])}
    )
    if row.mask_types or row.masked:
        row.flags.append("masked")
    answers = [m["content"].strip() for m in row.data if m["role"] == "assistant"]
    if any(len(x) < 6 for x in answers):
        row.flags.append("short")
    if any(len(m["content"]) > 4000 for m in row.data):
        row.flags.append("long")
    if len(set(answers)) != len(answers):
        row.flags.append("repeat")
    if any(n <= 2 for n in row.ratings.values()):
        row.flags.append("low")
    if row.number > 1:
        row.flags.append("edited")
    if getattr(row, "note_count", 0):
        row.flags.append("notes")
    if source.purpose == "eval":
        row.flags.append("eval")
    if not hasattr(row, "decision"):
        state = "pending"
    elif row.decision.accepted:
        state = "accepted"
        if source.purpose == "sft" and not row.blocked:
            row.flags.append("ready")
    else:
        state = "rejected"
    row.flags.append(state)
    row.state = FLAGS[state]
    row.warnings = [
        FLAGS[f] for f in row.flags if f in ("short", "long", "low", "repeat")
    ]


def report(rows):
    live = [r for r in rows if r.item.batch.source.revoked is False]
    flags = Counter(k for r in live for k in r.flags)
    roles = Counter(m["role"] for r in live for m in r.data)
    scores = [s for r in live for s in r.ratings.values()]
    sources = Counter(r.item.batch.source.name for r in live)
    domains = Counter(r.domain or "Без домена" for r in live)
    languages = Counter(r.language or "—" for r in live)
    tags = Counter(tag for r in live for tag in r.tags)
    masks = Counter(k for r in live for k in r.mask_types)
    reviewed = len(live) - flags["pending"]
    return dict(
        total=len(live),
        revoked=len(rows) - len(live),
        reviewed=reviewed,
        percent=round(100 * reviewed / len(live), 1) if live else 0,
        flags={key: flags[key] for key in FLAGS},
        roles=dict(roles),
        sources=dict(sources),
        domains=dict(domains),
        languages=dict(languages),
        masks=dict(masks),
        tags=dict(tags),
        rated=len(scores),
        answers=roles["assistant"],
        good=sum(n >= 4 for n in scores),
        outstanding=sum(r.blocked and "rejected" not in r.flags for r in live),
        fingerprint=sha256(
            str([(r.pk, r.state, r.flags) for r in live]).encode()
        ).hexdigest(),
        findings=[
            dict(
                item=r.item_id,
                revision=r.number,
                source=r.item.batch.source_id,
                batch=r.item.batch_id,
                line=r.item.line,
                mask_types=r.mask_types,
                flags=r.flags,
                blocked=r.blocked,
                reason=r.reason,
            )
            for r in live
        ],
    )
