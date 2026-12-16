from collections import Counter
from difflib import SequenceMatcher
from hashlib import sha256

from django.core.exceptions import PermissionDenied
from django.db import transaction
from django.db.models import Count, F

from .checks import BLOCKED, encode, parse
from .formats import Problem, read_rows
from .lexical import Candidates
from .models import (
    Batch,
    Comment,
    Decision,
    Event,
    Item,
    Project,
    Release,
    Revision,
    Source,
)


def access(project, user, review=False):
    group = project.reviewers if review else project.editors
    if not group.filter(pk=user.pk).exists():
        raise PermissionDenied


def event(project, user, action, target):
    Event.objects.create(project=project, actor=user, action=action, target=target.pk)


def current(project):
    return (
        Revision.objects.filter(
            item__batch__source__project=project, number=F("item__version")
        )
        .annotate(note_count=Count("comments"))
        .select_related("item__batch__source", "decision", "author")
        .defer("item__batch__original", "item__batch__summary")
        .order_by("item_id")
    )


def body_hash(data):
    return sha256(encode(data).encode()).hexdigest()


def question(data):
    return " ".join(
        m["content"].casefold().strip() for m in data if m["role"] == "user"
    )[:300]


@transaction.atomic
def ingest(project, user, name, owner, purpose, raw, fmt="jsonl", mapping=None):
    project = Project.objects.select_for_update().get(pk=project.pk)
    access(project, user)
    if (
        not name.strip()
        or not owner.strip()
        or max(len(name), len(owner)) > 100
        or purpose not in ("sft", "eval")
    ):
        raise Problem("Укажите источник, владельца и цель.")
    src, _ = Source.objects.get_or_create(
        project=project,
        name=name.strip(),
        defaults=dict(owner=owner.strip(), purpose=purpose),
    )
    if src.revoked or (src.owner, src.purpose) != (owner.strip(), purpose):
        raise Problem("Источник отозван или изменены его владелец и цель.")
    batch, created = Batch.objects.get_or_create(
        source=src,
        digest=sha256(raw).hexdigest(),
        defaults=dict(author=user, original=raw),
    )
    recipe = dict(format=fmt, mapping=mapping or {})
    if not created:
        if batch.summary.get("recipe", dict(format="jsonl", mapping={})) != recipe:
            raise Problem("Этот источник уже содержит файл с другим сопоставлением.")
        return batch, False
    known = {}
    questions = Candidates()
    for pk, data in (
        current(project)
        .filter(item__batch__source__revoked=False)
        .values_list("item_id", "data")
        .iterator()
    ):
        if data:
            known.setdefault(body_hash(data), pk)
            questions.add(question(data), pk)
    counts = Counter()
    parts = Counter()
    by_format = {}
    buffer = []

    def flush():
        items = Item.objects.bulk_create([x[0] for x in buffer], batch_size=500)
        links = []
        versions = []
        for item, (_, related, data, count, key) in zip(items, buffer, strict=True):
            if related:
                item.related_id = related if isinstance(related, int) else related.pk
                links.append(item)
            versions.append(
                Revision(
                    item_id=item.pk,
                    number=1,
                    data=data,
                    author=user,
                    masked=count,
                    body_hash=key,
                )
            )
            if key and known.get(key) is item:
                known[key] = item.pk
        if links:
            Item.objects.bulk_update(links, ["related"], batch_size=500)
        Revision.objects.bulk_create(versions, batch_size=500)
        buffer.clear()

    for n, origin, (data, issue, count) in read_rows(raw, fmt, mapping):
        related = None
        key = body_hash(data) if data else ""
        if data:
            q = question(data)
            if key in known:
                issue, related = "duplicate", known[key]
            elif q and issue != "order":
                related = next(questions.matches(q), None)
                if related:
                    issue = "similar"
        item = Item(batch=batch, line=n, origin=origin, issue=issue)
        buffer.append((item, related, data, count, key))
        counts[issue or "clean"] += 1
        parts[origin["format"]] += 1
        by_format.setdefault(origin["format"], Counter())[issue or "clean"] += 1
        if data and issue != "duplicate":
            known[key] = item
            questions.add(q, item)
        if len(buffer) >= 500:
            flush()
    if buffer:
        flush()
    batch.summary = dict(
        recipe=recipe,
        counts=dict(counts),
        formats=dict(parts),
        by_format=by_format,
        rows=sum(counts.values()),
        quarantine=sum(counts[k] for k in BLOCKED if k != "duplicate"),
        duplicates=counts["duplicate"],
    )
    batch.save(update_fields=["summary"])
    event(project, user, "import", batch)
    return batch, True


@transaction.atomic
def process(project, user, item_id, number, action, data=None, meta=None):
    project = Project.objects.select_for_update().get(pk=project.pk)
    if action == "comment":
        if not project.reviewers.filter(pk=user.pk).exists():
            access(project, user)
    else:
        access(project, user, review=action in ("accept", "reject", "critical"))
    rev = current(project).filter(item_id=item_id, number=number).first()
    if not rev or rev.item.batch.source.revoked:
        raise Problem("Редакция устарела или отозвана. Обновите страницу.")
    item = rev.item
    if action == "comment":
        body = data.strip()
        check, issue, _ = parse(
            encode(
                [dict(role="user", content=body), dict(role="assistant", content="ok")]
            )
        )
        if not body or len(body) > 1000 or issue:
            raise Problem(
                "Комментарий должен быть без персональных данных, от 1 до 1000 символов."
            )
        note = Comment.objects.create(
            revision=rev, author=user, body=check[0]["content"]
        )
        event(project, user, "comment", note)
        return rev
    if action == "edit":
        if item.issue in BLOCKED:
            raise Problem("Нужна повторная загрузка.")
        clean, issue, count = parse(encode(data))
        if issue or count:
            raise Problem(
                "Проверьте роли, содержимое и персональные данные. Правки не сохранены."
            )
        previous = dict(
            domain=rev.domain, language=rev.language, tags=rev.tags, ratings=rev.ratings
        )
        if meta is None:
            meta = {**previous, "ratings": {} if clean != rev.data else rev.ratings}
        if meta["language"] not in ("", "ru", "uk", "en", "mixed", "other"):
            raise Problem("Неизвестный язык.")
        if (
            len(meta["tags"]) > 12
            or len(meta["domain"]) > 60
            or any(len(x) > 32 for x in meta["tags"])
        ):
            raise Problem("Допустимо до 12 тегов по 32 символа и домен до 60 символов.")
        for label in [meta["domain"], *meta["tags"]]:
            if (
                label
                and parse(
                    encode(
                        [
                            dict(role="user", content=label),
                            dict(role="assistant", content="ok"),
                        ]
                    )
                )[1]
            ):
                raise Problem("Проверьте домен и теги на личные данные.")
        allowed = {str(i) for i, m in enumerate(clean) if m["role"] == "assistant"}
        if any(
            k not in allowed or not 1 <= score <= 5
            for k, score in meta["ratings"].items()
        ):
            raise Problem("Оценка 1–5 допустима только для ответов.")
        if clean == rev.data and previous == meta:
            raise Problem("Нет изменений.")
        related = None
        q = question(clean)
        peers = Revision.objects.filter(
            item__batch__source__project=project,
            item__batch__source__revoked=False,
            number=F("item__version"),
        ).exclude(item=item)
        if clean != rev.data and peers.filter(body_hash=body_hash(clean)).exists():
            raise Problem("Уже есть такой диалог.")
        if peers.count() <= 500:
            for other in peers.select_related("item"):
                if other.data == clean and clean != rev.data:
                    raise Problem("Уже есть такой диалог.")
                if (
                    other.item.issue != "duplicate"
                    and q
                    and SequenceMatcher(None, q, question(other.data)).ratio() >= 0.78
                ):
                    related = related or other.item
        else:
            if clean != rev.data and peers.filter(body_hash="", data=clean).exists():
                raise Problem("Уже есть такой диалог.")
            if q == question(rev.data):
                related = item.related
            elif q:
                for other in peers.filter(data__icontains=q[:12]).select_related(
                    "item"
                )[:100]:
                    if question(other.data) == q:
                        related = other.item
                        break
        item.version += 1
        item.issue = "similar" if related else ""
        item.related = related
        item.save()
        rev = Revision.objects.create(
            item=item,
            number=item.version,
            author=user,
            data=clean,
            body_hash=body_hash(clean),
            **meta,
        )
    elif action in ("accept", "reject", "critical"):
        if user in (rev.author, item.batch.author) or hasattr(rev, "decision"):
            raise Problem("Нужно независимое ревью ещё не проверенной редакции.")
        if action == "accept" and (
            item.issue in BLOCKED
            or item.issue == "order"
            or parse(encode(rev.data))[:2] != (rev.data, "")
        ):
            raise Problem("Диалог заблокирован.")
        Decision.objects.create(
            revision=rev,
            reviewer=user,
            accepted=action == "accept",
            critical=action == "critical",
        )
        if action != "accept":
            from .builds import invalidate

            invalidate(project, user, revision=rev)
    else:
        raise Problem("Неизвестное действие.")
    event(project, user, action, rev)
    return rev


@transaction.atomic
def publish(project, user):
    project = Project.objects.select_for_update().get(pk=project.pk)
    access(project, user)
    if project.build_set.exists():
        raise Problem(
            "После фиксации первой версии доступен только контролируемый выпуск."
        )
    rows, manifest, sources = [], [], set()
    for rev in current(project):
        src = rev.item.batch.source
        if src.revoked:
            continue
        if not hasattr(rev, "decision"):
            raise Problem(
                "Сначала завершите ревью всех активных строк, включая исключения."
            )
        if src.purpose != "sft" or not rev.decision.accepted:
            continue
        row = encode(rev.data)
        clean, issue, count = parse(row)
        if (
            issue
            or count
            or clean != rev.data
            or row in rows
            or rev.item.issue in BLOCKED
        ):
            raise Problem("Не пройдена контрольная проверка.")
        rows.append(row)
        sources.add(src.pk)
        manifest.append(
            dict(
                line=len(rows),
                source=src.pk,
                batch=rev.item.batch_id,
                input_sha256=rev.item.batch.digest,
                input_line=rev.item.line,
                revision=rev.pk,
                version=rev.number,
                decision=rev.decision.pk,
            )
        )
    if not rows:
        raise Problem("Нет разрешённых примеров для обучения.")
    payload = ("\n".join(rows) + "\n").encode()
    release = Release.objects.create(
        project=project,
        author=user,
        payload=payload,
        digest=sha256(payload).hexdigest(),
        manifest=manifest,
    )
    release.sources.set(sources)
    event(project, user, "release", release)
    return release


@transaction.atomic
def revoke(project, user, source_id):
    project = Project.objects.select_for_update().get(pk=project.pk)
    access(project, user)
    source = project.source_set.get(pk=source_id)
    source.revoked = True
    source.save()
    from .builds import invalidate

    invalidate(project, user, source=source)
    event(project, user, "revoke", source)


@transaction.atomic
def download(project, user, pk):
    project = Project.objects.select_for_update().get(pk=project.pk)
    access(project, user)
    release = project.release_set.get(pk=pk)
    if release.sources.filter(revoked=True).exists():
        raise PermissionDenied
    payload = bytes(release.payload)
    if sha256(payload).hexdigest() != release.digest:
        raise Problem("Хеш сборки не совпадает.")
    event(project, user, "download", release)
    for line in payload.decode().splitlines():
        data, issue, _ = parse(line)
        if issue or encode(data) != line:
            raise Problem(
                "Старая сборка не прошла текущие правила очистки. Пересоберите её."
            )
    return payload
