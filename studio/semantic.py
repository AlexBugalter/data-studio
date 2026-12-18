"""Semantic search over masked, current user messages only."""

from functools import lru_cache

from django.db import connection, transaction
from django.db.models import F

from .checks import BLOCKED, encode, parse
from .formats import Problem
from .models import Embedding, Project, Revision, SemanticPair
from .vectors import COMMIT, encode_texts, index_for

THRESHOLD = 0.80


def active(project):
    return Revision.objects.filter(
        item__batch__source__project=project,
        item__batch__source__revoked=False,
        number=F("item__version"),
    ).exclude(item__issue__in=BLOCKED | {"order"})


def pairs(project):
    return SemanticPair.objects.filter(
        project=project,
        left__item__batch__source__revoked=False,
        right__item__batch__source__revoked=False,
        left__number=F("left__item__version"),
        right__number=F("right__item__version"),
        dismissed=False,
    )


def connect(project, rows):
    for r in rows:
        r.links = []
    # Avoid joining both revision histories before the first semantic scan.
    if (
        not rows
        or not SemanticPair.objects.filter(project=project, dismissed=False).exists()
    ):
        return
    by_pk = {r.pk: r for r in rows}
    for a, b in pairs(project).values_list("left_id", "right_id").iterator():
        if a in by_pk and b in by_pk:
            by_pk[a].links.append(by_pk[b].item_id)
            by_pk[b].links.append(by_pk[a].item_id)
    for r in rows:
        r.links.sort()


def text_of(data):
    return " ".join(m["content"].strip() for m in data if m["role"] == "user")[:4096]


def embeddings(project):
    return Embedding.objects.filter(
        revision__in=active(project).order_by().values("pk"), model=COMMIT
    )


def scan(project):
    old = set(embeddings(project).values_list("revision_id", flat=True))
    pending = []

    def flush():
        if pending:
            vectors = encode_texts([t for _, t in pending])
            Embedding.objects.bulk_create(
                [
                    Embedding(revision_id=k, model=COMMIT, vector=v.tobytes())
                    for (k, _), v in zip(pending, vectors, strict=True)
                ],
                batch_size=256,
                update_conflicts=True,
                unique_fields=["revision"],
                update_fields=["model", "vector"],
            )
            pending.clear()

    for k, data in (
        active(project)
        .order_by("pk")
        .values_list("pk", "data")
        .iterator(chunk_size=512)
    ):
        if k not in old:
            clean, issue, _ = parse(encode(data))
            if not issue and clean:
                pending.append((k, text_of(clean)))
        if len(pending) >= 480:
            flush()
    flush()
    ids, matrix = load(project)
    if not ids:
        raise Problem("Нет пригодных диалогов для индексации.")
    idx = index_for(matrix)
    scores, neighbors = idx.search(matrix, min(6, len(ids)))
    candidates = {}
    for i, row in enumerate(neighbors):
        for j, similarity in zip(row, scores[i], strict=True):
            if j < 0 or i == j or similarity < THRESHOLD:
                continue
            key = tuple(sorted((ids[i], ids[j])))
            candidates[key] = round(min(1, float(similarity)), 5)
            break
    with transaction.atomic():
        Project.objects.select_for_update().get(pk=project.pk)
        live = set(active(project).values_list("pk", flat=True))
        SemanticPair.objects.bulk_create(
            [
                SemanticPair(project=project, left_id=a, right_id=b, score=v)
                for (a, b), v in candidates.items()
                if a in live and b in live
            ],
            ignore_conflicts=True,
            batch_size=500,
        )
    return dict(
        indexed=len(set(ids) & live),
        pairs=pairs(project).count(),
        threshold=THRESHOLD,
        model=COMMIT,
    )


def load(project):
    import numpy as np

    ids, vec = [], []
    for pk, buf in (
        embeddings(project)
        .order_by("revision_id")
        .values_list("revision_id", "vector")
        .iterator()
    ):
        ids.append(pk)
        vec.append(np.frombuffer(buf, dtype="float32"))
    return ids, np.stack(vec) if ids else None


@lru_cache(maxsize=2)
def cached_matrix(database, project_id, event_id, last_vector):
    return load(project_id)


def search(project, text, limit=10):
    import numpy as np

    if not isinstance(text, str) or not text.strip() or len(text) > 4096:
        raise Problem("Введите вопрос длиной до 4096 символов.")
    event_id = project.event_set.order_by("-pk").values_list("pk", flat=True).first()
    last_vector = Embedding.objects.order_by("-pk").values_list("pk", flat=True).first()
    ids, matrix = cached_matrix(
        connection.settings_dict["NAME"], project.pk, event_id, last_vector
    )
    if not ids:
        raise Problem("Сначала запустите индексацию.")
    query, _, _ = parse(
        encode([dict(role="user", content=text), dict(role="assistant", content="ok")])
    )
    if not query:
        raise Problem("Некорректный вопрос.")
    scores = matrix @ encode_texts([text_of(query)])[0]
    ranks = {
        ids[i]: round(min(1.0, float(scores[i])), 5)
        for i in np.argsort(-scores)[:limit]
    }
    result = []
    for r in active(project).filter(pk__in=ranks):
        data, _, _ = parse(encode(r.data))
        result.append(
            dict(id=r.item_id, question=text_of(data)[:350], score=ranks[r.pk])
        )
    return sorted(result, key=lambda x: -x["score"])
