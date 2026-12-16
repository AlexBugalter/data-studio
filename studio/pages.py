"""Render large editor queues in bounded pages, without fetching raw imports."""

from urllib.parse import urlencode

from django.core.cache import cache
from django.core.paginator import Paginator
from django.db import connection
from django.db.models import Count, F, Q

from .models import Revision
from .quality import FLAGS, examine
from .semantic import pairs
from .services import current


def page_data(project, request):
    source = request.GET.get("source", "")
    flag = request.GET.get("flag", "")
    text = request.GET.get("q", "").strip()[:128]
    qs = Revision.objects.filter(
        item__batch__source__project=project, number=F("item__version")
    )
    event = project.event_set.order_by("-pk").values_list("pk", flat=True).first()
    key = f"pilot:{connection.settings_dict['NAME']}:{project.pk}:{event}"
    counts = cache.get(key)
    if counts is None:
        counts = qs.aggregate(
            total=Count("pk"),
            pending=Count(
                "pk",
                filter=Q(decision__isnull=True, item__batch__source__revoked=False),
            ),
            ready=Count(
                "pk",
                filter=Q(
                    decision__accepted=True,
                    item__batch__source__purpose="sft",
                    item__batch__source__revoked=False,
                ),
            ),
        )
        cache.set(key, counts, 60)
    if source.isdigit():
        qs = qs.filter(item__batch__source_id=int(source))
    if text:
        qs = qs.filter(
            Q(data__icontains=text)
            | Q(tags__icontains=text)
            | Q(domain__icontains=text)
            | Q(language__icontains=text),
            item__batch__source__revoked=False,
        )
    if flag in FLAGS:
        convenient = {
            "pending": Q(decision__isnull=True),
            "accepted": Q(decision__accepted=True),
            "rejected": Q(decision__accepted=False),
            "duplicate": Q(item__issue="duplicate"),
            "order": Q(item__issue="order"),
            "similar": Q(item__issue="similar"),
            "eval": Q(item__batch__source__purpose="eval"),
            "edited": Q(number__gt=1),
            "quarantine": Q(
                item__issue__in=["json", "role", "empty", "missing", "type"]
            ),
            "notes": Q(comments__isnull=False),
        }
        qs = qs.filter(item__batch__source__revoked=False)
        if flag in convenient:
            qs = qs.filter(convenient[flag])
            if flag == "notes":
                qs = qs.distinct()
        elif flag == "semantic":
            matches = pairs(project)
            qs = qs.filter(
                Q(pk__in=matches.values("left_id"))
                | Q(pk__in=matches.values("right_id"))
            )
        else:
            ids = cache.get(key + flag)
            if ids is None:
                ids = []
                for r in current(project).iterator(chunk_size=500):
                    examine(r)
                    if flag in r.flags:
                        ids.append(r.pk)
                cache.set(key + flag, ids, 60)
            qs = qs.filter(pk__in=ids)
    page = Paginator(qs.order_by("item_id").values_list("pk", flat=True), 60).get_page(
        request.GET.get("page", 1)
    )
    page_ids = list(page.object_list)
    selected = request.GET.get("id", "")
    if selected.isdigit():
        extra = qs.filter(item_id=int(selected)).values_list("pk", flat=True).first()
        if extra and extra not in page_ids:
            page_ids.append(extra)
    elif not flag and not source and not text and "page" not in request.GET:
        first = (
            qs.filter(decision__isnull=True, item__batch__source__revoked=False)
            .order_by("item_id")
            .values_list("pk", flat=True)
            .first()
        )
        if first and first not in page_ids:
            page_ids.insert(0, first)
    rows = list(current(project).filter(pk__in=page_ids))
    links = (
        pairs(project)
        .filter(Q(left_id__in=page_ids) | Q(right_id__in=page_ids))
        .values_list("left_id", "right_id")
    )
    matched = {i for pair in links for i in pair}
    for r in rows:
        r.links = [True] if r.pk in matched else []
        examine(r)
    return rows, counts, page, urlencode(dict(q=text, flag=flag, source=source))
