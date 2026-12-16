"""Deterministic project-local split planning and review selection."""

import json
import math
import re
from collections import Counter, defaultdict
from hashlib import sha256

from .checks import encode
from .lexical import Candidates
from .models import Assignment, Release, Revision
from .quality import examine
from .semantic import connect
from .services import Problem, current, question

SPLITS = ("train", "validation", "test")
POLICY = "chat-sft/3.1"
SEED = 1729
RISKS = {
    "risk",
    "masked",
    "similar",
    "repeat",
    "low",
    "short",
    "long",
    "edited",
    "notes",
    "semantic",
}


def digest(value):
    if not isinstance(value, bytes):
        value = json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode()
    return sha256(value).hexdigest()


def prompt(data):
    return re.sub(r"[^\w]+", " ", question(data)).strip()


def identifiers(row):
    return [
        digest(["item", row.item_id]),
        digest(["prompt", prompt(row.data)]),
        digest(["body", encode(row.data)]),
    ]


def live(project):
    rows = list(current(project).filter(item__batch__source__revoked=False))
    connect(project, rows)
    for r in rows:
        examine(r)
    return rows


def signature(rows):
    return digest(
        [
            POLICY,
            [
                (
                    r.pk,
                    r.item.version,
                    r.item.issue,
                    r.item.related_id,
                    r.item.batch.source.purpose,
                    r.item.batch.source_id,
                    r.data,
                    r.language,
                    r.domain,
                    r.tags,
                    r.ratings,
                    r.note_count,
                    getattr(r, "links", []),
                )
                for r in rows
            ],
        ]
    )


def prior_splits(project):
    pins = dict(Assignment.objects.filter(project=project).values_list("key", "split"))
    # A pre-versioning SFT download has already exposed every included row to training.
    legacy = {
        entry["revision"]
        for manifest in Release.objects.filter(project=project).values_list(
            "manifest", flat=True
        )
        for entry in manifest
    }
    for row in Revision.objects.filter(
        pk__in=legacy, item__batch__source__project=project
    ):
        for key in identifiers(row):
            pins[key] = "train"
    return pins


def cluster(rows):
    parent = {r.item_id: r.item_id for r in rows}

    def root(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def join(i, j):
        a, b = root(i), root(j)
        parent[max(a, b)] = min(a, b)

    prompts = Candidates()
    owners = {}
    for r in rows:
        i = r.item_id
        for linked in getattr(r, "links", []):
            if linked in parent:
                join(i, linked)
        if r.item.related_id in parent:
            join(i, r.item.related_id)
        if not r.data:
            continue
        for key in identifiers(r):
            join(i, owners.setdefault(key, i))
        q = prompt(r.data)
        for prev in prompts.matches(q):
            join(i, prev)
        prompts.add(q, i)
    groups = defaultdict(list)
    for r in rows:
        groups[root(r.item_id)].append(r)
    return groups


def allocate(groups, pins):
    forced = {}
    for group, members in groups.items():
        used = {pins[k] for r in members if r.data for k in identifiers(r) if k in pins}
        if any(r.item.batch.source.purpose == "eval" for r in members):
            used.add("test")
        if len(used) > 1:
            raise Problem(
                f"Группа #{group} связывает разные выборки. Устраните пересечение до выпуска."
            )
        if used:
            forced[group] = used.pop()
    size = len(groups)
    held = max(1, round(size / 10)) if size >= 3 else 0
    target = dict(train=size - 2 * held, validation=held, test=held)
    counts = Counter(forced.values())

    def rank(group):
        return digest(
            [SEED, sorted((r.item.batch.digest, r.item.line) for r in groups[group])]
        )

    free = sorted(set(groups) - forced.keys(), key=rank)
    # Reserve holdouts first. Existing group assignments always win.
    for split in ("test", "validation", "train"):
        take = (
            len(free)
            if split == "train"
            else max(
                0,
                min(
                    target[split] - counts[split], len(free) - int(not counts["train"])
                ),
            )
        )
        for g in free[:take]:
            forced[g] = split
        free = free[take:]
    return forced


def plan(project, rows, rate):
    if not rows:
        raise Problem("Нет активных строк.")
    if not 10 <= rate <= 20:
        raise Problem("Укажите долю ревью от 10 до 20%.")
    groups = cluster(rows)
    usable = {
        g: members
        for g, members in groups.items()
        if any(not r.blocked for r in members)
    }
    assignments = allocate(usable, prior_splits(project))
    entries = []
    strata = defaultdict(list)
    for g, members in groups.items():
        for r in members:
            src = r.item.batch.source
            risks = sorted(RISKS.intersection(r.flags))
            if len(members) > 1:
                risks.append("group")
            if r.blocked:
                risks.append("blocked")
            entry = dict(
                item=r.item_id,
                revision=r.pk,
                version=r.number,
                source=src.pk,
                batch=r.item.batch_id,
                input_line=r.item.line,
                origin=r.item.origin,
                input_sha256=r.item.batch.digest,
                group=g,
                split=None if r.blocked else assignments[g],
                risks=risks,
                sample=False,
            )
            entries.append(entry)
            if not r.blocked:
                strata[(src.name, r.language, r.domain)].append(entry)
    # A proportional quota with at least one per stratum, then largest deficits.
    total = sum(map(len, strata.values()))
    quota = {k: 1 for k in strata}
    for _ in range(math.ceil(total * rate / 100) - len(quota)):
        k = max(
            (k for k in strata if quota[k] < len(strata[k])),
            key=lambda k: (len(strata[k]) * rate / 100 - quota[k], digest(k)),
        )
        quota[k] += 1
    for key, pool in strata.items():
        for entry in sorted(
            pool, key=lambda e: digest([SEED, e["input_sha256"], e["input_line"]])
        )[: quota[key]]:
            entry["sample"] = True
    return dict(
        policy=POLICY,
        seed=SEED,
        rate=rate,
        signature=signature(rows),
        rows=sorted(entries, key=lambda e: e["item"]),
    )
