"""Version lifecycle. All state changes serialize on the project row."""

import io
import json
import zipfile
from collections import Counter

from django.core.exceptions import PermissionDenied
from django.db import transaction
from django.utils import timezone

from .checks import encode, parse
from .models import Assignment, Decision, Project
from .planning import POLICY, SPLITS, digest, identifiers, live, plan, signature
from .services import Problem, access, event


def lock(project, user, review=False):
    project = Project.objects.select_for_update().get(pk=project.pk)
    access(project, user, review)
    return project


@transaction.atomic
def create(project, user, rate, description):
    project = lock(project, user)
    description = description.strip()
    if (
        not description
        or len(description) > 500
        or parse(
            encode(
                [
                    {"role": "user", "content": description},
                    {"role": "assistant", "content": "ok"},
                ]
            )
        )[1]
    ):
        raise Problem("Нужно описание изменений до 500 символов без личных данных.")
    rows = live(project)
    blueprint = plan(project, rows, rate)
    versions = project.build_set
    parent = versions.filter(released__isnull=False).order_by("-number").first()
    last = versions.order_by("-number").first()
    if last and last.state == "draft":
        last.state = "superseded"
        last.save(update_fields=["state"])
        event(project, user, "supersede", last)
    candidate = versions.create(
        author=user,
        parent=parent,
        number=1 + last.number if last else 1,
        plan=blueprint,
        changelog=description,
    )
    event(project, user, "freeze", candidate)
    return candidate


def assess(build, rows):
    if build.plan["signature"] != signature(rows):
        return dict(stale=True, ready=False)
    by_id = {r.pk: r for r in rows}
    critical = set(
        Decision.objects.filter(
            critical=True,
            revision__item__batch__source__project_id=build.project_id,
            revision__item__batch__source__revoked=False,
        ).values_list("revision__item__batch_id", flat=True)
    )
    queue = []
    output = []
    excluded = []
    manual = 0
    required = 0
    sampled = 0
    errors = []
    for entry in build.plan["rows"]:
        r = by_id[entry["revision"]]
        decision = getattr(r, "decision", None)
        mandatory = (
            entry["sample"] or bool(entry["risks"]) or entry["batch"] in critical
        )
        sampled += int(entry["sample"])
        required += int(mandatory)
        if decision:
            if decision.reviewer_id in (r.author_id, r.item.batch.author_id):
                errors.append(f"Самопроверка #{r.item_id}")
            manual += 1
            if not decision.accepted:
                excluded.append(dict(**entry, decision=decision.pk))
                continue
            if r.blocked:
                errors.append(
                    f"После проверки обнаружена блокировка #{r.item_id}. Исправьте редакцию."
                )
        elif mandatory:
            queue.append(
                dict(**entry, reason=r.reason, critical=entry["batch"] in critical)
            )
        if r.blocked or not entry["split"]:
            continue
        output.append(dict(**entry, decision=decision.pk if decision else None))
    counts = Counter(e["split"] for e in output)
    if not counts["train"]:
        errors.append("Нет обучающих записей.")
    for split in ("validation", "test"):
        if not counts[split]:
            errors.append(f"Пустая выборка {split}. Добавьте независимые группы.")
    return dict(
        stale=False,
        ready=not (queue or errors),
        queue=queue,
        output=output,
        required=required,
        sampled=sampled,
        manual=manual,
        excluded=excluded,
        errors=errors,
        counts={k: counts[k] for k in SPLITS},
        critical=len(critical),
    )


def json_bytes(obj):
    return (
        json.dumps(obj, sort_keys=True, ensure_ascii=False, indent=2) + "\n"
    ).encode()


def package(files):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        for name, content in sorted(files.items()):
            z.writestr(zipfile.ZipInfo(name), content)
    return buffer.getvalue()


@transaction.atomic
def release(project, user, pk):
    project = lock(project, user)
    b = project.build_set.get(pk=pk)
    if b.state != "draft":
        raise Problem("Этот кандидат уже закрыт.")
    rows = live(project)
    status = assess(b, rows)
    if not status["ready"]:
        raise Problem("Кандидат изменился, не прошёл проверки или ожидает ревью.")
    if plan(project, rows, b.plan["rate"]) != b.plan:
        raise Problem("План выборок изменился. Подготовьте новую версию.")
    data = {s: [] for s in SPLITS}
    pins = {}
    seen = set()
    by_id = {r.pk: r for r in rows}
    status["output"].sort(key=lambda e: (e["input_sha256"], e["input_line"]))
    for e in status["output"]:
        r = by_id[e["revision"]]
        split = e["split"]
        line = encode(r.data)
        if line in seen or parse(line) != (r.data, "", 0):
            raise Problem("Контроль структуры, дубликатов или маскирования не пройден.")
        if r.item.batch.source.purpose == "eval" and split != "test":
            raise Problem("Нарушены права источника.")
        seen.add(line)
        for key in identifiers(r):
            if pins.setdefault(key, split) != split:
                raise Problem("Пересечение групп.")
        data[split].append(line)
        e["line"] = len(data[split])
    Assignment.objects.bulk_create(
        [Assignment(project=project, key=k, split=s) for k, s in pins.items()],
        ignore_conflicts=True,
    )
    if Assignment.objects.filter(project=project, key__in=pins).count() != len(
        pins
    ) or any(
        pins[k] != s
        for k, s in Assignment.objects.filter(
            project=project, key__in=pins
        ).values_list("key", "split")
    ):
        raise Problem("Конфликт с историей назначений.")
    files = {
        s: ("".join(line + "\n" for line in lines)).encode()
        for s, lines in data.items()
    }
    hashes = {s: digest(v) for s, v in files.items()}
    distribution = {
        s: dict(
            Counter(
                by_id[e["revision"]].domain or "Без домена"
                for e in status["output"]
                if e["split"] == s
            )
        )
        for s in SPLITS
    }
    common = dict(
        policy=POLICY,
        seed=b.plan["seed"],
        profile="messages-jsonl/1",
        encoding="UTF-8 LF",
        rate=b.plan["rate"],
    )
    train_files = {s + ".jsonl": files[s] for s in ("train", "validation")}
    train_files["manifest.json"] = json_bytes(
        dict(**common, sha256={s: hashes[s] for s in ("train", "validation")})
    )
    train_files["quality.json"] = json_bytes(
        dict(
            train=len(data["train"]),
            validation=len(data["validation"]),
            reviewed=status["manual"],
            groups={
                s: len({e["group"] for e in status["output"] if e["split"] == s})
                for s in ("train", "validation")
            },
            domains={s: distribution[s] for s in ("train", "validation")},
            required=status["required"],
            excluded=len(status["excluded"]),
        )
    )
    train_files["CHANGELOG.md"] = (b.changelog + "\n").encode()
    b.training = package(train_files)
    b.holdout = package(
        {
            "test.jsonl": files["test"],
            "manifest.json": json_bytes(
                dict(**common, sha256={"test": hashes["test"]})
            ),
        }
    )
    b.manifest = dict(
        **common,
        rows=status["output"],
        excluded=status["excluded"],
        hashes=hashes,
        data_hash=digest(hashes),
        plan_hash=digest(b.plan),
        distribution=distribution,
        training=digest(b.training),
        holdout=digest(b.holdout),
        required=status["required"],
        manual=status["manual"],
        counts=status["counts"],
    )
    b.sources.set({e["source"] for e in status["output"]})
    b.state = "released"
    b.released = timezone.now()
    b.publisher = user
    b.save()
    event(project, user, "publish_version", b)
    return b


@transaction.atomic
def withdraw(project, user, pk):
    project = lock(project, user)
    b = project.build_set.get(pk=pk)
    if b.state not in ("released", "draft"):
        raise Problem("Версия уже закрыта.")
    b.state = "revoked"
    b.save(update_fields=["state"])
    event(project, user, "withdraw_version", b)


def invalidate(project, user, source=None, revision=None):
    for b in project.build_set.filter(state="released").only("pk", "manifest"):
        if any(
            (source and e["source"] == source.pk)
            or (revision and e["revision"] == revision.pk)
            for e in b.manifest["rows"]
        ):
            b.state = "revoked"
            b.save(update_fields=["state"])
            event(project, user, "invalidate_version", b)


def verify(b, kind):
    blob = bytes(getattr(b, kind))
    if digest(blob) != b.manifest[kind] or digest(b.plan) != b.manifest["plan_hash"]:
        raise Problem("Нарушена целостность версии.")
    with zipfile.ZipFile(io.BytesIO(blob)) as archive:
        for split in ["test"] if kind == "holdout" else ["train", "validation"]:
            content = archive.read(split + ".jsonl")
            if digest(content) != b.manifest["hashes"][split]:
                raise Problem("Изменился хеш выборки.")
            for line in content.decode().removesuffix("\n").split("\n"):
                data, issue, _ = parse(line)
                if issue or encode(data) != line:
                    raise Problem("Данные не прошли действующие правила очистки.")
    return blob


@transaction.atomic
def fetch(project, user, pk, kind):
    if kind not in ("training", "holdout"):
        raise PermissionDenied
    project = lock(project, user, kind == "holdout")
    build = project.build_set.get(pk=pk)
    allowed = {
        s.pk: s.purpose for s in build.sources.filter(project=project, revoked=False)
    }
    if build.state != "released" or any(
        allowed.get(e["source"])
        not in (("eval", "sft") if e["split"] == "test" else ("sft",))
        for e in build.manifest["rows"]
    ):
        raise PermissionDenied
    if Decision.objects.filter(
        revision_id__in=[e["revision"] for e in build.manifest["rows"]], accepted=False
    ).exists():
        raise PermissionDenied
    result = verify(build, kind)
    event(project, user, "download_" + kind, build)
    return result


def compare(a, b):
    old = {r["item"]: r for r in a.manifest["rows"]}
    new = {r["item"]: r for r in b.manifest["rows"]}
    common = old.keys() & new.keys()
    return dict(
        added=sorted(new.keys() - old.keys()),
        removed=sorted(old.keys() - new.keys()),
        edited=sorted(k for k in common if old[k]["revision"] != new[k]["revision"]),
        moved=sorted(k for k in common if old[k]["split"] != new[k]["split"]),
        equal=a.manifest["data_hash"] == b.manifest["data_hash"],
    )
