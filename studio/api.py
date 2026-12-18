"""Versioned internal API. Session requests retain the normal CSRF check."""

import csv
import io
import json
import zipfile
from hashlib import sha256

from django.contrib.auth.models import User
from django.core import signing
from django.core.exceptions import ObjectDoesNotExist, PermissionDenied
from django.db import transaction
from django.db.models import Q
from django.http import HttpResponse, JsonResponse
from django.views.decorators.cache import never_cache
from django.views.decorators.csrf import csrf_exempt, csrf_protect

from . import builds, experiments, semantic
from .formats import MAX_BYTES, Problem, detect, preview
from .jobs import enqueue
from .models import ApiCall, Job, Project
from .planning import live
from .quality import examine
from .services import access, current, event, process, revoke


def issue(user, project):
    return signing.dumps(
        [user.pk, project.pk, user.get_session_auth_hash()], salt="studio-api-v1"
    )


def failure(reason, code):
    return JsonResponse(dict(error=reason), status=code)


def files(request):
    if request.content_type == "application/json":
        obj = json.loads(request.body)
        if not isinstance(obj, dict):
            raise Problem("Нужен объект JSON.")
        raw = obj.pop("data", None)
        data = (
            raw.encode()
            if isinstance(raw, str)
            else json.dumps(raw, ensure_ascii=False).encode()
            if raw is not None
            else b""
        )
        if raw is not None:
            obj.setdefault("format", "jsonl" if isinstance(raw, str) else "json")
        return obj, data
    obj = request.POST.dict()
    upload = request.FILES.get("file")
    if upload:
        obj["format"] = detect(upload.name)
        return obj, upload.read(MAX_BYTES + 1)
    return obj, obj.get("data", "").encode()


def recipe(payload):
    mapping = payload.get("mapping", {})
    if isinstance(mapping, str):
        mapping = json.loads(mapping)
    if not isinstance(mapping, dict) or any(
        k not in ("user", "assistant", "system", "messages")
        or not isinstance(v, str)
        or len(v) > 100
        for k, v in mapping.items()
    ):
        raise Problem("Проверьте сопоставление CSV.")
    return dict(fmt=detect(payload.get("format", "jsonl")), mapping=mapping)


def job_info(job):
    state = job.status
    if state == "queued":
        with transaction.atomic():
            if (
                not Job.objects.select_for_update(skip_locked=True)
                .filter(pk=job.pk)
                .exists()
            ):
                state = "running"
    return dict(
        id=job.pk,
        kind=job.kind,
        status=state,
        attempts=job.attempts,
        result={} if job.kind == "experiment" else job.result,
    )


def show(r):
    examine(r)
    return dict(
        id=r.item_id,
        revision=r.pk,
        version=r.number,
        source=r.item.batch.source_id,
        batch=r.item.batch_id,
        line=r.item.line,
        position=r.item.origin.get("row", r.item.line),
        issue=r.item.issue,
        flags=r.flags,
        messages=r.data,
        tags=r.tags,
        ratings=r.ratings,
        language=r.language,
        domain=r.domain,
    )


def analysis(blob, fmt):
    with zipfile.ZipFile(io.BytesIO(blob)) as package:
        selected = [
            dict(split=split, line=n, messages=json.loads(line)["messages"])
            for split in ("train", "validation")
            for n, line in enumerate(package.read(split + ".jsonl").splitlines(), 1)
        ]
    if fmt == "json":
        return json.dumps(selected, ensure_ascii=False).encode()
    buf = io.StringIO(newline="")
    writer = csv.writer(buf)
    writer.writerow(["split", "line", "position", "role", "content"])
    for row in selected:
        for n, msg in enumerate(row["messages"], 1):
            value = msg["content"]
            if value.lstrip().startswith(("=", "+", "-", "@")) or value.startswith(
                ("\t", "\r", "\n")
            ):
                value = "'" + value
            writer.writerow([row["split"], row["line"], n, msg["role"], value])
    return buf.getvalue().encode("utf-8-sig")


def export(project, user, pk, kind, settings=None):
    if kind not in ("training", "holdout", "csv", "json", "colab"):
        raise Problem("Недопустимый формат.")
    blob = builds.fetch(
        project, user, pk, kind if kind in ("training", "holdout") else "training"
    )
    ext = "zip"
    if kind == "colab":
        from .colab import kit

        build = project.build_set.only("number").get(pk=pk)
        blob = kit(blob, build.number, settings)
        event(project, user, "colab_export", build)
    if kind in ("csv", "json"):
        blob = analysis(blob, kind)
        ext = kind
        event(
            project, user, "analysis_" + kind, project.build_set.only("pk").get(pk=pk)
        )
    return HttpResponse(
        blob,
        content_type={
            "zip": "application/zip",
            "json": "application/json",
            "csv": "text/csv; charset=utf-8",
        }[ext],
        headers={
            "Content-Disposition": f'attachment; filename="build-{pk}-{kind}.{ext}"'
        },
    )


def mark_pairs(project, rows):
    ids = [r.pk for r in rows]
    links = semantic.pairs(project).filter(Q(left_id__in=ids) | Q(right_id__in=ids))
    matched = {pk for pair in links.values_list("left_id", "right_id") for pk in pair}
    for row in rows:
        row.links = row.pk in matched


def read(request, p, path):
    parts = path.split("/")
    if path == "experiments":
        return JsonResponse(
            dict(results=[experiments.summary(j) for j in experiments.history(p)[:100]])
        )
    if parts[0] == "experiments" and parts[2:] == ["results"]:
        job = experiments.history(p).get(pk=int(parts[1]))
        return JsonResponse(experiments.results(job, request.user))
    opts = request.GET
    if path == "sources":
        return JsonResponse(
            {"sources": list(p.source_set.values("id", "name", "purpose", "revoked"))}
        )
    if path == "sessions":
        qs = current(p).filter(item__batch__source__revoked=False)
        if opts.get("eligible") == "1":
            qs = qs.filter(pk__in=semantic.active(p).values("pk"))
        if opts.get("source"):
            qs = qs.filter(item__batch__source_id=int(opts["source"]))
        if opts.get("issue"):
            qs = qs.filter(item__issue=opts["issue"])
        size = max(1, min(100, int(opts.get("limit", 30))))
        rows = list(
            qs.filter(item_id__gt=int(opts.get("after", 0))).order_by("item_id")[
                : size + 1
            ]
        )
        mark_pairs(p, rows)
        return JsonResponse(
            dict(
                results=[show(r) for r in rows[:size]],
                next=rows[size - 1].item_id if len(rows) > size else None,
            )
        )
    if path == "builds":
        return JsonResponse(
            {
                "versions": list(
                    p.build_set.order_by("-number").values(
                        "id", "number", "state", "created", "released"
                    )
                )
            }
        )
    if path == "duplicates":
        rows = semantic.pairs(p).filter(pk__gt=int(opts.get("after", 0))).order_by("pk")
        return JsonResponse(
            {
                "results": list(
                    rows.values("id", "left__item_id", "right__item_id", "score")[:100]
                )
            }
        )
    if len(parts) < 2:
        return failure("Не найдено", 404)
    pk = int(parts[1])
    if parts[0] == "jobs" and len(parts) == 2:
        return JsonResponse(job_info(p.job_set.defer("raw").get(pk=pk)))
    if parts[0] == "sessions" and len(parts) == 2:
        row = current(p).get(item_id=pk, item__batch__source__revoked=False)
        mark_pairs(p, [row])
        return JsonResponse(show(row), headers={"ETag": f'"{row.number}"'})
    if parts[0] == "builds" and parts[2:] == ["report"]:
        b = p.build_set.defer("training", "holdout").get(pk=pk)
        if b.state == "draft":
            status = builds.assess(b, live(p))
            return JsonResponse(
                dict(
                    state=b.state,
                    **{
                        k: v
                        for k, v in status.items()
                        if k not in ("output", "excluded")
                    },
                )
            )
        return JsonResponse(
            dict(
                state=b.state,
                counts=b.manifest.get("counts"),
                data_hash=b.manifest.get("data_hash"),
                required=b.manifest.get("required"),
                reviewed=b.manifest.get("manual"),
            )
        )
    if parts[0] == "exports" and parts[2:] == ["download"]:
        return export(p, request.user, pk, opts.get("format", "training"))
    return failure("Не найдено", 404)


def execute(request, p, path, obj, raw):
    u = request.user
    parts = path.split("/")
    if path == "experiments":
        job = experiments.launch(p, u, obj["server"], obj["model"])
        return dict(id=job.pk), 202
    if parts[0] == "experiments" and parts[2:] == ["votes"]:
        job = experiments.vote(p, u, int(parts[1]), int(obj["position"]), obj["choice"])
        return dict(reviewed=len(job.result["votes"])), 201
    if path in ("imports", "sources"):
        access(p, u)
        if obj.get("consent") not in (True, "yes", "true"):
            raise Problem("Подтвердите права на обработку.")
        if obj.get("source_id"):
            source = p.source_set.get(pk=int(obj["source_id"]), revoked=False)
            values = dict(name=source.name, owner=source.owner, purpose=source.purpose)
        else:
            values = {k: obj[k].strip() for k in ["name", "owner", "purpose"]}
        if (
            not all(values.values())
            or values["purpose"] not in ("sft", "eval")
            or max(map(len, values.values())) > 100
        ):
            raise Problem("Проверьте параметры источника.")
        if path == "sources":
            if p.source_set.filter(name=values["name"]).exists():
                raise Problem("Имя источника занято.")
            source = p.source_set.create(**values)
            event(p, u, "source", source)
            return dict(id=source.pk, grant_id=source.pk), 201
        if not raw:
            raise Problem("Пустой файл.")
        job = enqueue(p, u, "import", {**values, **recipe(obj)}, raw)
        return dict(job_id=job.pk), 202
    if path in ("quality", "index"):
        return dict(
            job_id=enqueue(p, u, "quality" if path == "quality" else "semantic").pk
        ), 202
    if path == "builds":
        b = builds.create(p, u, int(obj.get("rate", 15)), obj["description"])
        return dict(id=b.pk, number=b.number), 201
    if len(parts) != 3:
        raise Problem("Неизвестная операция.")
    key, pk, op = parts[0], int(parts[1]), parts[2]
    if key == "sources" and op == "grants":
        access(p, u)
        source = p.source_set.get(pk=pk, revoked=False)
        if obj.get("purpose") != source.purpose or obj.get("consent") not in (
            True,
            "true",
            "yes",
        ):
            raise Problem("Подтвердите разрешение для исходной цели.")
        event(p, u, "confirm_grant", source)
        return dict(grant_id=source.pk, purpose=source.purpose), 200
    if key == "sessions" and op == "revisions":
        rev = current(p).get(item_id=pk, item__batch__source__revoked=False)
        if request.headers.get("If-Match") != f'"{rev.number}"':
            return dict(error="Устаревшая версия или отсутствует If-Match."), 412
        saved = process(p, u, pk, rev.number, "edit", obj["messages"])
        return dict(revision=saved.pk, version=saved.number), 201
    if key == "revisions" and op in ("reviews", "annotations"):
        rev = current(p).get(pk=pk, item__batch__source__revoked=False)
        if op == "reviews":
            action = obj["decision"]
            if action not in ("accept", "reject", "critical"):
                raise Problem("Неизвестное решение.")
            process(p, u, rev.item_id, rev.number, action)
        else:
            process(p, u, rev.item_id, rev.number, "comment", obj["comment"])
        return dict(ok=True), 201
    if key == "grants" and op == "revoke":
        revoke(p, u, pk)
        return dict(revoked=True), 200
    if key == "builds":
        b = p.build_set.defer("training", "holdout").get(pk=pk)
        if op == "validate":
            if b.state != "draft":
                raise Problem("Кандидат закрыт.")
            state = builds.assess(b, live(p))
            return {
                k: v for k, v in state.items() if k not in ("output", "excluded")
            }, 200
        if op == "release":
            release = builds.release(p, u, pk)
            return dict(export_id=release.pk, hash=release.manifest["data_hash"]), 201
        if op == "withdraw":
            builds.withdraw(p, u, pk)
            return dict(revoked=True), 200
        if op == "exports":
            if b.state != "released":
                raise Problem("Нет доступной версии.")
            return dict(export_id=pk), 200
    raise Problem("Неизвестная операция.")


def dispatch(request, project_id, path):
    try:
        if not request.user.is_authenticated:
            return failure("Требуется вход.", 401)
        p = Project.objects.get(pk=project_id)
        if not (
            p.editors.filter(pk=request.user.pk).exists()
            or p.reviewers.filter(pk=request.user.pk).exists()
        ):
            raise PermissionDenied
        path = path.rstrip("/")
        if request.method == "GET":
            return read(request, p, path)
        if request.method != "POST":
            return failure("Нужен GET или POST.", 405)
        obj, raw = files(request)
        if path == "search":
            return JsonResponse({"results": semantic.search(p, obj["query"])})
        if path == "preview":
            access(p, request.user)
            return JsonResponse({"results": preview(raw, **recipe(obj))})
        key = request.headers.get("Idempotency-Key", "").strip()
        if not key or len(key) > 120:
            return failure("Нужен Idempotency-Key до 120 символов.", 400)
        digest = sha256(
            json.dumps(
                [path, obj, request.headers.get("If-Match"), sha256(raw).hexdigest()],
                sort_keys=True,
            ).encode()
        ).hexdigest()
        with transaction.atomic():
            p = Project.objects.select_for_update().get(pk=p.pk)
            saved = ApiCall.objects.filter(
                project=p, user=request.user, key=key
            ).first()
            if saved:
                if saved.digest != digest:
                    return failure("Ключ уже использован для другого запроса.", 409)
                return JsonResponse(saved.response, status=saved.status)
            response, status = execute(request, p, path, obj, raw)
            if status < 300:
                ApiCall.objects.create(
                    project=p,
                    user=request.user,
                    key=key,
                    digest=digest,
                    response=response,
                    status=status,
                )
            return JsonResponse(response, status=status)
    except ObjectDoesNotExist:
        return failure("Не найдено.", 404)
    except PermissionDenied:
        return failure("Доступ запрещён.", 403)
    except Problem as err:
        return failure(str(err), 422)
    except (
        KeyError,
        TypeError,
        AttributeError,
        ValueError,
        OverflowError,
        RecursionError,
    ):
        return failure("Проверьте параметры запроса.", 400)


@csrf_exempt
@never_cache
def endpoint(request, project_id, path):
    auth = request.headers.get("Authorization", "")
    if not auth:
        return csrf_protect(dispatch)(request, project_id, path)
    try:
        if not auth.startswith("Bearer "):
            raise ValueError
        uid, pid, stamp = signing.loads(auth[7:], salt="studio-api-v1", max_age=3600)
        u = User.objects.get(pk=uid, is_active=True)
        if pid != project_id or stamp != u.get_session_auth_hash():
            raise ValueError
    except (User.DoesNotExist, signing.BadSignature, ValueError):
        return failure("Недействительный токен.", 401)
    request.user = u
    return dispatch(request, project_id, path)
