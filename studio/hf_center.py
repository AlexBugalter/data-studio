"""Editor-only Hugging Face Hub workspace."""

import hashlib
import json
import re
import uuid

from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.core import signing
from django.core.exceptions import PermissionDenied
from django.http import Http404, HttpResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.views.decorators.cache import never_cache
from django.views.decorators.debug import sensitive_post_parameters
from django.views.decorators.http import require_http_methods

from . import colab, hf_review, jobs, services
from . import hf_data as data
from . import hf_publish as pub
from .formats import Problem
from .models import Adapter, Batch, HubOperation, Job, LocalTask
from .preparation import integer
from .views import context


def seal(p, u, action, cfg):
    return signing.dumps([p.pk, u.pk, action, cfg, uuid.uuid4().hex], salt="studio.hub")


def unseal(p, u, action, form):
    try:
        pid, uid, kind, cfg, nonce = signing.loads(
            form.get("ticket", ""), salt="studio.hub", max_age=1800
        )
    except signing.BadSignature:
        raise Problem("Предпросмотр устарел. Повторите его.") from None
    if (pid, uid, kind) != (p.pk, u.pk, action):
        raise PermissionDenied
    return cfg, nonce


def select(p, u, meta, cfg=None):
    options = [
        dict(
            x,
            ticket=seal(
                p,
                u,
                "preview",
                dict(
                    repo=meta["repo"],
                    revision=meta["revision"],
                    license=meta["license"],
                    authenticated=meta["authenticated"],
                    **x,
                ),
            ),
        )
        for x in meta["splits"]
    ]
    return dict(meta=meta, options=options)


def preview(p, u, cfg, start, token=""):
    total, rows = data.page(cfg, start, 3, token)
    cols = list(rows[0])
    info = data.mapping(rows[0])
    purpose = (
        "eval"
        if re.search(
            r"(^|[^a-z])(test|validation|valid|dev|eval|holdout)($|[^a-z])",
            cfg["split"].lower(),
        )
        else "sft"
    )
    snap = dict(cfg, offset=start, total=total, columns=cols, purpose=purpose)
    return dict(
        sample=[json.dumps(r, indent=2, ensure_ascii=False)[:3500] for r in rows],
        snapshot=snap,
        fields=cols,
        guess=info,
        ticket=seal(p, u, "import", snap),
        amount=min(100, total - start),
        name=(cfg["repo"] + " · " + cfg["config"] + "/" + cfg["split"])[:100],
    )


def mapping_config(p, u, f):
    cfg, _ = unseal(p, u, "import", f)
    count = integer(f.get("count"), 1, 50000)
    if cfg["offset"] + count > cfg["total"]:
        raise Problem("Указано больше строк, чем осталось.")
    cols = cfg.pop("columns")
    for k in ("chat", "question", "answer", "system", "extra"):
        v = f.get(k, "")
        if v and v not in cols:
            raise Problem("Поле не найдено.")
        cfg[k] = v
    if not cfg["chat"] and (
        not cfg["question"] or not cfg["answer"] or cfg["question"] == cfg["answer"]
    ):
        raise Problem("Укажите messages или разные поля для вопроса и ответа.")
    cfg["count"] = count
    return cfg


def enqueue(p, u, f):
    cfg = mapping_config(p, u, f)
    if f.get("rights") != "on":
        raise Problem("Подтвердите права на импорт.")
    if cfg["purpose"] == "sft" and f.get("purpose") == "sft":
        purpose = "sft"
    else:
        purpose = "eval"
    name = f.get("name", "").strip()
    owner = f.get("owner", "").strip()
    if not name or not owner or max(len(name), len(owner)) > 100:
        raise Problem("Укажите название и владельца до 100 символов.")
    cfg.update(name=name, owner=owner, purpose=purpose)
    if cfg["authenticated"]:
        raw = data.download(cfg, f.get("token", "").strip())
        cfg["payload_sha"] = hashlib.sha256(raw).hexdigest()
        return jobs.enqueue(p, u, "hf_import", cfg, raw)
    return jobs.enqueue(p, u, "hf_import", cfg)


def display(p, u, tab, **kwargs):
    qs = HubOperation.objects.filter(project=p).order_by("-pk")
    return dict(
        project=p,
        tab=tab,
        mapping_fields=[
            ("question", "Вопрос"),
            ("answer", "Ответ"),
            ("extra", "Контекст"),
            ("system", "Инструкция"),
        ],
        batches=Batch.objects.filter(source__project=p, source__revoked=False)
        .select_related("source")
        .defer("original")
        .order_by("-pk"),
        history=qs[:40],
        imports=Job.objects.filter(project=p, kind="hf_import").order_by("-pk")[:12],
        published=qs.filter(kind="dataset", state="published"),
        cloud=qs.filter(kind="cloud")[:20],
        builds=p.build_set.filter(state="released").only("number"),
        adapters=Adapter.objects.filter(run__project=p, archived=False)
        .select_related("run")
        .defer("archive"),
        ggufs=LocalTask.objects.filter(
            project=p, status="done", config__kind="gguf", build__state="released"
        ),
        base=colab.MODEL,
        **kwargs,
    )


def post(p, u, f, ctx):
    op = f.get("op")
    if f.get("project") != str(p.pk):
        raise Problem("Сменился проект. Обновите страницу.")
    token = f.get("token", "").strip()
    if op == "search":
        ctx.update(
            results=data.search(f.get("term", ""), f.get("kind")),
            query=f.get("term"),
            category=f.get("kind"),
        )
    elif op == "inspect":
        meta = data.inspect_dataset(f.get("repo", ""), token)
        ctx.update(select(p, u, meta))
    elif op == "preview":
        cfg, _ = unseal(p, u, "preview", f)
        ctx.update(preview(p, u, cfg, integer(f.get("offset", "0"), 0), token))
    elif op == "compare_local":
        cfg = mapping_config(p, u, f)
        ctx["diff"] = hf_review.compare_local(p, integer(f.get("batch")), cfg, token)
    elif op == "import":
        job = enqueue(p, u, f)
        messages.success(ctx["request"], f"Партия передана в очередь · №{job.pk}")
        return redirect("/hf/?tab=history")
    elif op == "account":
        user = pub.client(token).whoami()
        ctx["account"] = user["name"]
    elif op == "plan":
        kind, pk = f.get("artifact", "").split(":", 1)
        cfg, files = pub.plan(
            p,
            u,
            kind,
            integer(pk),
            f.get("repo", ""),
            f.get("visibility") != "public",
            f.get("license", "").strip(),
        )
        ctx.update(
            plan=cfg,
            card=files["README.md"].decode(),
            ticket=seal(p, u, "publish", cfg),
        )
    elif op == "estimate":
        ctx["quote"] = hf_review.estimate(f)
    elif op == "compare":
        obj = get_object_or_404(
            HubOperation, pk=integer(f.get("operation")), project=p, kind="import"
        )
        if obj.details.get("authenticated") and not token:
            raise Problem("Введите токен чтения.")
        ctx["diff"] = hf_review.compare(obj, token)
    elif op == "cloud_plan":
        src = get_object_or_404(
            HubOperation,
            pk=integer(f.get("source")),
            project=p,
            kind="dataset",
            state="published",
        )
        pub.dataset(p, u, src.details["build"])
        flavor = f.get("flavor")
        if flavor not in ("t4-small", "l4x1", "a10g-small"):
            raise Problem("Выберите GPU.")
        cfg = dict(
            quote=hf_review.estimate(f),
            output=data.repo_id(f.get("repo", "")),
            source=src.pk,
            flavor=flavor,
            epochs=integer(f.get("epochs"), 1, 100),
            minutes=integer(f.get("minutes"), 10, 360),
        )
        ctx.update(launch=cfg, dataset=src, ticket=seal(p, u, "launch", cfg))
    elif op in ("publish", "launch"):
        cfg, nonce = unseal(p, u, op, f)
        destination = cfg.get("repo") or cfg.get("output")
        if f.get("confirm") != "on" or f.get("target") != destination:
            raise Problem("Подтвердите действие и введите точное имя репозитория.")
        api = pub.client(token)
        if op == "publish":
            pub.publish(p, u, cfg, nonce, api)
            return redirect("/hf/?tab=history")
        src = get_object_or_404(HubOperation, pk=cfg["source"], project=p)
        pub.launch(
            p,
            u,
            src,
            destination,
            cfg["epochs"],
            cfg["flavor"],
            cfg["minutes"],
            nonce,
            api,
            token,
            quote=cfg["quote"],
        )
        return redirect("/hf/?tab=cloud")
    elif op in ("sync", "status", "cancel", "retrieve", "card"):
        obj = get_object_or_404(HubOperation, pk=integer(f.get("operation")), project=p)
        if op == "sync":
            if obj.kind != "import" and obj.state != "published":
                raise Problem("Нет опубликованной версии.")
            same = pub.sync_check(
                obj,
                None if obj.kind == "import" else pub.client(token),
                token=token if obj.kind == "import" else "",
            )
            messages.info(
                ctx["request"],
                "Версия совпадает."
                if same
                else "Версия изменилась. Сравните ревизии перед синхронизацией.",
            )
            return redirect("/hf/?tab=history")
        if op == "card" and obj.state == "published":
            _, files = pub.artifacts(
                p, u, obj.kind, obj.details["pk"], obj.details["license"]
            )
            return HttpResponse(
                files["README.md"],
                content_type="text/markdown; charset=utf-8",
                headers={"Content-Disposition": "attachment; filename=README.md"},
            )
        if obj.kind != "cloud":
            raise Problem("Нет облачного запуска.")
        if op == "retrieve":
            run = pub.retrieve(obj, u, pub.client(token))
            return redirect(f"/training-lab/?a={run.pk}")
        if op == "cancel" and f.get("confirm") != "on":
            raise Problem("Подтвердите отмену.")
        pub.manage_cloud(obj, pub.client(token), op)
        return redirect("/hf/?tab=cloud")
    else:
        raise Problem("Неизвестное действие.")


@sensitive_post_parameters("token")
@login_required
@never_cache
@require_http_methods(["GET", "POST"])
def center(request):
    p, _ = context(request)
    u = request.user
    services.access(p, u)
    tab = request.GET.get("tab", "import")
    ctx = dict(request=request)
    if request.method == "POST":
        try:
            response = post(p, u, request.POST, ctx)
            if response is not None:
                return response
        except (Http404, PermissionDenied):
            raise
        except Problem as exc:
            messages.error(request, str(exc))
        except Exception as exc:
            # The SDK can include an Authorization header or signed URL in an exception.
            code = getattr(getattr(exc, "response", None), "status_code", None)
            messages.error(
                request,
                (
                    "Ошибка Hub HTTP " + str(code)
                    if isinstance(code, int)
                    else "Ошибка операции Hub · " + type(exc).__name__
                )
                + ". Проверьте доступ, формат и журнал перед повтором.",
            )
    return render(request, "hf.html", display(p, u, tab, **ctx))
