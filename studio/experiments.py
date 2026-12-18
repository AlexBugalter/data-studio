"""Local model experiments on the fixed synthetic validation split."""

import json
import secrets
from collections import Counter
from functools import partial
from http.client import HTTPConnection, HTTPException

from django.conf import settings
from django.contrib import messages
from django.core.exceptions import PermissionDenied
from django.db import transaction
from django.shortcuts import get_object_or_404, redirect, render
from django.utils import timezone

import experiment

from .formats import Problem
from .services import access, event

SERVERS = {
    "lmstudio": ("LM Studio", 1234, "/api/v1/models"),
    "unsloth": ("Unsloth", 8888, "/api/inference/loaded-models"),
}
ERRORS = (OSError, HTTPException, ValueError, KeyError, TypeError, IndexError)


def headers(server):
    path = settings.PRIVATE / f"{server}.key"
    return (
        {"Authorization": "Bearer " + path.read_text().strip()} if path.exists() else {}
    )


def models(server):
    label, port, path = SERVERS[server]
    conn = HTTPConnection("127.0.0.1", port, timeout=3)
    try:
        conn.request("GET", path, headers=headers(server))
        response = conn.getresponse()
        if response.status != 200:
            raise Problem(f"{label} · HTTP {response.status}. Проверьте доступ.")
        data = json.load(response)
        if server == "unsloth":
            return [item["id"] for item in data["data"]]
        return [
            instance["id"]
            for item in data["models"]
            if item["type"] == "llm"
            for instance in item["loaded_instances"]
        ]
    finally:
        conn.close()


def launch(project, user, server, model):
    from .jobs import enqueue

    access(project, user)
    if not isinstance(server, str) or server not in SERVERS:
        raise Problem("Выберите сервер.")
    try:
        if model not in models(server):
            raise Problem("Загрузите выбранную модель на локальном сервере.")
    except Problem:
        raise
    except ERRORS as exc:
        raise Problem("Не удалось получить список моделей.") from exc
    plan = json.loads(experiment.PLAN.read_bytes())
    args = dict(
        server=server,
        model=model,
        instruction=plan["instruction"],
        train=plan["train"],
        validation=plan["validation"],
        seed=secrets.randbits(63),
    )
    return enqueue(project, user, "experiment", args)


def execute(args):
    server = args["server"]
    cases = [
        (domain, word, answer)
        for domain, words in args["validation"].items()
        for word, answer in words.items()
    ]
    try:
        if args["model"] not in models(server):
            raise Problem("Выбранная модель выгружена.")
        infer = partial(
            experiment.ask, port=SERVERS[server][1], headers=headers(server)
        )
        rows = experiment.generate(args, cases, infer, seed=args["seed"])
        return dict(rows=rows, metrics=experiment.score(rows), votes=[])
    except Problem:
        raise
    except (*ERRORS, RuntimeError) as exc:
        raise Problem(
            "Ошибка локальной генерации. Проверьте модель, API и доступ."
        ) from exc


def history(project):
    return project.job_set.filter(kind="experiment").defer("raw").order_by("-pk")


def summary(job):
    return dict(
        id=job.pk,
        server=SERVERS[job.args["server"]][0],
        model=job.args["model"],
        status=job.status,
        created=job.created.isoformat(),
        reviewed=len(job.result.get("votes", [])),
    )


def results(job, user):
    info = summary(job)
    if job.status != "done":
        return dict(info, error=job.result.get("error"))
    rows = job.result["rows"]
    votes = job.result["votes"]
    info["total"] = len(rows)
    if len(votes) < len(rows) and job.author_id != user.pk:
        row = rows[len(votes)]
        info["pair"] = {k: row[k] for k in ("word", "expected", "answers", "domain")}
    if job.author_id == user.pk or len(votes) == len(rows):
        info["metrics"] = job.result["metrics"]
        info["instruction"] = job.args["instruction"]
        info["train"] = job.args["train"]
        info["rows"] = rows
        if len(votes) == len(rows):
            tally = Counter(v["winner"] for v in votes)
            info["human"] = {
                k: tally[k] for k in ("baseline", "few_shot", "tie", "neither")
            }
            info["votes"] = votes
    return info


@transaction.atomic
def vote(project, user, pk, position, choice):
    access(project, user, review=True)
    job = history(project).select_for_update().get(pk=pk, status="done")
    if job.author_id == user.pk:
        raise PermissionDenied
    votes = job.result["votes"]
    rows = job.result["rows"]
    if (
        position != len(votes)
        or position >= len(rows)
        or choice not in ("A", "B", "tie", "neither")
    ):
        raise Problem("Пара уже оценена или выбор некорректен. Обновите страницу.")
    winner = (
        rows[position]["key"]["AB".index(choice)] if choice in ("A", "B") else choice
    )
    votes.append(
        dict(
            reviewer=user.pk,
            choice=choice,
            winner=winner,
            at=timezone.now().isoformat(),
        )
    )
    job.save(update_fields=["result"])
    event(project, user, "experiment_vote", job)
    return job


def page(request, project, editor):
    runs = history(project)
    selected = request.GET.get("id", "")
    job = (
        get_object_or_404(runs, pk=int(selected))
        if selected.isdecimal()
        else runs.first()
    )
    if request.method == "POST":
        try:
            if request.POST.get("op") == "vote":
                if not job or selected != str(job.pk):
                    raise Problem("Откройте эксперимент из истории.")
                job = vote(
                    project,
                    request.user,
                    job.pk,
                    int(request.POST.get("position", -1)),
                    request.POST.get("choice"),
                )
            else:
                server, _, model = request.POST.get("model", "").partition(":")
                job = launch(project, request.user, server, model)
        except (Problem, ValueError) as exc:
            messages.error(
                request,
                str(exc) if isinstance(exc, Problem) else "Некорректная позиция.",
            )
        return redirect("/?tab=experiments" + (f"&id={job.pk}" if job else ""))
    options = []
    warnings = []
    if editor:
        for server, (label, port, _) in SERVERS.items():
            try:
                available = models(server)
                options.extend((server + ":" + m, label + " · " + m) for m in available)
                if not available:
                    warnings.append(label + " · загрузите модель")
            except ERRORS:
                warnings.append(f"{label} · проверьте порт {port} и ключ")
    return render(
        request,
        "workspace.html",
        dict(
            tab="experiments",
            project=project,
            editor=editor,
            options=options,
            selected_model=f"{job.args['server']}:{job.args['model']}" if job else "",
            warnings=warnings,
            history=[summary(j) for j in runs[:100]],
            run=results(job, request.user) if job else None,
        ),
    )
