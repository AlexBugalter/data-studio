"""Private, project-scoped conversations with explicit promotion to SFT."""

from concurrent.futures import ThreadPoolExecutor

from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.db import transaction
from django.shortcuts import get_object_or_404, redirect, render
from django.views.decorators.cache import never_cache
from django.views.decorators.http import require_http_methods

from . import experiments, hub, services
from .checks import Message, encode, scrub
from .models import ChatThread
from .views import context

Problem = services.Problem


def clean(text):
    message = Message(role="user", content=text).model_dump()
    scrub([message])
    return message["content"].strip()


def history(thread, stop=None):
    data = []
    if thread.system:
        data.append(dict(role="system", content=thread.system))
    for turn in thread.turns[:stop]:
        chosen = turn["answers"][turn["choice"]]
        data.extend(
            [
                dict(role="user", content=turn["prompt"]),
                dict(
                    role="assistant", content=chosen.get("correction") or chosen["text"]
                ),
            ]
        )
    return data


def ask(instance, context_data):
    server = instance["server"]
    answer = dict(
        model=instance["label"],
        provider=instance["provider"],
        value=instance["value"],
        vote="",
    )
    try:
        result = experiments.experiment.ask(
            context_data,
            instance["id"],
            port=experiments.SERVERS[server][1],
            headers=experiments.headers(server),
            max_tokens=512,
        )
        answer.update(
            text=clean(result["answer"]),
            tokens=int(result["tokens"]),
            ms=int(result["ms"]),
            cut=result["finish"] == "length",
        )
    except (*experiments.ERRORS, RuntimeError, AttributeError):
        answer.update(
            error="Ответ не получен. Проверьте загрузку модели и размер контекста."
        )
    return answer


def send(thread, form, available):
    if len(thread.turns) >= 31:
        raise Problem("Достигнут предел в 31 обмен. Начните новый чат.")
    prompt = clean(form.get("prompt", ""))
    if not thread.pk and form.get("system", "").strip():
        thread.system = clean(form["system"])
    ids = [form.get("first", "")]
    if form.get("second"):
        ids.append(form["second"])
    if len(set(ids)) != len(ids) or any(i not in available for i in ids):
        raise Problem("Выберите одну или две разные загруженные модели.")
    data = history(thread) + [dict(role="user", content=prompt)]
    with ThreadPoolExecutor(max_workers=2) as pool:
        answers = list(pool.map(lambda i: ask(available[i], data), ids))
    choice = next((i for i, a in enumerate(answers) if a.get("text")), None)
    if choice is None:
        raise Problem(answers[0]["error"])
    if not thread.pk:
        thread.title = prompt[:96]
    thread.turns.append(dict(prompt=prompt, answers=answers, choice=choice))


def change(thread, form):
    op = form["action"]
    if op in ("archive", "restore"):
        thread.archived = op == "archive"
        return
    if op == "rename":
        thread.title = clean(form.get("title", ""))[:100]
        return
    i, j = int(form["turn"]), int(form["answer"])
    if i < 0 or j < 0:
        raise Problem("Выберите ответ.")
    turn = thread.turns[i]
    a = turn["answers"][j]
    if not a.get("text"):
        raise Problem("Пустой ответ")
    if op in ("up", "down"):
        a["vote"] = "" if a["vote"] == op else op
    elif op == "choose" and i == len(thread.turns) - 1:
        turn["choice"] = j
    elif op == "correct" and i == len(thread.turns) - 1 and not a.get("item"):
        a["correction"] = clean(form["response"])
        turn["choice"] = j
    elif op == "promote" and not a.get("item"):
        if form.get("consent") != "yes":
            raise Problem("Подтвердите право использовать диалог для обучения.")
        owner = clean(form.get("owner", ""))
        text = clean(form["response"])
        data = history(thread, i) + [
            dict(role="user", content=turn["prompt"]),
            dict(role="assistant", content=text),
        ]
        source = f"Чат {thread.pk} · {a['provider']} · {a['model']}"[:100]
        batch, _ = services.ingest(
            thread.project,
            thread.author,
            source,
            owner,
            "sft",
            encode(data).encode("utf8"),
        )
        item = batch.item_set.get()
        a.update(item=item.pk, source=batch.source_id, saved=text)
        if i == len(thread.turns) - 1:
            a["correction"] = text
            turn["choice"] = j
    else:
        raise Problem("Действие недоступно для этого ответа.")


def apply(project, user, thread, form, available):
    if form.get("project") != str(project.pk) or int(form["version"]) != thread.version:
        raise Problem("Чат изменился. Обновите страницу.")
    op = form["action"]
    if thread.archived and op != "restore":
        raise Problem("Восстановите чат из архива.")
    if op == "send":
        send(thread, form, available)
    elif not thread.pk:
        raise Problem("Чат не найден.")
    with transaction.atomic():
        services.access(project, user)
        if thread.pk:
            current = ChatThread.objects.select_for_update().get(
                pk=thread.pk, author=user, project=project
            )
            if current.version != thread.version:
                raise Problem("Другая вкладка изменила чат. Обновите страницу.")
        if op != "send":
            change(thread, form)
        thread.version += 1
        thread.save()
        services.event(project, user, "chat_" + op, thread)


@login_required
@never_cache
@require_http_methods(["GET", "POST"])
def talk(request, pk=None):
    project, _ = context(request)
    services.access(project, request.user)
    query = ChatThread.objects.filter(project=project, author=request.user)
    thread = (
        get_object_or_404(query, pk=pk)
        if pk
        else ChatThread(project=project, author=request.user)
    )
    form = request.POST
    available = {}
    if request.method == "GET" or form.get("action") == "send":
        available = {
            i["value"]: i
            for server in hub.servers(project)
            for i in server["instances"]
        }
    if request.method == "POST":
        try:
            apply(project, request.user, thread, form, available)
            if form["action"] == "promote":
                messages.success(
                    request, "Диалог передан в редактор. Перед выпуском нужна проверка."
                )
            return redirect(
                "/talk/" if thread.archived else f"/talk/{thread.pk}/#latest"
            )
        except Problem as exc:
            messages.error(request, str(exc))
        except (ValueError, IndexError, KeyError):
            messages.error(request, "Проверьте заполнение полей и длину сообщения.")
        if form.get("action") != "send":
            return redirect(request.path)
        thread = (
            get_object_or_404(query, pk=pk)
            if pk
            else ChatThread(project=project, author=request.user)
        )
    previous = thread.turns[-1] if thread.turns else None
    selected = (
        [
            v
            for a in previous["answers"]
            for v, info in available.items()
            if info["provider"] == a["provider"] and info["label"] == a["model"]
        ]
        if previous
        else []
    )
    if request.method == "POST":
        selected = [form.get("first", ""), form.get("second", "")]
    return render(
        request,
        "talk.html",
        dict(
            project=project,
            chat=thread,
            threads=query.only("title", "archived", "updated").order_by("-updated"),
            available=available.values(),
            selected=selected,
            draft=form.get("prompt", ""),
            draft_system=form.get("system", ""),
        ),
    )
