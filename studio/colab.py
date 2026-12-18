"""Build a version-bound Colab kit from an authorized training export."""

import hashlib
import inspect
import io
import json
import zipfile

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"


def load_splits(blob, expected):
    import hashlib
    import io
    import json
    import zipfile

    if hashlib.sha256(blob).hexdigest() != expected["zip"]:
        raise ValueError("Выберите dataset.zip из комплекта этой версии.")
    splits = {}
    with zipfile.ZipFile(io.BytesIO(blob)) as archive:
        for name in ("train", "validation"):
            raw = archive.read(name + ".jsonl")
            if hashlib.sha256(raw).hexdigest() != expected[name]:
                raise ValueError("Ошибка SHA-256 " + name)
            splits[name] = [json.loads(line)["messages"] for line in raw.splitlines()]
            if not splits[name]:
                raise ValueError("Пустая выборка " + name)
    return splits


def encode_dialogue(tokenizer, messages, limit):
    # Qwen ChatML. Mask the prompt and every user/system turn.
    def render(turns, prompt=False):
        return tokenizer.apply_chat_template(
            turns, tokenize=False, add_generation_prompt=prompt
        )

    def ids(text):
        return tokenizer.encode(text, add_special_tokens=False)

    tokens = ids(render(messages))
    if len(tokens) > limit:
        raise ValueError(
            f"Длина диалога {len(tokens)} превышает лимит {limit}. Проверьте данные."
        )
    labels = [-100] * len(tokens)
    for i, turn in enumerate(messages):
        if turn["role"] != "assistant":
            continue
        start = ids(render(messages[:i], True))
        end = ids(render(messages[: i + 1]))
        if tokens[: len(start)] != start or tokens[: len(end)] != end:
            raise ValueError("Шаблон не позволяет точно выделить ответ.")
        labels[len(start) : len(end)] = tokens[len(start) : len(end)]
    if all(label == -100 for label in labels):
        raise ValueError("В диалоге нет обучаемого ответа.")
    return tokens, labels


def warning(history):
    # Three consecutive measured train/validation pairs, ignoring epoch zero.
    for a, b, c in zip(history[1:], history[2:], history[3:], strict=False):
        if (
            a["train_loss"] > b["train_loss"] > c["train_loss"]
            and a["val_loss"] < b["val_loss"] < c["val_loss"]
            and c["val_loss"] >= a["val_loss"] * 1.01
        ):
            return c["epoch"]


def selection(history, patience, delta):
    best = min(history[1:], key=lambda p: p["val_loss"])
    reference = history[0]["val_loss"]
    stale = 0
    for point in history[1:]:
        if reference - point["val_loss"] > delta:
            stale = 0
            reference = point["val_loss"]
        else:
            stale += 1
    return best["epoch"], bool(patience and stale >= patience)


def train_adapter(config, splits, directory, resume=None, *, local=None):
    import hashlib
    import importlib.metadata
    import json
    import math
    import random
    import shutil
    from pathlib import Path

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("В Colab выберите среду выполнения с GPU.")
    torch.manual_seed(config["seed"])
    rng = random.Random(config["seed"])
    source = local.source if local else config["model"]
    revision = config["revision"]
    tokenizer = AutoTokenizer.from_pretrained(source, revision=revision)
    encoded = {
        name: [encode_dialogue(tokenizer, row, config["max_length"]) for row in rows]
        for name, rows in splits.items()
    }
    if local and config["engine"] == "qlora":
        model = local.qlora(config)
    elif local and config["engine"] in ("unsloth", "unsloth4"):
        model = local.unsloth(config)
    else:
        base = AutoModelForCausalLM.from_pretrained(
            source, revision=revision, dtype=torch.float16, use_safetensors=True
        ).to("cuda")
        base.config.use_cache = False
        model = get_peft_model(
            base,
            LoraConfig(
                r=8,
                lora_alpha=16,
                lora_dropout=0.05,
                task_type="CAUSAL_LM",
                target_modules=["q_proj", "v_proj"],
            ),
        )
    if local and config["engine"] in ("qlora", "unsloth4"):
        from bitsandbytes.nn import Linear4bit

        if not any(isinstance(layer, Linear4bit) for layer in model.modules()):
            raise RuntimeError("No NF4 layers loaded")
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=config["lr"])

    def forward(row):
        if local:
            local.check()
        tokens, labels = row
        value = model(
            input_ids=torch.tensor([tokens], device="cuda"),
            labels=torch.tensor([labels], device="cuda"),
        )
        if not torch.isfinite(value.loss):
            raise ArithmeticError(
                "Нестабильное обучение. Проверьте данные и параметры."
            )
        return value

    @torch.no_grad()
    def evaluate():
        model.eval()
        total = count = correct = 0
        for row in encoded["validation"]:
            weight = sum(label != -100 for label in row[1][1:])
            result = forward(row)
            target = torch.tensor(row[1][1:], device="cuda")
            predicted = result.logits[0, :-1].argmax(dim=-1)
            correct += ((target != -100) & (predicted == target)).sum().item()
            total += result.loss.item() * weight
            del result
            count += weight
        return total / count, correct / count

    directory = Path(directory)
    directory.mkdir(exist_ok=True, parents=True)
    checkpoints = directory.with_name(directory.name + "-checkpoints")
    checkpoints.mkdir(exist_ok=True)
    patience = config.get("patience", 3)
    delta = config.get("min_delta", 0.001)
    interval = config.get("checkpoint_every", 1)
    if (
        not 1 <= config["epochs"] <= 1000
        or not 0 <= patience <= 1000
        or not 1 <= interval <= 1000
        or not 0 <= delta <= 10
    ):
        raise ValueError("Проверьте параметры остановки и сохранения.")
    before, accuracy = evaluate()
    history = [dict(epoch=0, val_loss=before, accuracy=accuracy)]
    print("Validation до обучения", before)
    batch = config["accumulation"]
    data = encoded["train"]
    steps = 0
    order = list(range(len(data)))
    if resume:
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file

        resume = Path(resume)
        state = torch.load(resume / "state.pt", map_location="cpu", weights_only=True)
        if state["config"] != config or not config.get("sha256"):
            raise ValueError("Данные или настройки изменились")
        history, order, steps = state["history"], state["order"], state["steps"]
        before = history[0]["val_loss"]
        set_peft_model_state_dict(
            model, load_file(str(resume / "adapter_model.safetensors"))
        )
        optimizer.load_state_dict(state["optimizer"])
        rng.setstate(state["rng"])
        torch.set_rng_state(state["cpu"])
        torch.cuda.set_rng_state(state["cuda"])
        shutil.copyfile(
            resume / "best.safetensors", directory / "adapter_model.safetensors"
        )
        shutil.copyfile(
            resume / "adapter_config.json", directory / "adapter_config.json"
        )
        if len(history) > config["epochs"] or selection(history, patience, delta)[1]:
            raise ValueError("Запуск уже завершён")
    if local:
        local.progress(history, steps)
    for epoch in range(len(history), config["epochs"] + 1):
        total = count = 0
        model.train()
        rng.shuffle(order)
        for offset in range(0, len(data), batch):
            group = [data[i] for i in order[offset : offset + batch]]
            optimizer.zero_grad(set_to_none=True)
            for row in group:
                loss = forward(row).loss
                weight = sum(label != -100 for label in row[1][1:])
                total += loss.item() * weight
                count += weight
                (loss / len(group)).backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step()
            steps += 1
            if local:
                local.progress(history, steps)
            if steps % 10 == 0:
                print(
                    "Шаг", steps, "из", math.ceil(len(data) / batch) * config["epochs"]
                )
        after, accuracy = evaluate()
        history.append(
            dict(
                epoch=epoch, train_loss=total / count, val_loss=after, accuracy=accuracy
            )
        )
        print(history[-1])
        if warning(history) == epoch:
            print("Возможное переобучение с эпохи", epoch)
        best, stop = selection(history, patience, delta)
        if best == epoch:
            model.save_pretrained(directory, safe_serialization=True)
        if (
            epoch % interval == 0
            or stop
            or epoch == config["epochs"]
            or (local and local.pausing())
        ):
            dest = checkpoints / f"epoch-{epoch:04d}"
            dest.mkdir(exist_ok=True)
            model.save_pretrained(dest, safe_serialization=True)
            shutil.copyfile(
                directory / "adapter_model.safetensors", dest / "best.safetensors"
            )
            state = dict(
                config=config,
                history=history,
                order=order,
                steps=steps,
                optimizer=optimizer.state_dict(),
                rng=rng.getstate(),
                cpu=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state(),
            )
            torch.save(state, dest / "state.tmp")
            (dest / "history.json").write_text(json.dumps(history), encoding="utf8")
            (dest / "state.tmp").replace(dest / "state.pt")
            print("Checkpoint", dest)
        if local:
            local.progress(history, steps, boundary=True)
        if stop:
            print("Early Stopping", epoch)
            break
    checksum = hashlib.sha256(
        (directory / "adapter_model.safetensors").read_bytes()
    ).hexdigest()
    tokenizer.save_pretrained(directory)
    return dict(
        config=config,
        completed_epochs=epoch,
        best_epoch=best,
        stopped_early=stop and epoch < config["epochs"],
        adapter_sha256=checksum,
        steps=steps,
        before=before,
        history=history,
        after=after,
        gpu=torch.cuda.get_device_name(),
        counts={k: len(v) for k, v in encoded.items()},
        packages={
            n: importlib.metadata.version(n)
            for n in ("torch", "transformers", "peft", "accelerate")
        },
    )


def save_result(directory, report):
    import json
    import shutil
    from pathlib import Path

    path = Path(directory)
    (path / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf8"
    )
    return shutil.make_archive(str(path), "zip", path)


def pack(files):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in files.items():
            archive.writestr(
                zipfile.ZipInfo(name), data, compress_type=zipfile.ZIP_DEFLATED
            )
    return out.getvalue()


def kit(training, number, settings=None):
    with zipfile.ZipFile(io.BytesIO(training)) as archive:
        parts = {s: archive.read(s + ".jsonl") for s in ("train", "validation")}
    dataset = pack({s + ".jsonl": raw for s, raw in parts.items()})
    expected = {
        s: hashlib.sha256(raw).hexdigest()
        for s, raw in dict(parts, zip=dataset).items()
    }
    load_splits(dataset, expected)
    config = dict(
        version=number,
        model=MODEL,
        revision=REVISION,
        sha256=expected,
        lr=0.0002,
        epochs=1,
        accumulation=4,
        max_length=1024,
        seed=1729,
    )
    config.update(patience=3, min_delta=0.001, checkpoint_every=1)
    if settings:
        config.update(settings)
    cells = []

    def add(source, markdown=False):
        cell = dict(
            cell_type="markdown" if markdown else "code",
            metadata={},
            id=f"ds-{len(cells)}",
            source=source.splitlines(keepends=True),
        )
        if not markdown:
            cell.update(outputs=[], execution_count=None)
        cells.append(cell)

    add(
        f"""# Data Studio · версия {number} · LoRA
Выберите **Среда выполнения → Сменить среду выполнения → GPU**. Запускайте ячейки по порядку. При запросе загрузите dataset.zip из этого комплекта. Продолжайте только при разрешении на обработку данных в Google Colab.

Модель Qwen2.5 0.5B Instruct. До {config["epochs"]} эпох, обучаются адаптеры внимания по репликам assistant. Выборка Validation используется только для оценки. После завершения сохраните архив адаптера до отключения среды.""",
        True,
    )
    add(
        'import subprocess, sys\nsubprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "transformers==5.5.4", "peft==0.18.1", "accelerate==1.14.0"])'
    )
    add(
        "## Данные и настройки\nЛимит max_length проверяется до обучения. При превышении обработка остановится без обрезки диалога.",
        True,
    )
    add("config = " + json.dumps(config, indent=2))
    add(inspect.getsource(load_splits))
    add("""from google.colab import files
uploaded = files.upload()
if len(uploaded) != 1:
    raise ValueError("Выберите ровно один dataset.zip")
splits = load_splits(next(iter(uploaded.values())), config["sha256"])
print({k: len(v) for k,v in splits.items()})""")
    add(
        "## Обучение и оценка\nСравните среднюю ошибку по токенам ответов на Validation до и после обучения. Меньшее значение лучше.",
        True,
    )
    for function in (encode_dialogue, warning, selection, train_adapter, save_result):
        add(inspect.getsource(function))
    add("""import tempfile
# Для продолжения укажите каталог своего checkpoint с state.pt.
# Для постоянного хранения укажите папку на подключённом Google Drive.
resume = None
storage = None
directory = tempfile.mkdtemp(prefix="data-studio-lora-", dir=storage)
print("Checkpoints:",directory+"-checkpoints")
report = train_adapter(config, splits, directory, resume=resume)
print(report)
result = save_result(directory, report)""")
    add(
        "## Скачивание\nАрхив содержит адаптер PEFT, токенизатор и report.json. Для загрузки адаптера нужна та же базовая модель.",
        True,
    )
    add(
        'files.download(result)\n# Для Лаборатории обучения можно скачать только метрики\nfiles.download(directory + "/report.json")'
    )
    notebook = dict(
        nbformat=4,
        nbformat_minor=5,
        cells=cells,
        metadata=dict(
            accelerator="GPU",
            kernelspec=dict(name="python3", display_name="Python 3", language="python"),
        ),
    )
    return pack(
        {
            "train.ipynb": json.dumps(notebook, ensure_ascii=False, indent=2).encode(),
            "dataset.zip": dataset,
        }
    )
