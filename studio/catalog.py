"""Local immutable snapshots of public Hugging Face chat models."""

import hashlib
import json
import re
import shutil
import time
import urllib.request
from pathlib import Path

from .colab import MODEL, REVISION

CACHE = Path(__file__).resolve().parent.parent / ".cache"
LIBRARY = CACHE / "model-library"
FILES = {
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
    "chat_template.jinja",
    "model.safetensors.index.json",
}
WEIGHT = re.compile(r"model(?:-[0-9]{5}-of-[0-9]{5})?\.safetensors")
MIB = 1024**2


def repository(value):
    if (
        not re.fullmatch(
            r"[a-zA-Z0-9][\w.-]{0,95}/[a-zA-Z0-9][\w.-]{0,95}", value, re.ASCII
        )
        or ".." in value
    ):
        raise ValueError("Укажите публичную модель в формате автор/название.")
    return value


def key(repo, revision):
    return hashlib.sha256(f"{repo}@{revision}".encode()).hexdigest()


def folder(repo, revision):
    if (repo, revision) == (MODEL, REVISION) and (
        CACHE / "colab-qwen/model.safetensors"
    ).is_file():
        return CACHE / "colab-qwen"
    return LIBRARY / key(repo, revision)


def metadata(root, repo, revision, license_name):
    cfg = json.loads((root / "config.json").read_bytes())
    if (
        cfg["model_type"] not in ("qwen2", "qwen3", "llama", "mistral")
        or cfg.get("quantization_config")
        or cfg.get("auto_map")
    ):
        raise ValueError(
            "Нужна поддерживаемая неквантованная модель без пользовательского кода."
        )
    weights = list(root.glob("model*.safetensors"))
    if not weights or not (root / "tokenizer.json").is_file():
        raise ValueError("Нет весов или токенизатора")
    return dict(
        repo=repo,
        revision=revision,
        license=license_name,
        id=key(repo, revision),
        size=sum(p.stat().st_size for p in weights) // MIB,
        context=int(cfg["max_position_embeddings"]),
        hidden=int(cfg["hidden_size"]),
        layers=int(cfg["num_hidden_layers"]),
        vocab=int(cfg["vocab_size"]),
        architecture=cfg["model_type"],
    )


def models():
    items = {}
    default = CACHE / "colab-qwen"
    for root in [default, *sorted(LIBRARY.glob("*"))]:
        if not root.is_dir() or root.name.endswith(".partial"):
            continue
        try:
            if root == default:
                repo, rev, license_name = MODEL, REVISION, "—"
            else:
                data = json.loads((root / "manifest.json").read_bytes())
                repo, rev, license_name = (
                    data["repo"],
                    data["revision"],
                    data["license"],
                )
                if root.name != key(repo, rev):
                    continue
            if (root / "revision.txt").read_text().strip() != rev:
                continue
            info = metadata(root, repo, rev, license_name)
            items.setdefault(info["id"], info)
        except (OSError, KeyError, ValueError, TypeError):
            # An incomplete snapshot must not disable the other models.
            continue
    return items


def estimate(info, length, quantized):
    # FP16 embeddings and head stay in memory. NF4 stores block scales too.
    unquantized = min(info["size"], info["hidden"] * info["vocab"] * 4 / MIB)
    weights = (
        info["size"]
        if not quantized
        else unquantized + 0.32 * (info["size"] - unquantized)
    )
    activations = (
        length * (info["hidden"] * info["layers"] * 12 + info["vocab"] * 6) / MIB
    )
    return round(weights + activations + 900)


def open_url(url):
    return urllib.request.urlopen(
        urllib.request.Request(url, headers={"User-Agent": "DataStudio/9"}), timeout=45
    )


def download(repo, runtime):
    repo = repository(repo)
    with open_url(f"https://huggingface.co/api/models/{repo}?blobs=true") as response:
        data = json.loads(response.read(8 * MIB))
    revision = data["sha"]
    if not re.fullmatch("[a-f0-9]{40}", revision):
        raise ValueError("Invalid revision")
    files = {
        row["rfilename"]: row
        for row in data["siblings"]
        if row["rfilename"] in FILES or WEIGHT.fullmatch(row["rfilename"])
    }
    if not {
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
    } <= files.keys() or not any(WEIGHT.fullmatch(name) for name in files):
        raise ValueError("Модель должна содержать SafeTensors и tokenizer.json.")
    dest = LIBRARY / key(repo, revision)
    LIBRARY.mkdir(exist_ok=True, parents=True)
    root = dest.with_suffix(".partial")
    root.mkdir(exist_ok=True)
    total = sum(row["size"] for row in files.values())
    done = 0
    for name, row in sorted(files.items()):
        runtime.check()
        path = root / name
        size = row["size"]
        expected = row.get("lfs", {}).get("sha256") or row["blobId"]

        def digest(expected=expected, size=size):
            return (
                hashlib.sha256()
                if len(expected) == 64
                else hashlib.sha1(f"blob {size}\0".encode())
            )

        existing = dest / name if dest.exists() else path
        if existing.is_file() and existing.stat().st_size == size:
            h = digest()
            with existing.open("rb") as stream:
                while chunk := stream.read(4 * MIB):
                    runtime.check()
                    h.update(chunk)
            if h.hexdigest() == expected:
                done += size
                runtime.write(dict(steps=done, total=total, file=name))
                continue
        if size > shutil.disk_usage(root).free:
            raise ValueError("Недостаточно места на диске")
        for attempt in range(3):
            try:
                h = digest()
                with (
                    open_url(
                        f"https://huggingface.co/{repo}/resolve/{revision}/{name}"
                    ) as response,
                    path.open("wb") as out,
                ):
                    while chunk := response.read(2 * MIB):
                        runtime.check()
                        if out.tell() + len(chunk) > size:
                            raise ValueError("Unexpected content size")
                        out.write(chunk)
                        h.update(chunk)
                        runtime.write(
                            dict(steps=done + out.tell(), total=total, file=name)
                        )
                if h.hexdigest() != expected or path.stat().st_size != size:
                    raise ValueError("Checksum mismatch: " + name)
                break
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(2)
        if dest.exists():
            path.replace(existing)
        done += size
    if dest.exists():
        root.rmdir()
        runtime.write(dict(steps=total, total=total, model=repo, revision=revision))
        return
    info = metadata(
        root, repo, revision, (data.get("cardData") or {}).get("license") or "—"
    )
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        root, local_files_only=True, trust_remote_code=False
    )
    if not tokenizer.chat_template:
        raise ValueError("Отсутствует шаблон чата")
    (root / "revision.txt").write_text(revision)
    (root / "manifest.json").write_text(json.dumps(info))
    root.rename(dest)
    runtime.write(dict(steps=total, total=total, model=repo, revision=revision))
