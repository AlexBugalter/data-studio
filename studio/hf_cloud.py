"""Build a fixed LoRA job from the same trainer as the Colab kit."""

import inspect

from . import colab
from .colab import train_adapter


def remote_train():
    import hashlib
    import json
    import os
    import subprocess
    import sys
    import tempfile
    from pathlib import Path

    subprocess.check_call(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--disable-pip-version-check",
            "transformers==5.5.4",
            "peft==0.18.1",
            "accelerate==1.14.0",
            "huggingface_hub==1.21.0",
        ]
    )
    from huggingface_hub import HfApi, hf_hub_download

    cfg = json.loads(os.environ["STUDIO_CONFIG"])
    settings = cfg["training"]
    splits = {}
    for name in ["train", "validation"]:
        path = hf_hub_download(
            repo_id=cfg["repo"],
            filename=name + ".jsonl",
            repo_type="dataset",
            revision=cfg["commit"],
        )
        raw = Path(path).read_bytes()
        if hashlib.sha256(raw).hexdigest() != settings["sha256"][name]:
            raise ValueError("Dataset hash mismatch")
        splits[name] = [json.loads(line)["messages"] for line in raw.splitlines()]
        if not splits[name]:
            raise ValueError("Empty split")
    with tempfile.TemporaryDirectory() as root:
        dest = Path(root) / "adapter"
        report = train_adapter(settings, splits, str(dest))
        (dest / "report.json").write_text(
            json.dumps(report, ensure_ascii=False), encoding="utf8"
        )
        (dest / "README.md").write_text(cfg["card"], encoding="utf8")
        HfApi().upload_folder(
            repo_id=cfg["output"],
            folder_path=dest,
            allow_patterns=[
                "README.md",
                "adapter_config.json",
                "adapter_model.safetensors",
                "report.json",
            ],
            commit_message="Data Studio LoRA",
        )


def script():
    functions = [
        colab.encode_dialogue,
        colab.warning,
        colab.selection,
        colab.train_adapter,
        remote_train,
    ]
    return "\n\n".join(inspect.getsource(f) for f in functions) + "\nremote_train()\n"
