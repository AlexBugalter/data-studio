"""Merge a trusted Data Studio PEFT directory and export a standalone GGUF."""

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("adapter", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--base", type=Path)
    parser.add_argument(
        "--converter",
        type=Path,
        default=Path.home() / ".unsloth/llama.cpp/convert_hf_to_gguf.py",
    )
    args = parser.parse_args()
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    report = json.loads((args.adapter / "report.json").read_text(encoding="utf8"))
    cfg = report["config"]
    if (
        hashlib.sha256(
            (args.adapter / "adapter_model.safetensors").read_bytes()
        ).hexdigest()
        != report["adapter_sha256"]
    ):
        parser.error("Unexpected adapter checksum")
    if (
        args.base
        and (args.base / "revision.txt").read_text().strip() != cfg["revision"]
    ):
        parser.error("Wrong base revision")
    if args.output.exists() or not args.converter.is_file():
        parser.error("Choose a new output file and an existing llama.cpp converter")
    source = args.base or cfg["model"]
    model = AutoModelForCausalLM.from_pretrained(
        source, revision=cfg["revision"], dtype=torch.float32, use_safetensors=True
    )
    merged = PeftModel.from_pretrained(model, args.adapter).merge_and_unload(
        safe_merge=True
    )
    with tempfile.TemporaryDirectory(dir=args.output.parent) as folder:
        merged.half().save_pretrained(folder, safe_serialization=True)
        AutoTokenizer.from_pretrained(source, revision=cfg["revision"]).save_pretrained(
            folder
        )
        out = Path(folder) / "result.gguf"
        subprocess.run(
            [
                sys.executable,
                str(args.converter),
                folder,
                "--outfile",
                str(out),
                "--outtype",
                "f16",
            ],
            check=True,
        )
        with out.open("rb") as f:
            if f.read(4) != b"GGUF":
                raise ValueError("Invalid GGUF")
        out.rename(args.output)


if __name__ == "__main__":
    main()
