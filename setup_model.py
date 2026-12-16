"""Fetch pinned public model weights, checking both files before use."""

import shutil
from urllib.request import urlopen

from studio.vectors import COMMIT, FILES, MODEL, ROOT, verified


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    for name, expected in FILES.items():
        dest = ROOT / name
        if dest.is_file() and verified(dest):
            continue
        remote = "onnx/model_quantized.onnx" if name == "model.onnx" else name
        temp = dest.with_suffix(".part")
        with (
            urlopen(
                f"https://huggingface.co/{MODEL}/resolve/{COMMIT}/{remote}", timeout=240
            ) as response,
            temp.open("wb") as out,
        ):
            shutil.copyfileobj(response, out)
        import hashlib

        with temp.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise RuntimeError("Invalid model checksum")
        temp.replace(dest)


if __name__ == "__main__":
    main()
