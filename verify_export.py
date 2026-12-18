"""Verify the synthetic 35-row training export independently of the Django DB."""

import hashlib
import json
from pathlib import Path

import jsonlines

ROOT = Path(__file__).parent


def verify():
    package = ROOT / "evidence" / "stage4"
    manifest = json.loads((package / "manifest.json").read_text(encoding="utf8"))
    payload = (package / "sft.jsonl").read_bytes()
    assert hashlib.sha256(payload).hexdigest() == manifest["sha256"]
    inputs = {
        hashlib.sha256(path.read_bytes()).hexdigest(): path.stem
        for path in (ROOT / "samples").glob("*.jsonl")
    }
    with jsonlines.open(package / "sft.jsonl") as reader:
        rows = list(reader)
    assert len(rows) == len(manifest["rows"]) == 35
    seen = set()
    for i, (row, ref) in enumerate(zip(rows, manifest["rows"], strict=True), 1):
        assert ref["line"] == i
        source = inputs[ref["input_sha256"]]
        line = ref["input_line"]
        seen.add((source, line))
        assert ref["version"] == (2 if 41 <= line <= 44 else 1)
        assert set(row) == {"messages"}
        roles = [msg["role"] for msg in row["messages"]]
        if roles[0] == "system":
            roles.pop(0)
        assert roles and roles == ["user", "assistant"] * (len(roles) // 2)
    expected = set(range(1, 26)) | set(range(31, 36)) | set(range(41, 45))
    assert seen == {("main", n) for n in expected} | {("revoke", 1)}
    for value in json.loads((ROOT / "samples/sentinels.json").read_text(encoding="utf8")):
        assert value not in payload.decode()
    print("Verified", len(rows), "rows", manifest["sha256"])


if __name__ == "__main__":
    verify()
