"""Local-only sentence embeddings. No remote inference or dynamic model code."""

import hashlib
import os
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / ".cache" / "semantic"
MODEL = "Xenova/paraphrase-multilingual-MiniLM-L12-v2"
COMMIT = "2c4055b12046f11709e9df2c122e59ffbdc2f900"
FILES = {
    "model.onnx": "66fc00f5f29afcaff34092e1bdd20008ca3918265a82fb9695a551e510cc4ebc",
    "tokenizer.json": "b60b6b43406a48bf3638526314f3d232d97058bc93472ff2de930d43686fa441",
}
THREADS = min(6, os.cpu_count() or 1)


def verified(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest() == FILES[path.name]


@lru_cache(maxsize=1)
def engine():
    import onnxruntime as ort
    from tokenizers import Tokenizer

    for name in FILES:
        if not verified(ROOT / name):
            raise ValueError("Повреждены файлы MiniLM.")
    tok = Tokenizer.from_file(str(ROOT / "tokenizer.json"))
    tok.enable_truncation(max_length=128)
    tok.enable_padding(pad_id=1, pad_token="<pad>")
    options = ort.SessionOptions()
    options.intra_op_num_threads = THREADS
    options.inter_op_num_threads = 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    model = ort.InferenceSession(
        str(ROOT / "model.onnx"),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    return tok, model


def encode_texts(texts):
    import numpy as np

    tok, model = engine()
    out = np.empty((len(texts), 384), dtype=np.float32)
    for i in range(0, len(texts), 48):
        batch = tok.encode_batch(texts[i : i + 48])
        ids = np.asarray([v.ids for v in batch], dtype=np.int64)
        mask = np.asarray([v.attention_mask for v in batch], dtype=np.int64)
        feed = {
            "input_ids": ids,
            "attention_mask": mask,
            "token_type_ids": np.zeros_like(ids),
        }
        tokens = model.run(None, {v.name: feed[v.name] for v in model.get_inputs()})[0]
        vec = (tokens * mask.astype("float32")[:, :, None]).sum(axis=1)
        out[i : i + len(batch)] = vec / np.maximum(
            np.linalg.norm(vec, axis=1, keepdims=True), 1e-9
        )
    return out


def index_for(matrix):
    import faiss

    faiss.omp_set_num_threads(THREADS)
    idx = faiss.IndexHNSWFlat(384, 16, faiss.METRIC_INNER_PRODUCT)
    idx.hnsw.efConstruction = 64
    idx.hnsw.efSearch = 64
    idx.add(matrix)
    return idx
