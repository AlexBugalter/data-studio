"""Local GGUF inference. This module never opens a dataset or project database."""

import concurrent.futures
import json
import os
import secrets
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXE = Path.home() / ".unsloth/llama.cpp/build/bin/Release/llama-server.exe"
MODELS = {
    "Qwen2.5-Math-1.5B": "Qwen2.5-Math-1.5B-Instruct-Q4_K_M.gguf",
    "Qwen3-4B": "Qwen3-4B-Q4_K_M.gguf",
    "Qwen2.5-Math-7B": "Qwen2.5-Math-7B-Instruct-Q4_K_M.gguf",
}
SYSTEM = "Solve this Python programming problem independently. Return only executable Python 3 code defining the required function, with all necessary imports. No explanation, no examples, no tests, no input/output. Use the standard library only. /no_think"
URL = "http://127.0.0.1:18963"


def weights(name):
    return ROOT / "private/math112" / MODELS[name]


def generate(
    name, prompts, system=SYSTEM, progress=None, *, literal=False, verified_path=None
):
    lib = Path.home() / ".unsloth/studio/unsloth_studio/Lib/site-packages/torch/lib"
    key = secrets.token_hex(32)

    def send(endpoint, data=None):
        req = urllib.request.Request(
            URL + endpoint,
            json.dumps(data).encode() if data else None,
            {"Content-Type": "application/json", "Authorization": "Bearer " + key},
        )
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(
            req, timeout=180
        ) as res:
            return json.load(res)

    def one(prompt):
        data = dict(
            model=name,
            temperature=0,
            seed=1729,
            max_tokens=448,
            messages=[
                dict(role="system", content=system),
                dict(role="user", content=prompt),
            ],
        )
        if literal:
            data.update(
                max_tokens=80,
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "prediction",
                        "schema": {
                            "type": "object",
                            "properties": {"value": {"type": "string"}},
                            "required": ["value"],
                            "additionalProperties": False,
                        },
                    },
                },
            )
        answer = send("/v1/chat/completions", data)
        choice = answer["choices"][0]
        return dict(
            raw=choice["message"]["content"],
            stop=choice["finish_reason"],
            tokens=answer["usage"]["completion_tokens"],
        )

    with tempfile.TemporaryDirectory() as folder:
        proc = subprocess.Popen(
            [
                str(EXE),
                "-m",
                str(verified_path if verified_path is not None else weights(name)),
                "--host",
                "127.0.0.1",
                "--port",
                "18963",
                "--no-ui",
                "--reasoning",
                "off",
                "--alias",
                name,
                "-c",
                "8192",
                "-np",
                "4",
                "-ngl",
                "17" if name.endswith("7B") else "99",
            ],
            env=dict(
                os.environ,
                PATH=str(lib) + os.pathsep + os.environ["PATH"],
                LLAMA_API_KEY=key,
            ),
            cwd=folder,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        try:
            for _ in range(100):
                if proc.poll() is not None:
                    raise RuntimeError("llama-server failed")
                try:
                    if send("/health")["status"] == "ok":
                        break
                except OSError:
                    time.sleep(1)
            else:
                raise RuntimeError("load timeout")
            out = []
            with concurrent.futures.ThreadPoolExecutor(4) as pool:
                for response in pool.map(one, prompts):
                    out.append(response)
                    if progress:
                        progress(response)
            return out
        finally:
            proc.terminate()
            proc.wait(timeout=30)
