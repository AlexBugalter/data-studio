"""Standalone WASI worker. No Django, database connections or native Python fallback."""

import hashlib
import json
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import wasmtime as wasm

ARCHIVE = Path(__file__).resolve().parents[1] / ".cache/python-wasi.zip"
SHA = "b8a63559c56760bbdc310dedb74fd69d10bcbafae26b705bea0ad353ad256888"
URL = "https://github.com/brettcannon/cpython-wasi-build/releases/download/v3.15.2/python-3.15.2-wasi_sdk-33.zip"
LIMIT = 96 * 1024**2
FUEL = 3_000_000_000
HARNESS = """
import sys
def run():
    source,setup,test=sys.argv[1:]
    scope={'__name__':'__main__'}
    phase='setup'
    try:
        for phase,script in [('solution',source),('setup',setup),('test',test)]:
            exec(compile(script,phase,'exec'),scope)
    except BaseException as exc:
        line=0
        tb=exc.__traceback__
        while tb:
            if tb.tb_frame.f_code.co_filename in ('solution','test','setup'):
                phase=tb.tb_frame.f_code.co_filename
                line=tb.tb_lineno
            tb=tb.tb_next
        if isinstance(exc,SyntaxError):line=exc.lineno or 0
        return phase,type(exc).__name__,line
    return 'passed','OK',0
print('STUDIO_RESULT',*run(),file=sys.stderr)
"""


def verify(path):
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError("Invalid WASI package")


class Runtime:
    def __init__(self, root):
        verify(ARCHIVE)
        self.lib = Path(root) / "lib"
        with zipfile.ZipFile(ARCHIVE) as z:
            z.extractall(root)
        config = wasm.Config()
        config.consume_fuel = True
        config.cranelift_opt_level = "none"
        self.engine = wasm.Engine(config)
        self.module = wasm.Module.from_file(
            self.engine, str(Path(root) / "python.wasm")
        )
        self.linker = wasm.Linker(self.engine)
        self.linker.define_wasi()

    def test(self, code, setup, test):
        output = bytearray()

        def collect(chunk):
            if len(output) < 4096:
                output.extend(chunk[: 4096 - len(output)])
            return len(chunk)

        wasi = wasm.WasiConfig()
        wasi.preopen_dir(str(self.lib), "/lib", fs_mutable=False)
        wasi.argv = ["python", "-B", "-S", "-c", HARNESS, code, setup, test]
        wasi.env = [("PYTHONHOME", "/"), ("PYTHONHASHSEED", "1"), ("PYTHONUTF8", "1")]
        wasi.stderr_custom = collect
        with wasm.Store(self.engine) as store:
            store.set_limits(memory_size=LIMIT, instances=1, memories=1)
            store.set_fuel(FUEL)
            store.set_wasi(wasi)
            try:
                instance = self.linker.instantiate(store, self.module)
                instance.exports(store)["_start"](store)
            except wasm.ExitTrap as exc:
                if exc.code:
                    return ["runtime", "Exit", 0]
            except wasm.Trap as exc:
                return [
                    "limit",
                    "Fuel" if exc.trap_code == wasm.TrapCode.OUT_OF_FUEL else "Trap",
                    0,
                ]
        lines = [
            x.split()
            for x in output.decode("utf8", "replace").splitlines()
            if x.startswith("STUDIO_RESULT ")
        ]
        if len(lines) != 1 or len(lines[0]) != 4:
            return ["runtime", "NoResult", 0]
        _, phase, error, line = lines[0]
        if (
            phase not in ("passed", "test", "solution", "setup")
            or not line.isdecimal()
            or len(line) > 8
        ):
            return ["runtime", "BadResult", 0]
        return [phase, error[:60], int(line)]


def main():
    with tempfile.TemporaryDirectory() as tmp:
        runtime = Runtime(tmp)
        if runtime.test("x=2", "", "assert x==2") != [
            "passed",
            "OK",
            0,
        ] or runtime.test("", "", "assert False") != ["test", "AssertionError", 1]:
            raise RuntimeError("WASI self-test failed")
        for case in json.load(sys.stdin):
            start = time.monotonic()
            results = []
            for test in case["tests"]:
                outcome = runtime.test(case["code"], case["setup"], test)
                results.append(outcome)
                if case.get("fail_fast") and outcome[0] != "passed":
                    break
            print(
                json.dumps(
                    dict(results=results, ms=round((time.monotonic() - start) * 1000))
                ),
                flush=True,
            )


if __name__ == "__main__":
    if sys.argv[1:] == ["--install"]:
        import urllib.request

        ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ARCHIVE.parent) as folder:
            target = Path(folder) / "runtime.zip"
            with urllib.request.urlopen(URL, timeout=60) as response:
                target.write_bytes(response.read(16 * 1024**2))
            verify(target)
            target.replace(ARCHIVE)
        print("CPython WASI verified")
    else:
        main()
