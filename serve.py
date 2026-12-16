"""Run the local web server with a supervised, separate queue worker."""

import subprocess
import sys
import time


def start(*args):
    return subprocess.Popen([sys.executable, "manage.py", *args])


def main():
    server = start("runserver", "127.0.0.1:8765", "--noreload")
    worker = None
    try:
        while server.poll() is None:
            if worker is None or worker.poll() is not None:
                worker = start("worker")
            time.sleep(2)
    except KeyboardInterrupt:
        pass
    finally:
        for child in (server, worker):
            if child and child.poll() is None:
                child.terminate()
                child.wait()
    return server.returncode


if __name__ == "__main__":
    sys.exit(main())
