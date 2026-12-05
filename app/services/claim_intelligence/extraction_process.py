"""Bounded subprocess I/O for local parsers; this is not a security sandbox."""
import os
from pathlib import Path
import signal
import subprocess
from threading import Thread


class ExtractionError(RuntimeError):
    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


def _stop(process, tree):
    if process.poll() is not None:
        return
    if tree:
        if os.name == "nt":
            taskkill = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32/taskkill.exe"
            try:
                subprocess.run([str(taskkill), "/PID", str(process.pid), "/T", "/F"], timeout=3,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            except (OSError, subprocess.TimeoutExpired):
                pass
        else:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    if process.poll() is None:
        process.kill()


def bounded_process(command, payload, *, cwd, timeout, output_limit, tree=False):
    env = {key: os.environ[key] for key in ("SystemRoot", "WINDIR", "LANG") if key in os.environ}
    env.update(TEMP=str(cwd), TMP=str(cwd), TMPDIR=str(cwd))
    # Keep native numerical runtimes from multiplying CPU work per request.
    env.update(OMP_THREAD_LIMIT="1", OMP_NUM_THREADS="1")
    try:
        process = subprocess.Popen(command, cwd=cwd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                   stderr=subprocess.DEVNULL, start_new_session=tree and os.name != "nt",
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except OSError:
        raise ExtractionError("parser_failed") from None

    output = bytearray()

    def send():
        try:
            process.stdin.write(payload)
        except (OSError, ValueError):
            pass
        finally:
            process.stdin.close()

    def receive():
        try:
            while len(output) <= output_limit:
                chunk = process.stdout.read1(min(65536, output_limit + 1 - len(output)))
                if not chunk:
                    break
                output.extend(chunk)
        except (OSError, ValueError):
            pass

    writer, reader = Thread(target=send, daemon=True), Thread(target=receive, daemon=True)
    writer.start()
    reader.start()
    try:
        from time import monotonic
        deadline = monotonic() + timeout
        while process.poll() is None:
            if len(output) > output_limit:
                raise ExtractionError("resource_limit")
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise ExtractionError("timeout")
            try:
                process.wait(timeout=min(.05, remaining))
            except subprocess.TimeoutExpired:
                pass
        reader.join(timeout=max(0, deadline - monotonic()))
        if reader.is_alive():
            raise ExtractionError("timeout")
        if len(output) > output_limit:
            raise ExtractionError("resource_limit")
        return process.returncode, bytes(output)
    finally:
        _stop(process, tree)
        process.wait()
        writer.join(timeout=1)
        reader.join(timeout=1)
        if not reader.is_alive():
            process.stdout.close()
