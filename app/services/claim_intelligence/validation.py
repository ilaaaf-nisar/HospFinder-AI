"""Signature and declared-format agreement with bounded child-process validation."""
import os
from pathlib import Path
import subprocess
import sys

MAX_UPLOAD_BYTES = 8 * 1024 * 1024
KINDS = {
    "application/pdf": ("PDF", {".pdf"}, b"%PDF-"),
    "image/png": ("PNG", {".png"}, b"\x89PNG\r\n\x1a\n"),
    "image/jpeg": ("JPEG", {".jpg", ".jpeg"}, b"\xff\xd8\xff"),
}


class IntakeError(RuntimeError):
    def __init__(self, code):
        super().__init__(code)
        self.code = code


def validate_file(contents, metadata, *, limit=MAX_UPLOAD_BYTES):
    if not contents:
        raise IntakeError("empty_upload")
    if len(contents) > limit:
        raise IntakeError("upload_too_large")
    kind, extensions, magic = KINDS[metadata.mime]
    extension = Path(metadata.filename).suffix.lower()
    if extension not in extensions or not contents.startswith(magic):
        raise IntakeError("file_type_mismatch")
    worker = Path(__file__).with_name("inspect_file.py")
    child_env = {name: os.environ[name] for name in ("SystemRoot", "WINDIR", "TEMP", "TMP", "LANG")
                 if name in os.environ}
    try:
        result = subprocess.run([sys.executable, "-I", str(worker), kind, str(limit)],
                                input=contents, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                env=child_env, timeout=8, check=False,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.TimeoutExpired):
        raise IntakeError("inspection_failed") from None
    if result.returncode != 0 or not result.stdout.strip().isdigit():
        raise IntakeError("invalid_document")
    return extension, int(result.stdout)
