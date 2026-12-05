"""Private, test-only local storage using opaque keys and no-overwrite publication."""
from contextlib import contextmanager
from base64 import b64encode
from dataclasses import dataclass
from hashlib import sha256
import os
from pathlib import Path
import stat
import subprocess
from threading import RLock
from time import time
from uuid import UUID, uuid4

from app.services.claim_intelligence.validation import IntakeError, MAX_UPLOAD_BYTES


@dataclass(frozen=True)
class BlobKey:
    tenant: UUID
    claim: UUID
    document: UUID

    def __post_init__(self):
        if not all(isinstance(v, UUID) for v in (self.tenant, self.claim, self.document)):
            raise ValueError("Invalid opaque document key.")


@dataclass(frozen=True)
class Staged:
    id: UUID
    digest: str
    size: int


def _inspect(path):
    info = path.lstat()
    if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
        raise IntakeError("unsafe_storage")
    return info


def _private_windows_root(root):
    # Use SIDs so the check works independently of the Windows display language.
    script = """
$ErrorActionPreference = 'Stop'
$acl = Get-Acl -LiteralPath $env:CLAIMS_STORAGE_CHECK_ROOT
$me = [Security.Principal.WindowsIdentity]::GetCurrent().User.Value
$allowed = @($me, 'S-1-5-18', 'S-1-5-32-544')
$rules = $acl.GetAccessRules($true, $true, [Security.Principal.SecurityIdentifier])
if (!$acl.AreAccessRulesProtected -or $acl.GetOwner([Security.Principal.SecurityIdentifier]).Value -ne $me) { exit 1 }
foreach ($rule in $rules) {
    if ($rule.AccessControlType -eq 'Allow' -and $rule.IdentityReference.Value -notin $allowed) { exit 1 }
}
if (!($rules | Where-Object { $_.AccessControlType -eq 'Allow' -and $_.IdentityReference.Value -eq $me })) { exit 1 }
"""
    encoded = b64encode(script.encode("utf-16-le")).decode("ascii")
    env = {name: os.environ[name] for name in ("SystemRoot", "WINDIR", "TEMP", "TMP") if name in os.environ}
    env["CLAIMS_STORAGE_CHECK_ROOT"] = str(root)
    executable = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    try:
        result = subprocess.run([str(executable), "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env,
                                timeout=8, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.TimeoutExpired):
        raise IntakeError("unsafe_storage") from None
    if result.returncode:
        raise IntakeError("unsafe_storage")


class LocalClaimStorage:
    def __init__(self, root, *, test_only=False, quota_bytes=64 * 1024 * 1024, file_limit=MAX_UPLOAD_BYTES):
        root = Path(root)
        if not test_only or not root.is_absolute() or ".." in root.parts or root == root.parent:
            raise ValueError("Local storage requires an isolated test root.")
        workspace = Path(__file__).resolve().parents[3]
        if root.is_relative_to(workspace) and not any(
            root.is_relative_to(workspace / p) for p in ("artifacts", "data/uploads")
        ):
            raise ValueError("Storage within the repository must be below an ignored root.")
        if not 0 < file_limit <= MAX_UPLOAD_BYTES or not file_limit <= quota_bytes:
            raise ValueError("Invalid local storage limits.")
        self.root, self.quota, self.file_limit = root, quota_bytes, file_limit
        self._lock = RLock()
        self._active = set()
        if not stat.S_ISDIR(_inspect(root).st_mode):
            raise IntakeError("unsafe_storage")
        if os.name == "nt":
            _private_windows_root(root)
        elif root.stat().st_mode & 0o077 or root.stat().st_uid != os.getuid():
            raise IntakeError("unsafe_storage")
        for ancestor in root.parents:
            if not stat.S_ISDIR(_inspect(ancestor).st_mode):
                raise IntakeError("unsafe_storage")
        self._directory(root / "quarantine")
        self._directory(root / "objects")

    @staticmethod
    def _directory(path):
        path.mkdir(mode=0o700, exist_ok=True)
        if not stat.S_ISDIR(_inspect(path).st_mode):
            raise IntakeError("unsafe_storage")
        return path

    def _stage_path(self, identifier):
        if not stat.S_ISDIR(_inspect(self.root).st_mode):
            raise IntakeError("unsafe_storage")
        return self._directory(self.root / "quarantine") / identifier.hex

    def _blob_path(self, key, *, create=False):
        if not stat.S_ISDIR(_inspect(self.root).st_mode):
            raise IntakeError("unsafe_storage")
        path = self.root / "objects"
        for component in ("", key.tenant.hex, key.claim.hex):
            path = path / component
            if create:
                self._directory(path)
            elif not stat.S_ISDIR(_inspect(path).st_mode):
                raise IntakeError("unsafe_storage")
        return path / key.document.hex

    def _used(self, path):
        total = 0
        for child in path.iterdir():
            details = _inspect(child)
            if stat.S_ISDIR(details.st_mode):
                total += self._used(child)
            elif stat.S_ISREG(details.st_mode):
                total += details.st_size
            else:
                raise IntakeError("unsafe_storage")
        return total

    @contextmanager
    def stage(self, contents):
        if not contents:
            raise IntakeError("empty_upload")
        if len(contents) > self.file_limit:
            raise IntakeError("upload_too_large")
        identifier = uuid4()
        path = self._stage_path(identifier)
        created = False
        try:
            with self._lock:
                if self._used(self.root) + len(contents) > self.quota:
                    raise IntakeError("storage_quota")
                fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o600)
                created = True
                self._active.add(identifier.hex)
                with os.fdopen(fd, "wb") as stream:
                    if stream.write(contents) != len(contents):
                        raise IntakeError("storage_unavailable")
                    stream.flush()
                    os.fsync(stream.fileno())
            yield Staged(identifier, sha256(contents).hexdigest(), len(contents))
        finally:
            if created:
                with self._lock:
                    path.unlink(missing_ok=True)
                    self._active.discard(identifier.hex)

    def publish(self, staged, key):
        with self._lock:
            source = self._stage_path(staged.id)
            target = self._blob_path(key, create=True)
            if not stat.S_ISREG(_inspect(source).st_mode):
                raise IntakeError("unsafe_storage")
            try:
                os.link(source, target, follow_symlinks=False)
            except FileExistsError:
                # Retry may encounter bytes placed before a crash. Never overwrite them.
                pass
            except OSError:
                raise IntakeError("storage_unavailable") from None
            if not self.verify(key, staged.digest, staged.size):
                raise IntakeError("integrity_failed")

    def read(self, key):
        path = self._blob_path(key)
        details = _inspect(path)
        if not stat.S_ISREG(details.st_mode) or details.st_size > self.file_limit:
            raise IntakeError("unsafe_storage")
        with path.open("rb") as stream:
            return stream.read(self.file_limit + 1)

    def verify(self, key, digest, size):
        try:
            data = self.read(key)
        except FileNotFoundError:
            return False
        return size == len(data) and sha256(data).hexdigest() == digest

    def delete(self, key):
        # Service or operator must authorize the key and retention decision.
        with self._lock:
            path = self._blob_path(key)
            if not stat.S_ISREG(_inspect(path).st_mode):
                raise IntakeError("unsafe_storage")
            path.unlink()

    def reap_quarantine(self, *, older_than_seconds=3600):
        if older_than_seconds < 3600:
            raise ValueError("Quarantine grace must be at least one hour.")
        count = 0
        cutoff = time() - older_than_seconds
        with self._lock:
            for item in self._directory(self.root / "quarantine").iterdir():
                info = _inspect(item)
                if len(item.name) == 32 and all(c in "0123456789abcdef" for c in item.name) and (
                    stat.S_ISREG(info.st_mode) and info.st_mtime < cutoff and item.name not in self._active
                ):
                    item.unlink()
                    count += 1
        return count
