"""Process-local discovery of the native Windows CUDA runtime for CTranslate2."""

import ctypes
import importlib.util
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from threading import Lock


REQUIRED_DLLS = ("cublasLt64_12.dll", "cublas64_12.dll", "cudnn64_9.dll",
                 "cudnn_ops64_9.dll", "cudnn_cnn64_9.dll", "cudnn_graph64_9.dll")


@dataclass(frozen=True)
class NativeRuntime:
    status: str
    torch_lib_discovered: bool = False
    directory_registered: bool = False
    path_added: bool = False
    loaded: tuple[str, ...] = ()
    problems: tuple[tuple[str, str, int | None], ...] = ()

    @property
    def usable(self):
        return self.status in ("ready", "platform_default")

    def report(self):
        return asdict(self)


_lock = Lock()
_directory_handles = {}
_library_handles = {}
_result = None


def windows():
    return sys.platform == "win32"


def torch_library_directory():
    try:
        spec = importlib.util.find_spec("torch")
    except (ImportError, ValueError):
        return None
    for location in (spec.submodule_search_locations or ()) if spec else ():
        directory = Path(location) / "lib"
        if directory.is_dir():
            return directory.resolve()
    return None


def initialize_native_runtime(device="auto"):
    """Register before importing CTranslate2. Keep native handles for process lifetime."""
    if device == "cpu":
        return NativeRuntime("cpu_skipped")
    if not windows():
        return NativeRuntime("platform_default")

    global _result
    with _lock:
        if _result is not None and _result.usable:
            return _result
        directory = torch_library_directory()
        registered = added = False
        problems = []
        if directory is not None:
            key = os.path.normcase(str(directory))
            try:
                if key not in _directory_handles:
                    _directory_handles[key] = os.add_dll_directory(str(directory))
                registered = True
                path = os.environ.get("PATH", "")
                paths = {os.path.normcase(os.path.normpath(item.strip('"')))
                         for item in path.split(os.pathsep) if item}
                if key not in paths:
                    os.environ["PATH"] = os.pathsep.join(item for item in (str(directory), path) if item)
                    added = True
            except OSError as error:
                problems.append(("torch/lib", "directory_registration_failed", getattr(error, "winerror", None)))

        loaded = []
        for name in REQUIRED_DLLS:
            candidate = directory / name if directory else None
            target = str(candidate) if candidate and candidate.is_file() else name
            try:
                if target not in _library_handles:
                    _library_handles[target] = ctypes.WinDLL(target)
                loaded.append(name)
            except OSError as error:
                code = getattr(error, "winerror", None)
                if code in (127, 193, 216):
                    kind = "incompatible_library"
                elif candidate and candidate.is_file():
                    kind = "dependency_missing_or_unloadable"
                else:
                    kind = "missing_or_unloadable_library"
                problems.append((name, kind, code))
        _result = NativeRuntime("blocked" if problems else "ready", directory is not None,
                                registered, added, tuple(loaded), tuple(problems))
        return _result
