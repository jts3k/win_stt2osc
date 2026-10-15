"""Make pip-installed CUDA/cuDNN DLLs discoverable on Windows.

faster-whisper's GPU backend (ctranslate2) needs cuBLAS/cuDNN shared
libraries at runtime. When the `nvidia-cublas-cu12` / `nvidia-cudnn-cu12`
pip packages are installed (see requirements.txt) their DLLs live inside
site-packages rather than on PATH, so CUDA loading fails with an opaque
error unless we point Windows at them explicitly. This must run before
`faster_whisper` / `ctranslate2` is imported.
"""
from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

log = logging.getLogger(__name__)


def add_nvidia_dll_dirs() -> None:
    if sys.platform != "win32":
        return

    try:
        import importlib.util

        candidates = []
        for pkg in ("nvidia.cublas.bin", "nvidia.cudnn.bin"):
            spec = importlib.util.find_spec(pkg)
            if spec and spec.submodule_search_locations:
                candidates.extend(spec.submodule_search_locations)

        # Fallback: locate via the parent packages' __init__ location.
        if not candidates:
            for pkg in ("nvidia.cublas", "nvidia.cudnn"):
                spec = importlib.util.find_spec(pkg)
                if spec and spec.submodule_search_locations:
                    for loc in spec.submodule_search_locations:
                        bin_dir = Path(loc) / "bin"
                        if bin_dir.is_dir():
                            candidates.append(str(bin_dir))

        added = []
        for d in candidates:
            d = str(d)
            if os.path.isdir(d):
                try:
                    os.add_dll_directory(d)  # type: ignore[attr-defined]
                    added.append(d)
                except (AttributeError, OSError):
                    pass

        if added:
            log.debug("Added CUDA DLL directories: %s", added)
    except Exception as exc:  # pragma: no cover - best-effort helper
        log.debug("Could not add NVIDIA DLL directories: %s", exc)
