"""Shared faster-whisper model + a single background inference worker.

All channels submit jobs to one priority queue. Finals are prioritized over
partials, and stale partials (superseded by a newer partial/final for the
same channel before they were processed) are silently dropped so a slow
GPU can't build up backlog latency during multi-channel chatter.
"""
from __future__ import annotations

import dataclasses
import itertools
import logging
import queue
import threading
import time
from typing import Callable, Optional

import numpy as np

from .config import WhisperConfig
from . import cuda_env

log = logging.getLogger(__name__)

PARTIAL_PRIORITY = 1
FINAL_PRIORITY = 0  # lower value = processed first


@dataclasses.dataclass(order=True)
class _Job:
    priority: int
    seq: int
    label: str = dataclasses.field(compare=False)
    audio: np.ndarray = dataclasses.field(compare=False)
    kind: str = dataclasses.field(compare=False)  # "partial" | "final"


ResultCallback = Callable[[str, str, str], None]  # (label, kind, text) -> None


class Transcriber:
    def __init__(self, config: WhisperConfig, on_result: ResultCallback):
        self.config = config
        self.on_result = on_result
        self._queue: "queue.PriorityQueue[_Job]" = queue.PriorityQueue()
        self._seq = itertools.count()
        self._latest_seq: dict[tuple[str, str], int] = {}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._model = None
        self.active_device = "unknown"

    def load(self) -> None:
        cuda_env.add_nvidia_dll_dirs()
        from faster_whisper import WhisperModel

        device = self.config.device
        compute_type = self.config.compute_type
        try:
            log.info(
                "Loading Whisper model %r (device=%s, compute_type=%s)...",
                self.config.model_size,
                device,
                compute_type,
            )
            self._model = WhisperModel(
                self.config.model_size,
                device=device,
                compute_type=compute_type,
                local_files_only=self.config.local_files_only,
            )
            self.active_device = device
        except Exception:
            if device == "cpu":
                raise
            log.exception(
                "Failed to load Whisper model on device=%s; falling back to CPU "
                "(compute_type=%s). See README troubleshooting for CUDA/cuDNN setup.",
                device,
                self.config.cpu_fallback_compute_type,
            )
            self._model = WhisperModel(
                self.config.model_size,
                device="cpu",
                compute_type=self.config.cpu_fallback_compute_type,
                local_files_only=self.config.local_files_only,
            )
            self.active_device = "cpu"
        log.info("Whisper model ready on %s", self.active_device)

    def start(self) -> None:
        assert self._model is not None, "call load() before start()"
        self._thread = threading.Thread(target=self._run, name="transcriber", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._queue.put(_Job(priority=-999, seq=next(self._seq), label="", audio=np.zeros(1, dtype=np.float32), kind="_stop"))
        if self._thread:
            self._thread.join(timeout=5)

    def submit(self, label: str, audio: np.ndarray, kind: str) -> None:
        priority = FINAL_PRIORITY if kind == "final" else PARTIAL_PRIORITY
        seq = next(self._seq)
        key = (label, kind)
        with self._lock:
            self._latest_seq[key] = seq
        self._queue.put(_Job(priority=priority, seq=seq, label=label, audio=audio, kind=kind))

    def _is_stale(self, job: _Job) -> bool:
        with self._lock:
            return self._latest_seq.get((job.label, job.kind), job.seq) != job.seq

    def _run(self) -> None:
        while not self._stop.is_set():
            job = self._queue.get()
            if job.kind == "_stop":
                break
            if self._is_stale(job):
                continue
            try:
                text = self._transcribe(job)
            except Exception:
                log.exception("Transcription failed for channel=%s kind=%s", job.label, job.kind)
                continue
            if text:
                self.on_result(job.label, job.kind, text)

    def _transcribe(self, job: _Job) -> str:
        beam_size = (
            self.config.final_beam_size if job.kind == "final" else self.config.partial_beam_size
        )
        t0 = time.monotonic()
        segments, _info = self._model.transcribe(
            job.audio,
            language=self.config.language,
            beam_size=beam_size,
            condition_on_previous_text=False,
            without_timestamps=True,
            word_timestamps=False,
        )
        text = "".join(seg.text for seg in segments).strip()
        dt = time.monotonic() - t0
        log.debug(
            "transcribe ch=%s kind=%s dur=%.2fs infer=%.2fs -> %r",
            job.label,
            job.kind,
            len(job.audio) / 16000.0,
            dt,
            text,
        )
        return text
