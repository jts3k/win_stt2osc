"""Per-channel pipeline: resample -> streaming VAD -> segment -> transcribe.

Each configured audio channel gets its own thread, its own Silero VAD model
instance (VAD hidden state lives on the model object, so instances must not
be shared across concurrently-running channels), and its own segment buffer.
Audio arrives from the sounddevice callback thread via a plain queue.
"""
from __future__ import annotations

import logging
import queue
import threading
import time
from collections import deque
from typing import Optional

import numpy as np
from scipy.signal import resample_poly

from .config import DiagnosticsConfig, SegmentationConfig, VadConfig
from .transcriber import Transcriber

log = logging.getLogger(__name__)

_VAD_SR = 16000
_FRAME_SAMPLES = 512  # required chunk size for Silero VAD at 16kHz
_STOP = object()
_METER_WIDTH = 40
_METER_FLOOR_DB = -60.0


def _dbfs(value: float) -> float:
    if value <= 0.0:
        return _METER_FLOOR_DB
    import math

    return max(_METER_FLOOR_DB, 20.0 * math.log10(value))


def _meter_bar(peak_db: float) -> str:
    frac = max(0.0, min(1.0, (peak_db - _METER_FLOOR_DB) / -_METER_FLOOR_DB))
    filled = int(round(frac * _METER_WIDTH))
    return "#" * filled + "-" * (_METER_WIDTH - filled)


class ChannelPipeline:
    def __init__(
        self,
        label: str,
        device_samplerate: int,
        vad_cfg: VadConfig,
        seg_cfg: SegmentationConfig,
        transcriber: Transcriber,
        diagnostics_cfg: DiagnosticsConfig | None = None,
    ):
        self.label = label
        self.device_samplerate = device_samplerate
        self.vad_cfg = vad_cfg
        self.seg_cfg = seg_cfg
        self.transcriber = transcriber
        self.diagnostics_cfg = diagnostics_cfg or DiagnosticsConfig(
            level_meter=False, level_meter_interval_sec=0.5
        )
        self._queue: "queue.Queue" = queue.Queue()
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name=f"channel-{self.label}", daemon=True)
        self._thread.start()

    def push(self, block: np.ndarray) -> None:
        """Called from the audio callback thread. Must be fast."""
        self._queue.put(block)

    def stop(self) -> None:
        self._stop.set()
        self._queue.put(_STOP)
        if self._thread:
            self._thread.join(timeout=5)

    # -- worker thread --------------------------------------------------

    def _run(self) -> None:
        from silero_vad import VADIterator, load_silero_vad

        log.info("Channel %s: loading VAD model", self.label)
        vad_model = load_silero_vad(onnx=True)
        vad_iterator = VADIterator(
            vad_model,
            threshold=self.vad_cfg.threshold,
            sampling_rate=_VAD_SR,
            min_silence_duration_ms=self.vad_cfg.min_silence_duration_ms,
        )

        pre_roll_frames = max(1, (self.vad_cfg.pre_roll_ms * _VAD_SR // 1000) // _FRAME_SAMPLES + 1)
        pre_roll: deque[np.ndarray] = deque(maxlen=pre_roll_frames)

        leftover = np.zeros(0, dtype=np.float32)
        segment_chunks: list[np.ndarray] = []
        in_speech = False
        segment_start = 0.0
        last_partial = 0.0

        up = _VAD_SR
        down = self.device_samplerate

        meter_peak = 0.0
        meter_sumsq = 0.0
        meter_count = 0
        meter_last_emit = time.monotonic()

        log.info("Channel %s: ready", self.label)

        while True:
            item = self._queue.get()
            if item is _STOP:
                break

            block = item

            if self.diagnostics_cfg.level_meter:
                if block.size:
                    meter_peak = max(meter_peak, float(np.max(np.abs(block))))
                    meter_sumsq += float(np.sum(block.astype(np.float64) ** 2))
                    meter_count += block.size
                now = time.monotonic()
                if now - meter_last_emit >= self.diagnostics_cfg.level_meter_interval_sec:
                    rms = (meter_sumsq / meter_count) ** 0.5 if meter_count else 0.0
                    peak_db = _dbfs(meter_peak)
                    rms_db = _dbfs(rms)
                    print(
                        f"[{self.label}] level: peak={peak_db:6.1f} dBFS  rms={rms_db:6.1f} dBFS  "
                        f"[{_meter_bar(peak_db)}]",
                        flush=True,
                    )
                    meter_peak = 0.0
                    meter_sumsq = 0.0
                    meter_count = 0
                    meter_last_emit = now

            if down != up:
                resampled = resample_poly(block, up, down).astype(np.float32)
            else:
                resampled = block.astype(np.float32)

            buf = np.concatenate([leftover, resampled])
            n_frames = len(buf) // _FRAME_SAMPLES
            usable = n_frames * _FRAME_SAMPLES
            leftover = buf[usable:].copy()

            for i in range(n_frames):
                frame = buf[i * _FRAME_SAMPLES : (i + 1) * _FRAME_SAMPLES]
                pre_roll.append(frame)

                try:
                    vad_res = vad_iterator(frame, return_seconds=False)
                except Exception:
                    log.exception("Channel %s: VAD error", self.label)
                    vad_res = None

                started_now = bool(vad_res) and "start" in vad_res
                ended_now = bool(vad_res) and "end" in vad_res

                if started_now and not in_speech:
                    in_speech = True
                    segment_chunks = list(pre_roll)
                    segment_start = time.monotonic()
                    last_partial = segment_start
                elif in_speech:
                    segment_chunks.append(frame)

                if in_speech and ended_now:
                    self._emit(segment_chunks, "final")
                    in_speech = False
                    segment_chunks = []
                    continue

                if in_speech:
                    now = time.monotonic()
                    if now - segment_start >= self.seg_cfg.max_segment_sec:
                        self._emit(segment_chunks, "final")
                        segment_chunks = []
                        segment_start = now
                        last_partial = now
                    elif now - last_partial >= self.seg_cfg.partial_interval_sec:
                        self._emit(segment_chunks, "partial")
                        last_partial = now

        log.info("Channel %s: stopped", self.label)

    def _emit(self, chunks: list[np.ndarray], kind: str) -> None:
        if not chunks:
            return
        audio = np.concatenate(chunks)
        duration_ms = len(audio) / _VAD_SR * 1000
        if kind == "final" and duration_ms < self.vad_cfg.min_speech_duration_ms:
            log.debug("Channel %s: dropping short final segment (%.0fms)", self.label, duration_ms)
            return
        self.transcriber.submit(self.label, audio.copy(), kind)
