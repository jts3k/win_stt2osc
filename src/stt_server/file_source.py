"""Looping WAV file playback as a stand-in for live audio capture (test mode).

Drop-in replacement for AudioCapture: same open()/close() interface, same
`on_frames(label, mono_float32_block)` callback, fed in realtime-paced blocks
at `audio.samplerate` / `audio.blocksize`. Everything downstream (VAD,
Whisper, OSC) runs exactly as it does with a live interface.

Two input layouts are supported:
  * one multichannel WAV: file channel 1 -> first configured channel label,
    file channel 2 -> second label, etc. (mapped by position, NOT by the
    hardware `channel` number, so an 8ch file works with channels 5-12).
  * one mono WAV per label: each file loops independently, so files can be
    different lengths. Multichannel files given here use their first channel.
"""
from __future__ import annotations

import logging
import threading
import time
from math import gcd
from pathlib import Path
from typing import Callable

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

from .config import AudioConfig, TestModeConfig

log = logging.getLogger(__name__)

FrameCallback = Callable[[str, np.ndarray], None]


def _read_wav(path: Path, target_sr: int) -> np.ndarray:
    """Return float32 audio shaped (frames, channels) at `target_sr`."""
    sr, data = wavfile.read(str(path))
    if data.ndim == 1:
        data = data[:, None]

    if data.dtype == np.uint8:
        audio = (data.astype(np.float32) - 128.0) / 128.0
    elif np.issubdtype(data.dtype, np.integer):
        # scipy returns 24-bit WAVs left-justified in int32, so this covers them too.
        audio = data.astype(np.float32) / float(-np.iinfo(data.dtype).min)
    else:
        audio = data.astype(np.float32)

    if sr != target_sr:
        g = gcd(sr, target_sr)
        audio = resample_poly(audio, target_sr // g, sr // g, axis=0).astype(np.float32)
        log.info("Resampled %s from %d Hz to %d Hz", path.name, sr, target_sr)

    return np.ascontiguousarray(audio)


class _Track:
    """One label's looping audio, with silence appended between loops so VAD
    sees end-of-speech and emits a final before the file restarts."""

    def __init__(self, label: str, audio: np.ndarray, gap_frames: int, loop: bool):
        self.label = label
        gap = np.zeros(gap_frames, dtype=np.float32)
        self.audio = np.concatenate([audio, gap]) if gap_frames else audio
        self.loop = loop
        self.pos = 0
        self.loops_done = 0

    def read(self, n: int) -> np.ndarray:
        out = np.zeros(n, dtype=np.float32)
        filled = 0
        while filled < n:
            if self.pos >= len(self.audio):
                if not self.loop:
                    break
                self.pos = 0
                self.loops_done += 1
            take = min(n - filled, len(self.audio) - self.pos)
            out[filled : filled + take] = self.audio[self.pos : self.pos + take]
            filled += take
            self.pos += take
        return out

    @property
    def finished(self) -> bool:
        return not self.loop and self.pos >= len(self.audio)


class FileAudioSource:
    def __init__(self, audio_cfg: AudioConfig, test_cfg: TestModeConfig, on_frames: FrameCallback):
        self.audio_cfg = audio_cfg
        self.test_cfg = test_cfg
        self.on_frames = on_frames
        self._tracks: list[_Track] = []
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()

    def _load_tracks(self) -> None:
        sr = self.audio_cfg.samplerate
        labels = [c.label for c in self.audio_cfg.channels]
        gap_frames = int(self.test_cfg.gap_sec * sr)
        files = self.test_cfg.files

        if len(files) == 1:
            path = files[0]
            audio = _read_wav(path, sr)
            n_file_ch = audio.shape[1]
            log.info(
                "Test mode: %s (%d ch, %.1fs) -> labels %s",
                path, n_file_ch, audio.shape[0] / sr, labels,
            )
            if n_file_ch < len(labels):
                log.warning(
                    "Test file has %d channels but %d labels are configured; "
                    "labels %s will receive silence",
                    n_file_ch, len(labels), labels[n_file_ch:],
                )
            elif n_file_ch > len(labels):
                log.warning(
                    "Test file has %d channels but only %d labels are configured; "
                    "extra file channels are ignored",
                    n_file_ch, len(labels),
                )
            for i, label in enumerate(labels):
                ch = audio[:, i] if i < n_file_ch else np.zeros(audio.shape[0], np.float32)
                self._tracks.append(_Track(label, ch, gap_frames, self.test_cfg.loop))
        else:
            if len(files) != len(labels):
                raise RuntimeError(
                    f"Test mode got {len(files)} files but {len(labels)} channel labels "
                    f"are configured; give one multichannel file or exactly one mono file per label"
                )
            for label, path in zip(labels, files):
                audio = _read_wav(path, sr)
                if audio.shape[1] > 1:
                    log.warning("%s has %d channels; using channel 1 only", path, audio.shape[1])
                log.info("Test mode: %s (%.1fs) -> %s", path, audio.shape[0] / sr, label)
                self._tracks.append(_Track(label, audio[:, 0], gap_frames, self.test_cfg.loop))

    def open(self) -> None:
        self._load_tracks()
        self._thread = threading.Thread(target=self._run, name="file-source", daemon=True)
        self._thread.start()
        log.info(
            "File playback started (TEST MODE): samplerate=%d blocksize=%d loop=%s gap=%.1fs",
            self.audio_cfg.samplerate, self.audio_cfg.blocksize, self.test_cfg.loop, self.test_cfg.gap_sec,
        )

    def _run(self) -> None:
        bs = self.audio_cfg.blocksize
        block_dur = bs / self.audio_cfg.samplerate
        next_t = time.perf_counter()
        last_loops = 0
        finished_logged = False

        while not self._stop.is_set():
            for track in self._tracks:
                # Past the end with loop disabled, read() returns silence.
                self.on_frames(track.label, track.read(bs))

            loops = min(t.loops_done for t in self._tracks)
            if loops != last_loops:
                log.info("Test files looped (pass %d)", loops + 1)
                last_loops = loops

            if not finished_logged and all(t.finished for t in self._tracks):
                log.info("Test files finished (loop disabled); feeding silence until Ctrl+C")
                finished_logged = True

            # Pace against an absolute schedule so timing error doesn't accumulate.
            next_t += block_dur
            delay = next_t - time.perf_counter()
            if delay > 0:
                self._stop.wait(delay)
            elif delay < -1.0:
                log.warning("File playback fell %.1fs behind realtime; resyncing", -delay)
                next_t = time.perf_counter()

    def close(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)
            self._thread = None
        log.info("File playback stopped")
