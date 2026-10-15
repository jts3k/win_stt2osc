"""Multichannel audio capture from an external interface via sounddevice.

Opens one InputStream on the configured device and fans each configured
hardware channel out to its own callback so downstream per-channel
pipelines never see the other channels.
"""
from __future__ import annotations

import logging
from typing import Callable

import numpy as np
import sounddevice as sd

from .config import AudioConfig
from .devices import resolve_device

log = logging.getLogger(__name__)

FrameCallback = Callable[[str, np.ndarray], None]


class AudioCapture:
    def __init__(self, config: AudioConfig, on_frames: FrameCallback):
        """`on_frames(label, mono_float32_block)` is called from the audio
        thread for each configured channel on every block. Keep it fast and
        non-blocking (it just enqueues work)."""
        self.config = config
        self.on_frames = on_frames
        self.stream: sd.InputStream | None = None
        self._device_index: int | None = None
        self._channel_indices0 = [c.index0 for c in config.channels]
        self._labels = [c.label for c in config.channels]
        self._use_asio_selectors = False

    def open(self) -> None:
        self._device_index = resolve_device(self.config.device, self.config.hostapi)
        dev = sd.query_devices(self._device_index)
        hostapi_name = sd.query_hostapis(dev["hostapi"])["name"]
        log.info(
            "Using audio device [%d] %s (%s), %d input channels available",
            self._device_index,
            dev["name"],
            hostapi_name,
            dev["max_input_channels"],
        )

        max_needed = max(self._channel_indices0) + 1
        if max_needed > dev["max_input_channels"]:
            raise RuntimeError(
                f"Config requests channel {max_needed} but device only has "
                f"{dev['max_input_channels']} input channels"
            )

        extra_settings = None
        stream_channels = max_needed

        if "asio" in hostapi_name.lower():
            # ASIO supports arbitrary, non-contiguous channel selection so we
            # only need to open exactly the channels we want, in order.
            try:
                extra_settings = sd.AsioSettings(channel_selectors=self._channel_indices0)
                stream_channels = len(self._channel_indices0)
                self._use_asio_selectors = True
                log.info(
                    "ASIO channel_selectors=%s (stream will present them in this order)",
                    self._channel_indices0,
                )
            except AttributeError:
                log.warning(
                    "sounddevice build lacks AsioSettings; falling back to "
                    "opening the first %d channels and slicing in software",
                    max_needed,
                )

        self.stream = sd.InputStream(
            device=self._device_index,
            samplerate=self.config.samplerate,
            blocksize=self.config.blocksize,
            channels=stream_channels,
            dtype="float32",
            extra_settings=extra_settings,
            callback=self._callback,
        )
        self.stream.start()
        log.info(
            "Audio stream started: samplerate=%d blocksize=%d channels=%s labels=%s",
            self.config.samplerate,
            self.config.blocksize,
            [c.channel for c in self.config.channels],
            self._labels,
        )

    def _callback(self, indata: np.ndarray, frames: int, time_info, status) -> None:
        if status:
            log.warning("Audio callback status: %s", status)

        if self._use_asio_selectors:
            # indata columns already correspond 1:1 to self._labels, in order.
            for i, label in enumerate(self._labels):
                self.on_frames(label, indata[:, i].copy())
        else:
            for label, idx0 in zip(self._labels, self._channel_indices0):
                self.on_frames(label, indata[:, idx0].copy())

    def close(self) -> None:
        if self.stream is not None:
            self.stream.stop()
            self.stream.close()
            self.stream = None
            log.info("Audio stream closed")
