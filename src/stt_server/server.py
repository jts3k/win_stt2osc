"""Top-level orchestration: wires audio capture -> per-channel VAD/segmentation
-> shared Whisper transcriber -> OSC output, plus a liveness heartbeat.
"""
from __future__ import annotations

import logging
import signal
import threading
import time

from .audio_capture import AudioCapture
from .channel_pipeline import ChannelPipeline
from .config import AppConfig
from .osc_client import OscSender
from .transcriber import Transcriber

log = logging.getLogger(__name__)


class SttServer:
    def __init__(self, config: AppConfig):
        self.config = config
        self.osc = OscSender(config.osc)
        self.transcriber = Transcriber(config.whisper, on_result=self._on_result)
        self.pipelines: dict[str, ChannelPipeline] = {}
        self.audio = None  # AudioCapture, or FileAudioSource in test mode
        self._stop_event = threading.Event()
        self._heartbeat_thread: threading.Thread | None = None

    def _on_result(self, label: str, kind: str, text: str) -> None:
        if kind == "final":
            log.info("[%s] FINAL: %s", label, text)
            self.osc.send_final(label, text)
        else:
            log.info("[%s] partial: %s", label, text)
            self.osc.send_partial(label, text)

    def _on_audio_frames(self, label: str, block) -> None:
        pipeline = self.pipelines.get(label)
        if pipeline is not None:
            pipeline.push(block)

    def _heartbeat_loop(self) -> None:
        interval = self.config.osc.heartbeat_interval_sec
        while not self._stop_event.is_set():
            self.osc.send_status(running=True)
            self._stop_event.wait(interval)

    def start(self) -> None:
        log.info("Loading Whisper model...")
        self.transcriber.load()
        self.transcriber.start()

        muted = set(self.config.test_mode.mute) if self.config.test_mode.enabled else set()
        if muted:
            log.info("Test mode: muted channels %s (no transcription or OSC output)", sorted(muted))
        for ch in self.config.audio.channels:
            if ch.label in muted:
                continue  # no pipeline: _on_audio_frames drops this label's audio
            pipeline = ChannelPipeline(
                label=ch.label,
                device_samplerate=self.config.audio.samplerate,
                vad_cfg=self.config.vad,
                seg_cfg=self.config.segmentation,
                transcriber=self.transcriber,
                diagnostics_cfg=self.config.diagnostics,
            )
            self.pipelines[ch.label] = pipeline
            pipeline.start()

        if self.config.test_mode.enabled:
            from .file_source import FileAudioSource

            self.audio = FileAudioSource(
                self.config.audio, self.config.test_mode, on_frames=self._on_audio_frames
            )
        else:
            self.audio = AudioCapture(self.config.audio, on_frames=self._on_audio_frames)
        self.audio.open()

        self._heartbeat_thread = threading.Thread(
            target=self._heartbeat_loop, name="heartbeat", daemon=True
        )
        self._heartbeat_thread.start()

        log.info(
            "Server running. Channels: %s -> OSC %s:%d",
            list(self.pipelines),
            self.config.osc.host,
            self.config.osc.port,
        )

    def stop(self) -> None:
        log.info("Shutting down...")
        self._stop_event.set()
        if self.audio:
            self.audio.close()
        for pipeline in self.pipelines.values():
            pipeline.stop()
        self.transcriber.stop()
        try:
            self.osc.send_status(running=False)
        except Exception:
            pass
        log.info("Shutdown complete")

    def run_forever(self) -> None:
        self.start()
        stop_requested = threading.Event()

        def _handle_signal(signum, frame):
            log.info("Received signal %s, stopping...", signum)
            stop_requested.set()

        signal.signal(signal.SIGINT, _handle_signal)
        try:
            signal.signal(signal.SIGTERM, _handle_signal)
        except (AttributeError, ValueError):
            pass  # SIGTERM not available on this platform

        try:
            while not stop_requested.is_set():
                time.sleep(0.2)
        finally:
            self.stop()
