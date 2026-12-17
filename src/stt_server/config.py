"""Config file loading and validation."""
from __future__ import annotations

import dataclasses
import re
from pathlib import Path
from typing import Optional

import yaml


class ConfigError(Exception):
    pass


@dataclasses.dataclass
class ChannelConfig:
    channel: int  # 1-indexed hardware input channel
    label: str

    @property
    def index0(self) -> int:
        return self.channel - 1


@dataclasses.dataclass
class AudioConfig:
    device: str
    hostapi: Optional[str]
    samplerate: int
    blocksize: int
    channels: list[ChannelConfig]


@dataclasses.dataclass
class VadConfig:
    threshold: float
    min_silence_duration_ms: int
    min_speech_duration_ms: int
    pre_roll_ms: int


@dataclasses.dataclass
class SegmentationConfig:
    partial_interval_sec: float
    max_segment_sec: float


@dataclasses.dataclass
class WhisperConfig:
    model_size: str
    device: str
    compute_type: str
    cpu_fallback_compute_type: str
    language: Optional[str]
    partial_beam_size: int
    final_beam_size: int
    local_files_only: bool


@dataclasses.dataclass
class OscConfig:
    host: str
    port: int
    address_prefix: str
    heartbeat_interval_sec: float


@dataclasses.dataclass
class LoggingConfig:
    level: str


@dataclasses.dataclass
class DiagnosticsConfig:
    level_meter: bool
    level_meter_interval_sec: float


@dataclasses.dataclass
class TestModeConfig:
    enabled: bool
    files: list[Path]  # 1 multichannel file, or 1 mono file per channel label
    loop: bool
    gap_sec: float
    mute: list[str]  # channel labels to silence (no transcription, no OSC)


@dataclasses.dataclass
class AppConfig:
    audio: AudioConfig
    vad: VadConfig
    segmentation: SegmentationConfig
    whisper: WhisperConfig
    osc: OscConfig
    logging: LoggingConfig
    diagnostics: DiagnosticsConfig
    test_mode: TestModeConfig


def resolve_labels(tokens: list[str], labels: list[str]) -> list[str]:
    """Map user-entered channel names to configured labels. Each token is an
    exact label ("ch6") or the number at the end of a label ("6" -> "ch6")."""
    resolved = []
    for tok in tokens:
        tok = tok.strip()
        if tok in labels:
            match = tok
        else:
            matches = [
                lb for lb in labels
                if tok.isdigit() and (m := re.search(r"(\d+)$", lb)) and int(m.group(1)) == int(tok)
            ]
            if len(matches) != 1:
                raise ConfigError(
                    f"Unknown or ambiguous channel {tok!r} (configured labels: {', '.join(labels)})"
                )
            match = matches[0]
        if match not in resolved:
            resolved.append(match)
    return resolved


def _require(d: dict, key: str, path: str):
    if key not in d:
        raise ConfigError(f"Missing required config key: {path}.{key}")
    return d[key]


def load_config(path: str | Path) -> AppConfig:
    path = Path(path)
    if not path.exists():
        raise ConfigError(f"Config file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    if not isinstance(raw, dict):
        raise ConfigError("Config file must be a YAML mapping at the top level")

    a = _require(raw, "audio", "")
    channels_raw = _require(a, "channels", "audio")
    if not channels_raw:
        raise ConfigError("audio.channels must list at least one channel")

    channels = []
    seen_labels = set()
    for i, c in enumerate(channels_raw):
        ch = _require(c, "channel", f"audio.channels[{i}]")
        label = _require(c, "label", f"audio.channels[{i}]")
        if not isinstance(ch, int) or ch < 1:
            raise ConfigError(
                f"audio.channels[{i}].channel must be a 1-indexed positive integer, got {ch!r}"
            )
        label = str(label)
        if label in seen_labels:
            raise ConfigError(f"Duplicate channel label in config: {label!r}")
        seen_labels.add(label)
        channels.append(ChannelConfig(channel=ch, label=label))

    audio = AudioConfig(
        device=str(_require(a, "device", "audio")),
        hostapi=a.get("hostapi") or None,
        samplerate=int(_require(a, "samplerate", "audio")),
        blocksize=int(a.get("blocksize", 1024)),
        channels=channels,
    )

    v = _require(raw, "vad", "")
    vad = VadConfig(
        threshold=float(v.get("threshold", 0.5)),
        min_silence_duration_ms=int(v.get("min_silence_duration_ms", 500)),
        min_speech_duration_ms=int(v.get("min_speech_duration_ms", 250)),
        pre_roll_ms=int(v.get("pre_roll_ms", 400)),
    )

    s = _require(raw, "segmentation", "")
    seg = SegmentationConfig(
        partial_interval_sec=float(s.get("partial_interval_sec", 1.0)),
        max_segment_sec=float(s.get("max_segment_sec", 20.0)),
    )

    w = _require(raw, "whisper", "")
    whisper = WhisperConfig(
        model_size=str(_require(w, "model_size", "whisper")),
        device=str(w.get("device", "cuda")),
        compute_type=str(w.get("compute_type", "float16")),
        cpu_fallback_compute_type=str(w.get("cpu_fallback_compute_type", "int8")),
        language=(w.get("language") or None),
        partial_beam_size=int(w.get("partial_beam_size", 1)),
        final_beam_size=int(w.get("final_beam_size", 5)),
        local_files_only=bool(w.get("local_files_only", False)),
    )

    o = _require(raw, "osc", "")
    osc = OscConfig(
        host=str(o.get("host", "127.0.0.1")),
        port=int(_require(o, "port", "osc")),
        address_prefix=str(o.get("address_prefix", "/stt")).rstrip("/"),
        heartbeat_interval_sec=float(o.get("heartbeat_interval_sec", 2.0)),
    )

    log_raw = raw.get("logging", {}) or {}
    log = LoggingConfig(level=str(log_raw.get("level", "INFO")))

    diag_raw = raw.get("diagnostics", {}) or {}
    diagnostics = DiagnosticsConfig(
        level_meter=bool(diag_raw.get("level_meter", True)),
        level_meter_interval_sec=float(diag_raw.get("level_meter_interval_sec", 0.5)),
    )

    tm_raw = raw.get("test_mode", {}) or {}
    tm_files = tm_raw.get("files") or []
    if isinstance(tm_files, str):
        tm_files = [tm_files]
    # Relative paths in the config are resolved against the config file's folder.
    test_mode = TestModeConfig(
        enabled=bool(tm_raw.get("enabled", False)),
        files=[(path.parent / str(f)).resolve() for f in tm_files],
        loop=bool(tm_raw.get("loop", True)),
        gap_sec=float(tm_raw.get("gap_sec", 2.0)),
        mute=[],
    )
    tm_mute = tm_raw.get("mute") or []
    if isinstance(tm_mute, (str, int)):
        tm_mute = str(tm_mute).split()
    test_mode.mute = resolve_labels([str(m) for m in tm_mute], [c.label for c in channels])

    return AppConfig(
        audio=audio,
        vad=vad,
        segmentation=seg,
        whisper=whisper,
        osc=osc,
        logging=log,
        diagnostics=diagnostics,
        test_mode=test_mode,
    )
