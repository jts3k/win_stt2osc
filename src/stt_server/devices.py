"""Device discovery and resolution helpers."""
from __future__ import annotations

import logging

import sounddevice as sd

log = logging.getLogger(__name__)


def print_devices() -> None:
    hostapis = sd.query_hostapis()
    devices = sd.query_devices()

    print(f"{'idx':>4}  {'hostapi':<12} {'in':>3} {'out':>3}  name")
    print("-" * 70)
    for idx, dev in enumerate(devices):
        hostapi_name = hostapis[dev["hostapi"]]["name"]
        print(
            f"{idx:>4}  {hostapi_name:<12} {dev['max_input_channels']:>3} "
            f"{dev['max_output_channels']:>3}  {dev['name']}"
        )
    print()
    print("Set audio.device to a (sub)string of the desired name, or its index.")
    print("Set audio.hostapi to narrow the match when a device appears under")
    print("multiple host APIs (e.g. both ASIO and WASAPI).")


def resolve_device(name_or_index: str, hostapi_filter: str | None) -> int:
    """Resolve a device config value to a PortAudio device index.

    `name_or_index` may be an exact integer index (as a string) or a
    case-insensitive substring of the device name. `hostapi_filter`, if
    given, is a case-insensitive substring match against the host API name
    (e.g. "ASIO", "WASAPI") used to disambiguate devices that appear more
    than once.
    """
    devices = sd.query_devices()
    hostapis = sd.query_hostapis()

    try:
        idx = int(name_or_index)
        if 0 <= idx < len(devices):
            return idx
        raise ValueError
    except ValueError:
        pass

    name_needle = name_or_index.lower()
    hostapi_needle = hostapi_filter.lower() if hostapi_filter else None

    matches = []
    for idx, dev in enumerate(devices):
        if dev["max_input_channels"] < 1:
            continue
        if name_needle not in dev["name"].lower():
            continue
        hostapi_name = hostapis[dev["hostapi"]]["name"]
        if hostapi_needle and hostapi_needle not in hostapi_name.lower():
            continue
        matches.append(idx)

    if not matches:
        print_devices()
        raise RuntimeError(
            f"No input device found matching device={name_or_index!r} "
            f"hostapi={hostapi_filter!r}. See device list above."
        )

    if len(matches) > 1:
        names = [
            f"  [{i}] {devices[i]['name']} "
            f"({hostapis[devices[i]['hostapi']]['name']})"
            for i in matches
        ]
        raise RuntimeError(
            "Multiple input devices matched, please narrow with hostapi or "
            "an exact index:\n" + "\n".join(names)
        )

    return matches[0]
