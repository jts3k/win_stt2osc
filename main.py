#!/usr/bin/env python
"""Entry point for the realtime multichannel STT -> OSC server.

Usage:
    python main.py                       # run with config.yaml
    python main.py --config myconf.yaml  # run with a different config
    python main.py --list-devices        # list audio devices and exit
    python main.py --test                # test mode: loop the WAV file(s) in config test_mode
    python main.py --test 8ch.wav        # test mode: loop one multichannel WAV
    python main.py --test a.wav b.wav    # test mode: one mono WAV per channel label, in order
    python main.py --test --mute 6 7     # test mode with ch6 and ch7 muted (no OSC output)
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

# sounddevice >= 0.5 only loads its ASIO-enabled PortAudio DLL when this is
# set before the first `import sounddevice`.
os.environ.setdefault("SD_ENABLE_ASIO", "1")

sys.path.insert(0, str(Path(__file__).parent / "src"))

from stt_server.config import ConfigError, load_config, resolve_labels  # noqa: E402
from stt_server.server import SttServer  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", "-c", default="config.yaml", help="Path to config YAML (default: config.yaml)"
    )
    parser.add_argument(
        "--list-devices", action="store_true", help="List audio devices/host APIs and exit"
    )
    parser.add_argument(
        "--test",
        nargs="*",
        metavar="WAV",
        default=None,
        help="Test mode: loop WAV file(s) instead of the audio interface. With no files, "
        "uses test_mode.files from the config. One file = multichannel (file ch N -> Nth "
        "configured label); several files = one mono file per label, in config order.",
    )
    parser.add_argument(
        "--mute",
        nargs="+",
        metavar="CH",
        default=None,
        help="Test mode only: channels to mute (no transcription or OSC output), by number "
        "or label, e.g. --mute 6 7 or --mute ch6 ch7. Overrides test_mode.mute in the config.",
    )
    args = parser.parse_args()

    if args.list_devices:
        from stt_server.devices import print_devices

        print_devices()
        return 0

    try:
        config = load_config(args.config)
    except ConfigError as e:
        print(f"Config error: {e}", file=sys.stderr)
        return 1

    if args.test is not None:
        config.test_mode.enabled = True
        if args.test:
            config.test_mode.files = [Path(f).resolve() for f in args.test]
    if args.mute is not None:
        if not config.test_mode.enabled:
            print("--mute only works in test mode (add --test)", file=sys.stderr)
            return 1
        tokens = [t for arg in args.mute for t in arg.replace(",", " ").split()]
        try:
            config.test_mode.mute = resolve_labels(
                tokens, [c.label for c in config.audio.channels]
            )
        except ConfigError as e:
            print(f"--mute: {e}", file=sys.stderr)
            return 1
    if config.test_mode.enabled:
        if not config.test_mode.files:
            print("Config error: test mode needs WAV file(s): pass --test FILE or set "
                  "test_mode.files in the config", file=sys.stderr)
            return 1
        n_files, n_labels = len(config.test_mode.files), len(config.audio.channels)
        if n_files > 1 and n_files != n_labels:
            print(f"Config error: test mode got {n_files} files but {n_labels} channel labels "
                  "are configured; give one multichannel WAV or exactly one mono WAV per label",
                  file=sys.stderr)
            return 1
        missing = [str(f) for f in config.test_mode.files if not f.exists()]
        if missing:
            print(f"Test file(s) not found: {', '.join(missing)}", file=sys.stderr)
            return 1

    logging.basicConfig(
        level=getattr(logging, config.logging.level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    )

    server = SttServer(config)
    try:
        server.run_forever()
    except Exception:
        logging.getLogger(__name__).exception("Fatal error")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
