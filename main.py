#!/usr/bin/env python
"""Entry point for the realtime multichannel STT -> OSC server.

Usage:
    python main.py                       # run with config.yaml
    python main.py --config myconf.yaml  # run with a different config
    python main.py --list-devices        # list audio devices and exit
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

from stt_server.config import ConfigError, load_config  # noqa: E402
from stt_server.server import SttServer  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", "-c", default="config.yaml", help="Path to config YAML (default: config.yaml)"
    )
    parser.add_argument(
        "--list-devices", action="store_true", help="List audio devices/host APIs and exit"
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
