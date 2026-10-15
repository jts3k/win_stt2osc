"""Print every OSC message received on a port, so you can sanity-check what
the STT server is sending without needing TouchDesigner open.

Usage:
    python tools/osc_monitor.py            # listens on 127.0.0.1:8000
    python tools/osc_monitor.py --port 9000
"""
from __future__ import annotations

import argparse

from pythonosc.dispatcher import Dispatcher
from pythonosc.osc_server import BlockingOSCUDPServer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    def handler(address, *osc_args):
        print(f"{address} {osc_args}", flush=True)

    dispatcher = Dispatcher()
    dispatcher.set_default_handler(handler)
    server = BlockingOSCUDPServer((args.host, args.port), dispatcher)
    print(f"Listening for OSC on {args.host}:{args.port} (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
