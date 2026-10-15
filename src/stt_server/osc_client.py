"""OSC output to TouchDesigner."""
from __future__ import annotations

import logging
import time

from pythonosc.udp_client import SimpleUDPClient

from .config import OscConfig

log = logging.getLogger(__name__)


class OscSender:
    def __init__(self, config: OscConfig):
        self.config = config
        self._client = SimpleUDPClient(config.host, config.port)
        self._start_time = time.monotonic()
        log.info("OSC client -> %s:%d (prefix=%s)", config.host, config.port, config.address_prefix)

    def send_partial(self, label: str, text: str) -> None:
        self._client.send_message(f"{self.config.address_prefix}/{label}/partial", text)

    def send_final(self, label: str, text: str) -> None:
        self._client.send_message(f"{self.config.address_prefix}/{label}/final", text)

    def send_status(self, running: bool) -> None:
        uptime = round(time.monotonic() - self._start_time, 1)
        self._client.send_message("/status", [1 if running else 0, uptime])
