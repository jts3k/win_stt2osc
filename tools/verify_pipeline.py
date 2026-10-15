"""Verify the VAD + Whisper pipeline works, without needing the Fireface (or
any audio device) connected. Feeds a WAV file's audio directly into a real
ChannelPipeline + Transcriber, the same code path the live server uses, and
prints whatever partial/final transcriptions come out.

Usage:
    python tools/verify_pipeline.py path\to\speech.wav
    python tools/verify_pipeline.py path\to\speech.wav --config config.yaml

Don't have a WAV handy? On Windows you can synthesize one with SAPI:
    powershell -Command ^
      "Add-Type -AssemblyName System.Speech; ^
       $s = New-Object System.Speech.Synthesis.SpeechSynthesizer; ^
       $s.SetOutputToWaveFile('test_speech.wav'); ^
       $s.Speak('Hello, this is a test of the speech to text system.')"
"""
from __future__ import annotations

import argparse
import sys
import time
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np

from stt_server.channel_pipeline import ChannelPipeline
from stt_server.config import load_config
from stt_server.transcriber import Transcriber


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("wav", help="Path to a mono or stereo 16-bit PCM WAV file containing speech")
    parser.add_argument("--config", default="config.yaml", help="Config file to read VAD/Whisper/segmentation settings from")
    parser.add_argument("--settle-seconds", type=float, default=8.0, help="How long to wait after pushing audio for transcription to finish")
    args = parser.parse_args()

    config = load_config(args.config)
    results = []

    def on_result(label, kind, text):
        print(f"RESULT label={label} kind={kind} text={text!r}", flush=True)
        results.append((label, kind, text))

    transcriber = Transcriber(config.whisper, on_result=on_result)
    transcriber.load()
    transcriber.start()

    with wave.open(args.wav, "rb") as wf:
        sr = wf.getframerate()
        sampwidth = wf.getsampwidth()
        nchannels = wf.getnchannels()
        raw = wf.readframes(wf.getnframes())

    if sampwidth != 2:
        print(f"Error: expected 16-bit PCM WAV, got {sampwidth * 8}-bit", file=sys.stderr)
        return 1

    audio_i16 = np.frombuffer(raw, dtype=np.int16)
    if nchannels > 1:
        audio_i16 = audio_i16.reshape(-1, nchannels)[:, 0]
    audio_f32 = audio_i16.astype(np.float32) / 32768.0

    silence = np.zeros(int(sr * 1.0), dtype=np.float32)
    audio_f32 = np.concatenate([silence, audio_f32, silence])
    print(f"WAV: sr={sr} duration={len(audio_f32) / sr:.2f}s", flush=True)

    pipeline = ChannelPipeline(
        label="ch0",
        device_samplerate=sr,
        vad_cfg=config.vad,
        seg_cfg=config.segmentation,
        transcriber=transcriber,
    )
    pipeline.start()

    blocksize = 1024
    for i in range(0, len(audio_f32), blocksize):
        pipeline.push(audio_f32[i : i + blocksize].copy())

    print("Pushed all audio, waiting for VAD/transcription to settle...", flush=True)
    time.sleep(args.settle_seconds)

    pipeline.stop()
    transcriber.stop()

    finals = [r for r in results if r[1] == "final"]
    print("---")
    if not finals:
        print("FAIL: no final transcription produced")
        return 1
    print(f"PASS: {len(finals)} final transcription(s) produced")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
