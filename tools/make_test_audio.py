"""Generate test audio for test mode using Windows' built-in text-to-speech.

Writes one mono WAV per channel (ch0.wav ... ch7.wav) plus a combined
multichannel file (test_8ch.wav) into test_audio/. Each channel says
different sentences, starting at a staggered time, so you can tell the
channels apart in TouchDesigner and see overlapping speech.

Usage:
    python tools/make_test_audio.py                 # 8 channels -> test_audio/
    python tools/make_test_audio.py --channels 4 --out my_dir
    python main.py --test test_audio/test_8ch.wav   # then run the server on it
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from math import gcd
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

SENTENCES = [
    "Channel zero. The quick brown fox jumps over the lazy dog.",
    "Channel one. She sells sea shells by the sea shore.",
    "Channel two. A journey of a thousand miles begins with a single step.",
    "Channel three. The rain in Spain stays mainly in the plain.",
    "Channel four. Every good boy deserves fudge.",
    "Channel five. Peter Piper picked a peck of pickled peppers.",
    "Channel six. To be or not to be, that is the question.",
    "Channel seven. All that glitters is not gold.",
]
SECOND_LINES = [
    "This is the second sentence on this channel.",
    "Testing, testing, one two three.",
    "The weather today is cloudy with a chance of rain.",
    "Please turn off your mobile phones.",
    "The lights are getting brighter now.",
    "I can hear you loud and clear.",
    "Welcome to the show.",
    "This is the end of the loop.",
]

PS_TEMPLATE = r"""
Add-Type -AssemblyName System.Speech
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
$s.SetOutputToWaveFile('{path}')
$s.Speak('{text}')
$s.Dispose()
"""


def tts(text: str, path: Path) -> None:
    script = PS_TEMPLATE.format(path=str(path).replace("'", "''"), text=text.replace("'", "''"))
    subprocess.run(["powershell", "-NoProfile", "-Command", script], check=True)


def load_mono(path: Path, sr_out: int) -> np.ndarray:
    sr, data = wavfile.read(str(path))
    if data.ndim > 1:
        data = data[:, 0]
    audio = data.astype(np.float32) / 32768.0
    if sr != sr_out:
        g = gcd(sr, sr_out)
        audio = resample_poly(audio, sr_out // g, sr // g).astype(np.float32)
    return audio


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--channels", type=int, default=8, choices=range(1, 9), metavar="N")
    parser.add_argument("--out", default="test_audio", help="Output folder (default: test_audio)")
    parser.add_argument("--samplerate", type=int, default=48000)
    args = parser.parse_args()

    if sys.platform != "win32":
        print("This tool uses Windows SAPI text-to-speech; run it on Windows.", file=sys.stderr)
        return 1

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sr = args.samplerate
    tracks = []

    with tempfile.TemporaryDirectory() as tmp:
        for i in range(args.channels):
            print(f"Synthesizing ch{i}...", flush=True)
            a, b = Path(tmp) / f"a{i}.wav", Path(tmp) / f"b{i}.wav"
            tts(SENTENCES[i], a)
            tts(SECOND_LINES[i], b)
            lead = np.zeros(int(sr * (0.5 + 1.5 * i)), np.float32)  # staggered starts
            pause = np.zeros(int(sr * 1.5), np.float32)  # long enough for VAD to finalize
            tracks.append(np.concatenate([lead, load_mono(a, sr), pause, load_mono(b, sr)]))

    length = max(len(t) for t in tracks)
    multi = np.zeros((length, len(tracks)), np.float32)
    for i, t in enumerate(tracks):
        multi[: len(t), i] = t
        wavfile.write(out / f"ch{i}.wav", sr, (t * 32767).astype(np.int16))

    multi_path = out / f"test_{len(tracks)}ch.wav"
    wavfile.write(multi_path, sr, (multi * 32767).astype(np.int16))
    print(f"Wrote {len(tracks)} mono files and {multi_path} ({length / sr:.1f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
