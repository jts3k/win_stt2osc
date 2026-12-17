# Realtime Multichannel STT -> TouchDesigner (OSC)

Listens to one or more input channels on an external audio interface (e.g. an
RME Fireface), runs each channel through streaming voice-activity detection
and [faster-whisper](https://github.com/SYSTRAN/faster-whisper) speech
recognition independently, and streams the results to TouchDesigner over OSC
in realtime (partial transcriptions while someone is still talking, a final
transcription when they pause).

## How it works

```
RME Fireface (ASIO)
      |
      v
sounddevice InputStream (one stream, N configured channels)
      |
      +--> channel "ch0" queue --> resample 16kHz --> Silero VAD (streaming)
      |                                                      |
      |                                              segment buffer, pre-roll,
      |                                              partial-interval timer
      |                                                      |
      +--> channel "ch1" queue --> ... (same, independent) --+--> shared
                                                                   faster-whisper
                                                                   worker queue
                                                                         |
                                                                         v
                                                                   OSC -> TouchDesigner
                                                                   /stt/ch0/partial
                                                                   /stt/ch0/final
                                                                   /status (heartbeat)
```

- **One shared Whisper model**, one background inference thread. All channels
  submit jobs to a priority queue (finals jump ahead of partials). If a
  channel produces a new partial before its previous one was processed, the
  stale one is dropped rather than queued, so latency can't build up during
  multi-channel chatter.
- **Each channel has its own Silero VAD instance** (VAD state is per-model,
  so channels can't share one) and its own segment buffer, running in its own
  thread. Channels are fully independent.
- **Partial results** are produced by re-running Whisper on the in-progress
  segment every `segmentation.partial_interval_sec`. **Final results** fire
  when VAD detects enough trailing silence, or when a segment hits
  `segmentation.max_segment_sec` (so continuous speech doesn't grow forever).
- A **heartbeat** (`/status`) is sent on a fixed interval regardless of
  speech activity, so TouchDesigner can tell the server is alive vs. hung.

## Why faster-whisper

faster-whisper (CTranslate2) is currently the best available option for this
use case: near state-of-the-art accuracy (OpenAI Whisper weights, including
`large-v3` / `large-v3-turbo`), fast GPU inference, and no streaming-specific
model needed since we do our own VAD-based segmentation. On your RTX 5090,
`large-v3-turbo` at `float16` should transcribe multi-second segments well
under real time with GPU headroom to spare across several channels. If you
want to push latency down further at some accuracy cost, switch
`whisper.model_size` to `distil-large-v3`.

## Setup on a new PC

### 1. Prerequisites

Install these once per machine:

- **Windows 10/11** (64-bit).
- **[Git for Windows](https://git-scm.com/download/win)**.
- **[Python 3.11](https://www.python.org/downloads/windows/)** (3.10 and 3.12
  also work). In the installer, tick **"Add python.exe to PATH"**. The
  `py` launcher is installed by default.
- **NVIDIA GPU driver** (recent Game Ready or Studio driver). You don't need
  a separate CUDA Toolkit or cuDNN install; the pip packages in
  `requirements.txt` supply those DLLs. With no NVIDIA GPU it still runs,
  just on CPU (see `whisper.device` below).
- **Your audio interface's driver.** For RME this is the RME driver plus
  TotalMix, which provides the ASIO device.

### 2. Get the code

```powershell
cd $HOME\Documents
git clone https://github.com/jts3k/win_stt2osc.git
cd win_stt2osc
```

### 3. Install dependencies

```powershell
.\setup.ps1
```

This creates `.venv`, installs dependencies (about 1–2 GB, mostly the
NVIDIA DLL packages), and prints next steps.

If PowerShell refuses with *"running scripts is disabled on this system"*,
allow local scripts for your user once, then re-run `.\setup.ps1`:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

If you'd rather do it by hand:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 4. First run downloads the model

The first time the server starts, faster-whisper downloads the Whisper
model (`large-v3-turbo` is about 1.6 GB) into
`%USERPROFILE%\.cache\huggingface`. That PC needs internet for this first
run. After it has been downloaded, set `whisper.local_files_only: true` in
`config.yaml` so the server starts offline at a venue.

### 5. Configure for this machine

`config.yaml` is committed with the settings from the last machine it was
used on. On each new PC, find the device (below), then set `audio.device`,
`audio.hostapi`, `audio.channels` and `osc.host`/`osc.port` for that setup.

### Find your device

```powershell
.\.venv\Scripts\Activate.ps1
python main.py --list-devices
```

This prints every PortAudio device with its host API and channel count, e.g.:

```
 idx  hostapi        in  out  name
----------------------------------------------------------------------
   7  ASIO           36   36  ASIO Fireface USB
  12  WASAPI          2    2  Fireface USB (RME Fireface USB)
```

Prefer the **ASIO** entry if present: it supports selecting arbitrary,
non-contiguous channels efficiently and is the lowest-latency path on
Windows. Note the device name (or index) and set it in `config.yaml`.

### Configure

Edit `config.yaml`:

- `audio.device` — substring of the device name (e.g. `"Fireface"`) or an
  exact index from `--list-devices`.
- `audio.hostapi` — `"ASIO"` recommended; set to `null`/omit if you want the
  first match regardless of host API.
- `audio.samplerate` — must match a rate the interface is actually running at
  (check TotalMix / the ASIO control panel).
- `audio.channels` — list of `{channel, label}`. `channel` is **1-indexed**,
  matching RME's TotalMix labeling, and does not need to start at 1 — e.g.
  you can listen to hardware inputs 5 and 9 only. `label` is what shows up
  in the OSC address (`/stt/{label}/...`).
- `whisper.model_size` / `device` / `compute_type` — see comments in the
  file. Defaults assume an NVIDIA GPU (`cuda`, `float16`, `large-v3-turbo`).
- `osc.host` / `osc.port` — where TouchDesigner is listening.

### Run

```powershell
.\.venv\Scripts\Activate.ps1
python main.py
```

Ctrl+C for a clean shutdown (closes the audio stream, stops all threads,
sends a final `/status` with `running=0`).

## OSC messages sent

| Address                    | Args                        | When |
|-----------------------------|------------------------------|------|
| `/stt/{label}/partial`      | `string text`                | Every `partial_interval_sec` while that channel has ongoing speech |
| `/stt/{label}/final`        | `string text`                | When VAD detects end-of-speech (or `max_segment_sec` is hit) on that channel |
| `/status`                   | `int running, float uptime_seconds` | Every `heartbeat_interval_sec`, always (including silence). `running=0` is sent once on clean shutdown. |

`{label}` is whatever you set per channel in `config.yaml` (`ch0`, `ch1`, ...
or any name you like).

## Test mode (no microphones)

Test mode replaces the audio interface with looping WAV playback. The audio
is fed in real time through the full VAD -> Whisper -> OSC pipeline, so
TouchDesigner receives the same `/stt/{label}/partial`, `/final` and
`/status` messages it would get from live mics. No audio device is needed.

```powershell
python tools\make_test_audio.py                 # optional: TTS test files -> test_audio\
python main.py --test test_audio\test_8ch.wav   # one 8-channel WAV
python main.py --test test_audio\ch0.wav test_audio\ch1.wav ...   # one mono WAV per label
python main.py --test                           # use test_mode.files from config.yaml
python main.py --test --mute 6 7                # mute ch6 and ch7 (no /stt/ch6, /stt/ch7 output)
```

- **One multichannel WAV**: file channel 1 -> the first label in
  `audio.channels`, channel 2 -> the second label, and so on. Channels are
  mapped by position, not by hardware channel number, so an 8-channel file
  feeds `ch0`–`ch7` even though they're configured as inputs 5–12.
- **Several mono WAVs**: one per label, in `audio.channels` order. Each file
  loops on its own, so the files can be different lengths.
- Accepts 16/24/32-bit integer or float WAV. Files at other sample rates are
  resampled to `audio.samplerate`.
- `test_mode.gap_sec` (default 2s) inserts silence before each loop restart,
  so the last sentence gets a `/final` before the file starts over.
- You can also set `test_mode.enabled: true` in the config instead of
  passing `--test`.
- `--mute 6 7` (or `test_mode.mute: [6, 7]` in the config) mutes channels:
  they aren't transcribed and send no OSC messages. Give the number at the end
  of the label (`6` -> `ch6`) or the full label. Only applies in test mode.

## Verifying without the Fireface connected

Two small tools under `tools/` let you sanity-check the important parts
without hardware:

- `python tools/osc_monitor.py` — prints every OSC message received on a
  port (default 8000). Run this alongside the server (or alongside
  TouchDesigner) to confirm messages are actually arriving.
- `python tools/verify_pipeline.py some_speech.wav` — feeds a WAV file
  through the *real* VAD + segmentation + Whisper pipeline (same code the
  live server uses) and prints the partial/final transcriptions it
  produces, without needing sounddevice/ASIO at all. Don't have a speech
  WAV handy? Generate one with Windows' built-in TTS:
  ```powershell
  Add-Type -AssemblyName System.Speech
  $s = New-Object System.Speech.Synthesis.SpeechSynthesizer
  $s.SetOutputToWaveFile("$PWD\test_speech.wav")
  $s.Speak("Hello, this is a test of the speech to text system.")
  python tools\verify_pipeline.py test_speech.wav
  ```

This whole setup (GPU Whisper load, ASIO/WASAPI device listing, VAD
segmentation end-to-end via synthesized speech, and the `/status` heartbeat
over real UDP) was verified working on an RTX 5090 + `large-v3-turbo` before
being handed off — expect first-run model download + a few seconds of GPU
warm-up, then sub-second transcription per segment.

## TouchDesigner setup

1. Add an **OSC In CHOP** or **OSC In DAT** (DAT is usually more convenient
   for text/string payloads — CHOPs are numeric-channel oriented).
   - `OSC In DAT`: set **Network Port** to match `osc.port` in `config.yaml`
     (default `8000`). Each incoming message becomes a row with the address
     and arguments as columns.
2. Use a **DAT Execute** or a CHOP/DAT filter keyed on the address column to
   route `/stt/ch0/partial`, `/stt/ch0/final`, etc. into whatever Text/Table
   DATs or Python callbacks drive your visuals.
3. Watch `/status` — args are `(running, uptime_seconds)`. If TouchDesigner
   stops receiving `/status` for more than a couple of heartbeat intervals,
   the server process has died or the network path is broken; if you receive
   `running=0` it was a clean shutdown.

## Performance / tuning notes

- `segmentation.partial_interval_sec`: lower = more responsive partials, more
  GPU load (Whisper reprocesses the whole in-progress segment each time).
  1.0s is a reasonable start on a 5090.
- `whisper.partial_beam_size` vs `final_beam_size`: partials use greedy
  decoding (beam 1) for speed; finals use a larger beam for better accuracy.
  Tune to taste.
- `vad.threshold`: raise if background music/noise on a channel is triggering
  false speech detection; lower if quiet speech is being missed.
- `vad.min_silence_duration_ms`: how long a pause must be before a sentence
  is "finalized". Shorter = snappier finals but more sentence fragmentation.
- Many simultaneous loud channels will queue up on the single shared Whisper
  worker; stale partials are dropped automatically, but if finals start
  lagging noticeably, consider a smaller/faster model.

## Troubleshooting

**"No input device found matching..."** — run `python main.py
--list-devices` and check the exact name/host API; adjust `audio.device` /
`audio.hostapi`.

**CUDA / cuDNN errors loading the Whisper model** — the server tries to add
the DLL directories from the `nvidia-cublas-cu12` / `nvidia-cudnn-cu12` pip
packages automatically (see `src/stt_server/cuda_env.py`), and falls back to
CPU automatically if GPU load fails (you'll see a warning in the logs, and
transcription will be much slower). To force CPU, set `whisper.device: "cpu"`
in `config.yaml`. To debug GPU loading directly:

```powershell
.\.venv\Scripts\Activate.ps1
python -c "from faster_whisper import WhisperModel; WhisperModel('large-v3-turbo', device='cuda', compute_type='float16'); print('OK')"
```

**Channel count / "Config requests channel N but device only has..."** — the
device's reported channel count depends on the host API and your ASIO/audio
driver buffer configuration; re-check `--list-devices` after changing
TotalMix routing.

**No ASIO entry in `--list-devices`** — sounddevice >= 0.5 only loads its
ASIO-enabled PortAudio DLL when `SD_ENABLE_ASIO` is set before it's imported.
`main.py` sets this automatically; if you import `stt_server` from your own
script, set `os.environ["SD_ENABLE_ASIO"] = "1"` first. If ASIO still doesn't
show up, install/open RME TotalMix / the ASIO driver at least once, or fall back to `audio.hostapi: "WASAPI"` (works, but
can't do non-contiguous channel selection as efficiently — the server opens
channels 1..N and picks the ones you asked for in software either way, so
functionally it still works, just slightly more overhead).
