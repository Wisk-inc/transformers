# TriStream-V2-SVS: sing a song in another voice, the way you want it. One cell, plain Python: Jupyter, molab, or
# "python tristream_convert_cell.py". A GPU makes it quick; on a CPU a three-minute song takes half an hour or more.
#
# Fill in the settings below and run it. It installs helix-lm, fetches the trained model from the private repo
# (only best.pt and the codec, about 3 GB), splits the song into the voice and the band, sings the voice again in
# the voice of VOICE the way the controls say, and puts it back on the band. Use songs and voices you have the
# right to use: your own, or ones whose owners said yes.
#
# The voice controls change what the model is given or how its sound is drawn; nothing is painted on afterwards.
# The defaults are how it sings unasked. Change one or two at a time and listen.
# ruff: noqa: E402  (the settings come first, so they are the first thing seen in the notebook)

HF_TOKEN = "PASTE_YOUR_ORG_TOKEN_HERE"      # a Hugging Face token that can read the model repo (not needed
                                            # on the machine that trained it)
HF_REPO = "CorxLabs/Tristream-V2-SVS"       # where the trained model is
SONG = "song.wav"                           # the song (a full mix, or a dry vocal); wav, flac, mp3
VOICE = "voice.wav"                         # 10 to 30 seconds of the voice to sing it, sung or spoken, dry
VOICE_KIND = "auto"                         # "sung" or "spoken" when you know which VOICE is: where the voice can
                                            # sing is read from it, and "auto" is a guess
OUT = "converted.wav"                       # where the result goes

# how the new voice sings
STRENGTH = 1.0      # 0 to 2: how hard the new voice is pressed on. Higher is nearer the new voice, past 1.5 harsher
DEPTH = 0.0         # -1 to 1: the voice smaller and brighter (-) or bigger and deeper (+)
BREATH = 1.0        # 0 to 1: 0 keeps the singer's own breathiness and grit, 1 takes the new voice's
LIVELINESS = 0.5    # 0 to 1: 0 steadier and cleaner, 0.5 as the model sounds best, 1 livelier with more air
VIBRATO = 1.0       # 0 to 2: 0 no vibrato, 1 as sung, 2 twice as deep
TUNE = 0.0          # 0 to 1: pitch correction. 0 as sung, 0.3 a light touch, 1 hard snaps (the Auto-Tune sound)
TUNE_SPEED_MS = 20  # how fast a corrected note reaches its pitch: 0 robotic, 20 tight, 80 soft
STEADY = True       # True: the pitch tracker's jitter is taken off held notes first
TRIES = 3           # 1 to 8: each stretch is sung this many times, and the one kept is the one that holds the
                    # words, the pitch and the consonants best and is heard nearest the new voice (by WavLM's
                    # speaker verification; the report says so when it could not be loaded). Measured on four
                    # conversions, three tries came out no nearer the voice than one: they guard the words and
                    # the pitch. On a CPU, 1 is three times faster than 3

# the song around the voice
KEY = "octave"      # "octave": moved by whole octaves to suit the voice, in the song's key; "free": any interval, the
                    # band moved too; "none"; or a number of semitones such as -2
FX = "keep"         # "keep": the lead's production (echo, reverb, double, pitch correction) put back on the new
                    # voice; "dry": the new voice dry; "off": none of that is measured or undone
BACKING = "keep"    # harmonies and doubles of a stereo song: "keep" as they are, "drop" them, "convert" them too
VOCAL_DB = None     # how many dB the voice sits above the band; None: where the original lead sat
SIZE = "ts-765m"
MODEL = "auto"      # "auto": the training run's own folder when this is the machine that trained it, else the repo
HELIX = "2.9.8"

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

if not HF_TOKEN.startswith("PASTE"):
    os.environ["HF_TOKEN"] = HF_TOKEN       # for the steps below only; never printed or written to a file
for name, path in (("SONG", SONG), ("VOICE", VOICE)):
    if not Path(path).expanduser().is_file():
        raise SystemExit(f"{name} = {path!r} is not a file here: upload it, or give its full path.")
os.environ.update(PIP_BREAK_SYSTEM_PACKAGES="1", UV_BREAK_SYSTEM_PACKAGES="1", GIT_TERMINAL_PROMPT="0",
                  HF_HUB_DISABLE_PROGRESS_BARS="1", PYTHONIOENCODING="utf-8:backslashreplace")  # fmt: skip


def run(args: list) -> int:
    print("$ " + " ".join(str(a) for a in args[:6]) + (" ..." if len(args) > 6 else ""), flush=True)
    return subprocess.run([str(a) for a in args], env=dict(os.environ, PYTHONUNBUFFERED="1")).returncode


def have(module: str) -> bool:
    return subprocess.run([sys.executable, "-c", f"import {module}"], capture_output=True).returncode == 0


def installed() -> str:
    out = subprocess.run([sys.executable, "-c", "import helix_lm; print(helix_lm.__version__)"],
                         capture_output=True, text=True)  # fmt: skip
    return out.stdout.strip()


# 1. the packages. The torch of this machine is never replaced: it is held where it is
PIP = [sys.executable, "-m", "pip", "install", "-q"]
if subprocess.run(PIP[:3] + ["--version"], capture_output=True).returncode != 0 and shutil.which("uv"):
    PIP = ["uv", "pip", "install", "-q", "--python", sys.executable]
TORCH = subprocess.run([sys.executable, "-c", "import torch; print(torch.__version__)"], capture_output=True,
                       text=True).stdout.strip()  # fmt: skip
if TORCH:
    held = Path(tempfile.gettempdir()) / "helix-keep-torch.txt"
    held.write_text(f"torch=={TORCH}\n")
    PIP += ["-c", str(held)]
SOURCE = ("helix-lm @ git+https://github.com/Wisk-inc/transformers.git"
          "@8a637a1a21f2f6e5c4bbd7f9b0f8d9d1ab105635#subdirectory=helix-lm")  # fmt: skip
if installed() != HELIX:
    run(PIP + [f"helix-lm=={HELIX}"])
if installed() != HELIX:
    run(PIP + [SOURCE])
if installed() != HELIX:
    raise SystemExit(f"helix-lm {HELIX} could not be installed; the pip output is above.")
for module in ("torch", "soundfile", "huggingface_hub"):
    if not have(module):
        run(PIP + [module])
if not have("transformers"):  # the ear that hears the voice of each try (WavLM); the report says when it is missing
    run(PIP + ["transformers"])
if not have("demucs"):  # the song separator (MIT): without it a full song would be sung as if it were a dry vocal
    run(PIP + ["demucs"])
if not have("demucs"):
    print("!! the song separator could not be installed: give a dry vocal as SONG, or the band is sung too",
          flush=True)

# 2. the trained model: the training run's folder on this machine, or only what a conversion needs from the repo
#    (its checkpoints folder is laid out as a run folder)
def has_model(folder: Path) -> bool:
    return (folder / "codec" / "codec.pt").is_file() and (folder / "runs" / SIZE / "best.pt").is_file()


places = [Path(MODEL).expanduser()] if MODEL != "auto" else [
    Path("/workspace/tristream"), Path("/home/marimo/tristream"), Path.home() / "tristream"]
root = next((place for place in places if has_model(place)), None)
if root is None:
    if not os.environ.get("HF_TOKEN"):
        raise SystemExit("Paste a Hugging Face token into HF_TOKEN first: the model is in a private repo.")
    fetched = Path(tempfile.gettempdir()) / "tristream-model"
    code = subprocess.run([sys.executable, "-c", f"""
import os
from huggingface_hub import hf_hub_download
for name in ("checkpoints/codec/codec.pt", "checkpoints/runs/{SIZE}/best.pt"):
    hf_hub_download({HF_REPO!r}, name, local_dir={str(fetched)!r}, token=os.environ["HF_TOKEN"])
    print("fetched", name, flush=True)
"""]).returncode  # fmt: skip
    if code != 0:
        raise SystemExit("The model could not be fetched: check HF_TOKEN (it must read the repo) and HF_REPO.")
    root = fetched / "checkpoints"
print(f"the model: {root}", flush=True)

# 3. the conversion
COMMAND = [sys.executable, "-m", "helix_lm.scripts.tristream_molab", "--stage", "swap", "--root", root,
           "--hf-repo", "", "--no-pull", "--size", SIZE, "--song", Path(SONG).expanduser(), "--reference",
           Path(VOICE).expanduser(), "--reference-kind", VOICE_KIND, "--out", Path(OUT).expanduser(), "--key", KEY,
           "--fx", FX, "--backing",
           BACKING, "--strength", STRENGTH, "--depth", DEPTH, "--breath", BREATH, "--liveliness", LIVELINESS,
           "--vibrato", VIBRATO, "--tune", TUNE, "--tune-speed-ms", TUNE_SPEED_MS, "--tries", TRIES]  # fmt: skip
if not STEADY:
    COMMAND.append("--no-steady")
if VOCAL_DB is not None:
    COMMAND += ["--vocal-db", VOCAL_DB]
out = Path(OUT).expanduser()
out.unlink(missing_ok=True)
run(COMMAND)
if out.is_file():
    print(f"\nDone: {out.resolve()}", flush=True)
else:
    print("\n!! No result was written: the lines marked !! above say why.", flush=True)
