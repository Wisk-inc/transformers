# TriStream-V2-SVS: one cell, plain Python. Runs in Jupyter, in molab, or as "python tristream_molab_cell.py" on
# a rented GPU (written for one B300 with 24 CPU cores). Paste your Hugging Face token below and run it.
#
# What it does, in order: stops any earlier run, installs helix-lm 2.9.1, pulls the latest checkpoints from the
# private repo, then checks the machine before anything long starts: the GPU does the work (a bf16 step, the
# transforms, the batch augmentation, the pitch tracker), the pretrained parts are fetched and run, the disk has
# room, the token reads the speech data and writes to the repo, the download sites answer, and every stage
# runs for a few seconds on made-up voices, saves, resumes, converts a clip and scores it. If a check fails it
# stops there and says what to do; nothing is trained. Then: data, prepare, the content units, the teacher's
# pairs, the singing model, eval, push.
#
# With BACKEND = "pretrained" no codec is trained: the sound comes from BigVGAN v2 (NVIDIA, MIT) and the words
# from HuBERT base (Meta, Apache-2.0), and every training hour goes to the singing model.
#
# With TEACHER = True a published converter (SoulX-Singer-SVC, Soul AI Lab, Apache-2.0; 3.1 GB, fetched once)
# first sings takes of the training singers in other training voices. Each pair is checked for pitch, words,
# voice and consonants, the worst quarter is dropped, and the singing model learns conversion from the rest as
# well as from recordings. The pairs go to the private repo as they are made, so a later session on another
# machine does not make them again. If the converter cannot be fetched the run goes on without it.
#
# New in 2.9, for produced songs (dancehall, trap): about a third of the conversion clips are heard as a
# produced lead (hard pitch correction, compression, saturation, a telephone band, a double, delays and throws,
# a plate or a hall) while the model is still asked for the dry voice, and one clip in ten is sung
# pitch-corrected, so a snap is something the model has sung. Nothing to set: the shares are --fx-share and
# --tuned-share.
#
# While it trains: a checkpoint every 20 minutes and a backup of an earlier one, both pushed to the Hub in the
# background and checked there; the averaged model is scored on singers it is not taught, the best is kept as
# best.pt, and the stage ends early if the score stays past its best for six hours; a step whose loss is not a
# number is skipped; a stop of this cell (or a SIGTERM from the machine) saves and pushes first. Run the cell
# again at any time and it goes on from where it stopped.
# ruff: noqa: E402  (the settings come first, so they are the first thing seen in the notebook)

HF_TOKEN = "PASTE_YOUR_ORG_TOKEN_HERE"      # a Hugging Face write token for the CorxLabs organisation
HF_REPO = "CorxLabs/Tristream-V2-SVS"       # private: checkpoints, backups, markers, benchmark results
GPU_HOURS = 32                              # the GPU hours you have in total for this model; 0 = the full budgets
SIZE = "ts-765m"                            # "ts-300m" for a smaller, faster model
ROOT = "auto"                               # "auto": the folder that already holds this run, else /workspace/tristream
NONCOMMERCIAL = False                       # True also trains on two choir sets licensed for non-commercial use
                                            # only (CC BY-NC); the model is then not for commercial use
BACKEND = "pretrained"                      # "pretrained": published vocoder and content model, all hours to the
                                            # singing model. "own": this package's codec, trained here first (about
                                            # half of the hours). A run that has started keeps the one it began with
TEACHER = True                              # True: about a twentieth of the hours (half an hour to two) go to making
                                            # pairs of one take in two voices with a published converter first
                                            # (with BACKEND = "pretrained"; with "own" those hours go to training)
HELIX = "2.9.1"

import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

if not HF_TOKEN.startswith("PASTE"):
    os.environ["HF_TOKEN"] = HF_TOKEN       # for the program below only; never printed or written to a file
if not os.environ.get("HF_TOKEN"):
    raise SystemExit("Paste a Hugging Face write token into HF_TOKEN first: the run resumes from the private repo.")
PROGRAM = "helix_lm.scripts.tristream_molab"


def run(args: list) -> int:
    """Run a command and show its output as it comes. Stopping the cell stops the command."""
    print("$ " + " ".join(str(a) for a in args[:8]) + (" ..." if len(args) > 8 else ""), flush=True)
    proc = subprocess.Popen([str(a) for a in args], env=dict(os.environ, PYTHONUNBUFFERED="1"),
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    try:
        for line in proc.stdout:
            print(line, end="", flush=True)
    finally:
        if proc.poll() is None:             # the cell was stopped: let the program save and push first
            proc.send_signal(signal.SIGINT)
            # its last lines are still read: a full pipe would hold up the save and the push it is making
            threading.Thread(target=lambda: [print(line, end="", flush=True) for line in proc.stdout],
                             daemon=True).start()
            try:
                proc.wait(timeout=600)
            except subprocess.TimeoutExpired:
                proc.kill()
    return proc.wait()


def installed() -> str:
    out = subprocess.run([sys.executable, "-c", "import helix_lm; print(helix_lm.__version__)"],
                         capture_output=True, text=True)
    return out.stdout.strip()


# 1. any earlier run of the program in this machine is stopped (a cell run twice would start a second one)
def earlier_runs() -> list:
    pids = []
    for proc in Path("/proc").iterdir():
        if proc.name.isdigit() and int(proc.name) != os.getpid():
            try:
                if PROGRAM.encode() in (proc / "cmdline").read_bytes():
                    pids.append(int(proc.name))
            except OSError:
                pass
    return pids


for pid in earlier_runs():
    print(f"stopping the earlier run (pid {pid}); it saves and pushes first", flush=True)
    os.kill(pid, signal.SIGINT)
for _ in range(120):
    if not earlier_runs():
        break
    time.sleep(5)
for pid in earlier_runs():
    os.kill(pid, signal.SIGKILL)

# 2. the packages, installed by the cell itself: helix-lm at this version and everything it needs. The torch of
#    this machine (built for its GPU) is never replaced: helix-lm goes in without extras, and the song separator
#    only after a torchaudio made for this very torch (the separator would otherwise pull a newer torch)
def have(module: str) -> bool:
    return subprocess.run([sys.executable, "-c", f"import {module}"], capture_output=True).returncode == 0


PIP = [sys.executable, "-m", "pip", "install", "-q"]
if not have("pip"):                         # a Python made without pip (uv, some images): add it
    subprocess.run([sys.executable, "-m", "ensurepip", "--upgrade"], capture_output=True)
if not have("pip"):
    import shutil

    if not shutil.which("uv"):
        raise SystemExit("This Python has no pip and none could be added. Install pip, then run the cell again.")
    PIP = ["uv", "pip", "install", "-q", "--python", sys.executable]
SOURCE = ("helix-lm @ git+https://github.com/Wisk-inc/transformers.git"
          "@claude/linear-context-architecture-a35c6h#subdirectory=helix-lm")
for attempt in range(3):                    # PyPI first, then the source tree; a network hiccup is tried again
    if installed() == HELIX:
        break
    if run(PIP + ["--upgrade", f"helix-lm=={HELIX}"]) != 0 or installed() != HELIX:
        run(PIP + ["--upgrade", SOURCE])
    if installed() != HELIX:
        time.sleep(15 * (attempt + 1))
if installed() != HELIX:
    raise SystemExit(f"helix-lm {HELIX} could not be installed (found {installed() or 'none'}); the error is above.")
for module in ("torch", "soundfile", "huggingface_hub", "hf_xet"):   # added if missing
    if not have(module):
        run(PIP + [module])
missing = [m for m in ("torch", "soundfile", "huggingface_hub") if not have(m)]
if missing:
    raise SystemExit(f"These packages could not be installed: {', '.join(missing)}; the error is above.")
if not have("torchaudio"):                  # only the song separator needs it: the twin of this torch, torch untouched
    torch_version = subprocess.run([sys.executable, "-c", "import torch; print(torch.__version__.split('+')[0])"],
                                   capture_output=True, text=True).stdout.strip()
    run(PIP + ["--no-deps", f"torchaudio=={torch_version}"])
if have("torchaudio") and not have("demucs"):   # the song separator, which finds its torchaudio there already
    run(PIP + ["demucs"])
print(f"helix-lm {installed()}; packages ready"
      + ("" if have("demucs") else " (no song separator: full songs cannot be separated; not needed for this run)"),
      flush=True)


# 3. the working folder: the one that already holds this run, so nothing is downloaded or prepared twice
def progress(folder: Path) -> int:
    marks = folder / "markers"
    return (len(list(marks.iterdir())) if marks.is_dir() else 0) * 1000 + (folder / "raw").is_dir()


if ROOT == "auto":
    places = [Path("/workspace/tristream"), Path("/home/marimo/tristream"), Path.home() / "tristream"]
    best = max(places, key=progress)
    root = best if progress(best) else (places[0] if os.access("/workspace", os.W_OK) else places[2])
else:
    root = Path(os.path.expanduser(ROOT))
root.mkdir(parents=True, exist_ok=True)
(root / "stop").unlink(missing_ok=True)     # a stop file left by an earlier run would end this one at once
print(f"working folder {root}", flush=True)


# 4. the hours: split between the codec, the refiner and the singing model; a stage resumes with what is left.
#    With the pretrained backend the program gives the codec's and the refiner's hours to the singing model.
def plan(gpu_hours: float, backend: str, teacher: bool = False) -> list:
    pretrained = backend != "own"
    if gpu_hours <= 0:
        hours = {"--emilia-hours": "300", "--codec-hours": "240", "--refiner-hours": "48", "--train-hours": "200",
                 "--push-every-hours": "2", "--teacher-hours": "2.0" if teacher else "0"}
    else:
        # speech to learn voices and words from: more of it when no hours go to a codec
        speech = "100" if gpu_hours < 24 else ("300" if pretrained or gpu_hours >= 60 else "150")
        # the teacher's pairs: a twentieth of the hours, half an hour at least and two at most; none in a short run
        pairs = min(2.0, max(0.5, 0.05 * gpu_hours)) if teacher and gpu_hours >= 8 else 0.0
        left = max(1.0, gpu_hours - (1.5 if speech == "300" else 1.0) - 1.0 - pairs)   # the check, data, prepare; eval
        hours = {"--emilia-hours": speech, "--codec-hours": f"{0.47 * left:.1f}",
                 "--refiner-hours": f"{0.10 * left:.1f}", "--train-hours": f"{0.43 * left:.1f}",
                 "--push-every-hours": "1" if gpu_hours < 48 else "2", "--teacher-hours": f"{pairs:.1f}"}
    # a longer stay with the singing model keeps a fifth of each batch spoken to the end: the words come from speech
    more = ["--backend", backend] + (["--speech-share-end", "0.2"] if pretrained else [])
    return [x for kv in hours.items() for x in kv] + more


code = run([sys.executable, "-m", PROGRAM, "--root", root, "--stage", "all", "--hf-repo", HF_REPO, "--size", SIZE]
           + plan(GPU_HOURS, BACKEND, TEACHER) + (["--train-on-noncommercial"] if NONCOMMERCIAL else []))
print(f"\nthe program ended with code {code}.", flush=True)
if code == 2:
    print("A check before the run failed: the lines marked !! above say what and what to do. Nothing was trained.")
else:
    print(f"checkpoints and benchmark results: https://huggingface.co/{HF_REPO}/tree/main", flush=True)
    print("The model to use is checkpoints/runs/<size>/best.pt (with checkpoints/codec/codec.pt beside it).")
    print("Run this cell again at any time: it goes on from the last checkpoint.")
