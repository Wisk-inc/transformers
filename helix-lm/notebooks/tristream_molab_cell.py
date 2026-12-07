# TriStream-V2-SVS: one cell, plain Python. Runs in Jupyter, in molab, or as "python tristream_molab_cell.py" on
# a rented GPU (written for one B300 with 24 CPU cores). Paste your Hugging Face token below and run it.
#
# What it does, in order: stops any earlier run, installs helix-lm 2.9.9, pulls the latest checkpoints from the
# private repo, then checks the machine before anything long starts: the disk has room, the GPU does the work (a
# bf16 step, the trunk's attention, the transforms, the production lessons, the glitch repair), the pretrained
# parts are fetched and run, the token reads the speech data and writes to the repo (a large file too), the
# download sites answer, and every stage runs for a few seconds on made-up voices, saves, resumes, converts a clip
# and scores it. If a check fails it stops there and says what to do; nothing is trained. Then: data, prepare, the
# content units, the teacher's pairs, the singing model, eval, push.
#
# With BACKEND = "pretrained" no codec is trained: the sound comes from BigVGAN v2 (NVIDIA, MIT) and the words
# from HuBERT base (Meta, Apache-2.0), and every training hour goes to the singing model.
#
# With TEACHER = True a published converter (SoulX-Singer-SVC, Soul AI Lab, Apache-2.0; 3.1 GB, fetched once)
# first sings takes of the training singers in other training voices. Each pair is checked for pitch, words,
# voice and consonants, the worst quarter is dropped, and the singing model learns conversion from the rest as
# well as from recordings. The pairs go to the private repo as they are made, so a later session on another
# machine does not make them again. If the converter cannot be fetched the run goes on without it, and hours the
# teacher does not need go to the singing model.
#
# For produced songs (dancehall, trap): about a third of the conversion clips are heard as a produced lead (hard
# pitch correction, compression, saturation, a telephone band, a double, delays and throws, a plate or a hall)
# while the model is still asked for the dry voice, and one clip in ten is sung pitch-corrected.
#
# While it trains: a checkpoint every 20 minutes and a backup of an earlier one, pushed to the Hub in the
# background and checked there (a push never writes over a newer state on the Hub); the averaged model is scored
# on singers it is not taught, the best is kept as best.pt, and the stage ends early once PATIENCE_HOURS of it pass
# with no new best. A loss that blows up starts again slower, then from the backup. Old versions of the
# checkpoints are deleted from the Hub at each push, so its storage does not fill up. A stop of this cell (or a
# SIGTERM from the machine) saves and pushes first. If the GPU faults, the program starts again by itself in a
# fresh process. Everything it says also goes to <folder>/run.log. Run the cell again at any time and it goes on
# from where it stopped.
#
# With RESTART_FROM_BEST = True the singing model goes on from best.pt (the weights that scored best) instead of
# from its last checkpoint, once, with fresh optimizer moments. For a run whose later steps went wrong: in the
# B300 run of 2.9.2 the singer adversary ran away after step 7,645, and every score after it was worse.
#
# With VOICE_LESSONS = True (2.9.4) the run teaches what listening to that best.pt found missing: the end of the
# flow's path (where the last noise leaves the frames), the low bands of a low voice (male voices came out
# breathy), and more lessons where the voice asked for is not the voice heard. At the end of training it listens:
# best.pt and the last weights each convert held-out singers into each other's voices, and the one that takes on
# the new voice better without sounding worse, flatter or more wavy is kept, with the sampler it sounds best with.
#
# Since 2.9.6 every held-out singer is sung into every other (20 conversions, not 5), and no pick may blur the
# words or the consonants for a better voice. Hiding the singer heard is kept only when it costs neither. After
# training, the model and a published converter (SoulX-Singer-SVC) convert the same held-out pairs and are heard the
# same way, for men's and women's voices apart; eval/blind on the Hub holds both results for a blind listen. With
# SOULX_EVAL = True they are also compared on the 50 singers of SoulX-Singer-Eval.
#
# Since 2.9.7 a score that was reached stays. The weights handed on before this run (best.pt) are kept as voice.pt
# and heard first: the voice (over all, and into a man's and a woman's voice apart), the words, the consonants,
# the clarity, the notes lost, the tone and the pitch, on the same 20 conversions and the same noise every time.
# Every LISTEN_HOURS of training the averaged weights are heard the same way, and they take voice.pt's place only
# when none of those scores falls and at least one rises. The end of the run hands voice.pt on as best.pt. So the
# model this run hands on scores at least what the last one did on every one of them, or it is the last one.
# eval/listen.json on the Hub has every listening: what was heard, whether it was kept, and what fell when it
# was not. The voice is heard by WavLM's speaker verification; the check before the run loads it, and stops the
# run if it cannot (until 2.9.7 the model's own encoder stood in without a word).
#
# RELEASE names the model this run trains (TriStream-2.1-765M is "2.1"). A release other than the one the weights
# were trained as is the next model of the family: the run then goes on from best.pt once more (RESTART_FROM_BEST),
# and the teacher makes TEACHER_PAIRS more pairs for it. With NONCOMMERCIAL = True the run also learns from
# GTSinger (20 singers of 9 languages, 80 hours of songs, each technique beside a plain take and the words
# spoken; CC BY-NC-SA 4.0): the model is then not for commercial use and is shared under CC BY-NC-SA 4.0.
#
# Since 2.9.8, after a review of 2.9.7 by the owner (docs/TRISTREAM.md section 24):
# * The check before the run no longer stops on GTSinger. 2.9.7 asked the wrong site for it, and with
#   NONCOMMERCIAL = True the run ended at its check before it trained.
# * The best weights the lock turns away are kept as contender.pt, beside voice.pt and on the Hub: weights that
#   take on the voice clearly better and lose a little of one other score. They are never handed on by
#   themselves. eval/pick.json and the head-to-head give their scores beside best.pt's, to choose from.
# * With NONCOMMERCIAL = True the run also learns from ACE_HOURS hours of ACE-Opencpop and ACE-KiSing (CC BY-NC
#   4.0): 64 more voices that sing, every voice the same phrases. They are a singing synthesizer's renditions and
#   not people, so they are held to a quarter of the sung clips, and none of them is among the voices the model
#   is scored on. A tenth of the conversion lessons hear a phrase in one of those voices and are asked for
#   another voice's take of it. ACE_HOURS = 0 trains without them.
# * Every listening also gives the voice against the very clip that showed it, which is how published results
#   measure it (SoulX-Singer's 0.92 is that number). The lock still holds the harder one, against another take.
#
# Since 2.9.9 the run fetches two more sets of people singing by itself (MORE_SINGERS, with NONCOMMERCIAL = True):
# M4Singer (20 singers, 30 hours) and OpenSinger (men and women on pop songs, 50 hours), both Mandarin and both
# CC BY-NC-SA. Each is one archive on its authors' Google Drive, which stops handing a file out for up to a day
# once many have fetched it. So the run asks SETS_REPO first, a private dataset repo of this account: the first
# run that gets an archive from Google Drive puts a copy there, and every later machine fetches that copy. When
# neither has an archive the check before the run stops and says so; MORE_SINGERS = False trains without them.
# None of their singers is held out: the scores stay of the singers they were of.
# * SOULX_EVAL is True: after training the model and SoulX-Singer-SVC also convert pairs of SoulX-Singer-Eval's 50
#   singers. The head-to-head says, measure by measure, whether the model is at 1.01 times the published
#   converter or better, and names the measures that are not.
# ruff: noqa: E402  (the settings come first, so they are the first thing seen in the notebook)

HF_TOKEN = "PASTE_YOUR_ORG_TOKEN_HERE"      # a Hugging Face write token for the CorxLabs organisation
HF_REPO = "CorxLabs/Tristream-V2-SVS"       # private: checkpoints, backups, markers, benchmark results
RELEASE = "2.1"                             # the model this run trains: TriStream-2.1-765M, trained on from the
                                            # best.pt of 2.0 ("" keeps going with the model as it is)
TRAIN_HOURS = 58                            # the singing model's hours in all: the 25.8 it has, and 32 more.
                                            # 0: split GPU_HOURS between the stages, as a first run does
GPU_HOURS = 30                              # only with TRAIN_HOURS = 0: the GPU hours in total for this model
TEACHER_HOURS = 3                           # only with TRAIN_HOURS > 0: the teacher's hours in all (0.6 are spent);
                                            # what it does not need goes to the singing model
TEACHER_PAIRS = 28000                       # the pairs the teacher plans for this release (16 GB; 0: six a take)
LISTEN_HOURS = 2                            # hours of training between two listenings. Each converts the 20
                                            # held-out pairs once; the log says how long it took (0: none)
MACHINE_HOURS = 49                          # the hours the machine is rented for, counted from its start (0: no
                                            # end; 0 on molab): the run saves and pushes 30 minutes before that
SIZE = "ts-765m"                            # "ts-300m" for a smaller, faster model
ROOT = "auto"                               # "auto": the folder that already holds this run, else the disk with
                                            # the most room (/workspace/tristream first)
NONCOMMERCIAL = True                        # True also trains on GTSinger (CC BY-NC-SA 4.0) and on ACE_HOURS of
                                            # the two ACE sets (CC BY-NC 4.0): the model is then not for
                                            # commercial use, and is shared under CC BY-NC-SA 4.0
ACE_HOURS = 149                             # with NONCOMMERCIAL: hours of ACE-Opencpop and ACE-KiSing (64 voices of
                                            # a singing synthesizer, the same phrases in every voice). 149 is all
                                            # of them: 54 GB, and over an hour of prepare. 30 h (13 GB) was what a
                                            # 250 GB disk had room for. 0: none of them
MORE_SINGERS = True                         # with NONCOMMERCIAL: also M4Singer and OpenSinger (CC BY-NC-SA; 23 GB
                                            # to fetch, 51 GB on the disk while they unpack, 28 GB after;
                                            # 96 more singers)
SETS_REPO = "CorxLabs/Tristream-sets"       # a private dataset repo that keeps the two archives, asked before
                                            # Google Drive ("": Google Drive only; made when it is not there)
CHOIRS = False                              # with NONCOMMERCIAL: True also trains on two choir sets (CC BY-NC)
BACKEND = "pretrained"                      # "pretrained": published vocoder and content model, all hours to the
                                            # singing model. "own": this package's codec, trained here first (about
                                            # half of the hours). A run that has started keeps the one it began with
TEACHER = True                              # True: about a twentieth of the hours (half an hour to two) go to making
                                            # pairs of one take in two voices with a published converter first
                                            # (with BACKEND = "pretrained"; with "own" those hours go to training)
RESTART_FROM_BEST = True                    # True: training goes on from best.pt, once for each release
PATIENCE_HOURS = 0                          # training ends once this many hours of it pass with no new best score
                                            # on the flow (0: it trains to the end of its hours). 0 for this run:
                                            # that score says nothing of the voice, and with new lessons it may
                                            # take hours to pass the old one. eval/listen.json says how the voice
                                            # goes. The log's first listening says what two real takes of the
                                            # voices score (about 0.81 on VocalSet): read the voice against that,
                                            # and stop the cell if it has not risen by the middle
VOICE_LESSONS = True                        # True: the lessons 2.9.4 adds (see above and below)
SOULX_EVAL = True                           # True: the comparison also runs on SoulX-Singer-Eval's 50 singers
                                            # (CC BY-NC 4.0: only for non-commercial use; 60 MB, never trained on,
                                            # its sound stays on this machine)
HELIX = "2.9.9"

import contextlib
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

if not HF_TOKEN.startswith("PASTE"):
    os.environ["HF_TOKEN"] = HF_TOKEN       # for the program below only; never printed or written to a file
if not os.environ.get("HF_TOKEN"):
    raise SystemExit("Paste a Hugging Face write token into HF_TOKEN first: the run resumes from the private repo.")
PROGRAM = "helix_lm.scripts.tristream_molab"
# a system Python that refuses pip (PEP 668), git that would ask for a password, progress bars that flood
os.environ.update(PIP_BREAK_SYSTEM_PACKAGES="1", UV_BREAK_SYSTEM_PACKAGES="1", GIT_TERMINAL_PROMPT="0",
                  HF_HUB_DISABLE_PROGRESS_BARS="1", PYTHONIOENCODING="utf-8:backslashreplace")  # fmt: skip
if shutil.disk_usage(tempfile.gettempdir()).free < 8e9 and os.access("/workspace", os.W_OK):
    os.makedirs("/workspace/tmp", exist_ok=True)  # a small /tmp: installs and the program's temporary files
    os.environ["TMPDIR"] = tempfile.tempdir = "/workspace/tmp"


def run(args: list) -> int:
    """Run a command and show its output as it comes. Stopping the cell stops the command: once, so that it
    saves and pushes first; stopping the cell a second time stops it at once."""
    print("$ " + " ".join(str(a) for a in args[:8]) + (" ..." if len(args) > 8 else ""), flush=True)
    # a session of its own: a notebook's interrupt and a terminal's Ctrl-C reach a whole process group, and the
    # program took that and the SIGINT below as two stops (the second one: at once, before the last save); a
    # terminal that hangs up does not take it down either
    proc = subprocess.Popen([str(a) for a in args], env=dict(os.environ, PYTHONUNBUFFERED="1"),
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8", errors="replace",
                            bufsize=1, start_new_session=True)  # fmt: skip
    ended = False
    try:
        for line in proc.stdout:
            print(line, end="", flush=True)
        ended = True  # the end of its output is not a stop: a program that went quiet runs on
    finally:
        if not ended and proc.poll() is None:  # the cell was stopped: the program saves and pushes first
            proc.send_signal(signal.SIGINT)
            # its last lines are still read: a full pipe would hold up the save and the push it is making
            reader = threading.Thread(target=lambda: [print(line, end="", flush=True) for line in proc.stdout],
                                      daemon=True)  # fmt: skip
            reader.start()
            try:
                proc.wait(timeout=1800)  # a save and a push of a 765M model's checkpoints
            except subprocess.TimeoutExpired:
                proc.kill()
            except KeyboardInterrupt:  # stopped again: at once, as the program's log says
                proc.send_signal(signal.SIGINT)
                raise
            reader.join(timeout=10)
    return proc.wait()


def installed() -> tuple:
    """(the helix-lm version installed, the last line of the error when it does not import)."""
    out = subprocess.run([sys.executable, "-c", "import helix_lm; print(helix_lm.__version__)"],
                         capture_output=True, text=True)  # fmt: skip
    return out.stdout.strip(), (out.stderr.strip().splitlines() or [""])[-1]


# 1. any earlier run of the program in this machine is stopped (a cell run twice would start a second one)
def earlier_runs() -> list:
    """The pids of the program started as "python -m helix_lm.scripts.tristream_molab": not a shell or an
    editor whose command line only names it, and not the program's own batch workers (forked from it)."""
    def argv(pid: int) -> list:
        try:
            return (Path("/proc") / str(pid) / "cmdline").read_bytes().split(b"\0")
        except OSError:
            return []

    def parent(pid: int) -> int:
        try:
            return int((Path("/proc") / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            return 0

    name = PROGRAM.encode()
    found = [int(p.name) for p in Path("/proc").iterdir() if p.name.isdigit() and int(p.name) != os.getpid()
             and any(a == b"-m" and b == name for a, b in zip(argv(int(p.name)), argv(int(p.name))[1:], strict=False))]
    return [pid for pid in found if parent(pid) not in found]


def signal_quietly(pid: int, how) -> None:
    with contextlib.suppress(ProcessLookupError, PermissionError):  # gone in the meantime, or not ours
        os.kill(pid, how)


for pid in earlier_runs():
    print(f"stopping the earlier run (pid {pid}); it saves and pushes first", flush=True)
    signal_quietly(pid, signal.SIGINT)
for _ in range(360):
    if not earlier_runs():
        break
    time.sleep(5)
for pid in earlier_runs():
    signal_quietly(pid, signal.SIGKILL)

# 2. the packages, installed by the cell itself: helix-lm at this version and everything it needs. The torch of
#    this machine (built for its GPU) is never replaced: helix-lm goes in without extras, with this torch held
#    where it is, and the song separator is not installed (this run separates nothing)
def have(module: str) -> bool:
    return subprocess.run([sys.executable, "-c", f"import {module}"], capture_output=True).returncode == 0


PIP = [sys.executable, "-m", "pip", "install", "-q"]
if not have("pip"):                         # a Python made without pip (uv, some images): add it
    subprocess.run([sys.executable, "-m", "ensurepip", "--upgrade"], capture_output=True)
if not have("pip"):
    if not shutil.which("uv"):
        raise SystemExit("This Python has no pip and none could be added. Install pip, then run the cell again.")
    PIP = ["uv", "pip", "install", "-q", "--python", sys.executable]
TORCH = subprocess.run([sys.executable, "-c", "import torch; print(torch.__version__)"], capture_output=True,
                       text=True).stdout.strip()  # fmt: skip
if TORCH:  # an install that would need another torch fails instead of replacing the one made for this card
    held = Path(tempfile.gettempdir()) / "helix-keep-torch.txt"
    held.write_text(f"torch=={TORCH}\n")
    PIP += ["-c", str(held)]
# the source of this very release when PyPI cannot be reached (a commit, not a branch that moves on)
SOURCE = ("helix-lm @ git+https://github.com/Wisk-inc/transformers.git"
          "@7e720077669ed4803c7f055fd3bc6d798e822b93#subdirectory=helix-lm")  # fmt: skip
for attempt in range(3):                    # PyPI first, then the source tree; a network hiccup is tried again
    if installed()[0] == HELIX:
        break
    run(PIP + [f"helix-lm=={HELIX}"])
    if installed()[0] != HELIX and attempt == 2:
        run(PIP + [SOURCE])
    if installed()[0] != HELIX:
        time.sleep(15 * (attempt + 1))
if installed()[0] != HELIX:
    found, why = installed()
    raise SystemExit(f"helix-lm {HELIX} could not be installed (found {found or 'none'}: {why}); the pip output "
                     "is above.")  # fmt: skip
for module in ("torch", "soundfile", "huggingface_hub", "hf_xet"):   # added if missing
    if not have(module):
        run(PIP + [module])
# the ear the listenings hear the voice with (speaker verification, WavLM). The check before the run loads it
# and runs it once, and stops the run if it cannot: nothing is picked by an ear that is not there
if not have("transformers"):
    run(PIP + ["transformers"])
missing = [m for m in ("torch", "soundfile", "huggingface_hub") if not have(m)]
if missing:
    raise SystemExit(f"These packages could not be installed: {', '.join(missing)}; the error is above.")
MP3 = "import soundfile, sys; sys.exit(0 if 'MP3' in soundfile.available_formats() else 1)"
if subprocess.run([sys.executable, "-c", MP3], capture_output=True).returncode != 0:
    run(PIP + ["--upgrade", "soundfile"])  # the speech is MP3: an older libsndfile cannot read it
print(f"helix-lm {installed()[0]}; packages ready", flush=True)


# 3. the working folder: the one that already holds this run, so nothing is downloaded or prepared twice; else
#    the disk with the most room (the run fills about 140 GB, about 200 GB with GTSinger, and about 215 GB
#    with the ACE sets as well)
FILLS = (200 + (round(0.36 * ACE_HOURS) + 2 if ACE_HOURS > 0 else 0) + (65 if MORE_SINGERS else 0)
         if NONCOMMERCIAL else 140)  # fmt: skip


def progress(folder: Path) -> int:
    marks = folder / "markers"
    return (len(list(marks.iterdir())) if marks.is_dir() else 0) * 1000 + (folder / "raw").is_dir()


def room(folder: Path) -> float:
    for place in (folder, *folder.parents):
        if place.exists():
            return shutil.disk_usage(place).free / 1e9 if os.access(place, os.W_OK) else -1.0
    return -1.0


if ROOT == "auto":
    places = [Path("/workspace/tristream"), Path("/home/marimo/tristream"), Path.home() / "tristream"]
    best = max(places, key=progress)
    root = best if progress(best) else max(places, key=room)
else:
    root = Path(os.path.expanduser(ROOT))
root.mkdir(parents=True, exist_ok=True)
(root / "stop").unlink(missing_ok=True)     # a stop file left by an earlier run would end this one at once
free = shutil.disk_usage(root).free / 1e9
print(f"working folder {root} ({free:.0f} GB free); the run's log: {root / 'run.log'}", flush=True)
if free < FILLS + 10 and not progress(root):
    print(f"!! {free:.0f} GB free: the run fills about {FILLS} GB. The check cuts the speech to fit, or stops and "
          "says so", flush=True)  # fmt: skip
# the run saves, pushes and stops 30 minutes before the machine's end. The program counts from the oldest process
# above it that started within those hours: in a rented container, the container's first process. The boot time
# in /proc/stat is the host's, often days earlier, and would have ended the run before it began
os.environ.pop("HELIX_SESSION_START", None)
if MACHINE_HOURS > 0:
    os.environ["HELIX_SESSION_HOURS"] = str(MACHINE_HOURS)
else:                                       # a value left by an earlier run of this cell goes: molab's own 12 hours,
    os.environ.pop("HELIX_SESSION_HOURS", None)  # or no end


# 4. the hours: split between the codec, the refiner and the singing model; a stage resumes with what is left.
#    With the pretrained backend the program gives the codec's and the refiner's hours to the singing model.
def plan(gpu_hours: float, backend: str, teacher: bool = False) -> list:
    pretrained = backend != "own"
    if TRAIN_HOURS > 0:  # a model that has trained: its hours in all, and the teacher's
        hours = {"--emilia-hours": "300", "--codec-hours": "0", "--refiner-hours": "0",
                 "--train-hours": str(TRAIN_HOURS), "--push-every-hours": "1",
                 "--teacher-hours": str(TEACHER_HOURS) if teacher else "0"}
    elif gpu_hours <= 0:
        hours = {"--emilia-hours": "300", "--codec-hours": "240", "--refiner-hours": "48", "--train-hours": "200",
                 "--push-every-hours": "2", "--teacher-hours": "2.0" if teacher else "0"}
    else:
        # speech to learn voices and words from: more of it when no hours go to a codec
        speech = "100" if gpu_hours < 24 else ("300" if pretrained or gpu_hours >= 60 else "150")
        # the teacher's pairs: a twentieth of the hours, half an hour at least and two at most; none in a short run
        pairs = min(2.0, max(0.5, 0.05 * gpu_hours)) if teacher and gpu_hours >= 8 else 0.0
        # the program's own estimate of the prepare stage (20 clips a second of speech, 10 of singing)
        prepare = (float(speech) * 360 / 20 + 15 * 360 / 10) / 3600
        left = max(1.0, gpu_hours - 0.5 - 0.5 - prepare - 1.0 - pairs)   # the check, data, prepare; eval
        hours = {"--emilia-hours": speech, "--codec-hours": f"{0.47 * left:.1f}",
                 "--refiner-hours": f"{0.10 * left:.1f}", "--train-hours": f"{0.43 * left:.1f}",
                 "--push-every-hours": "0.5" if gpu_hours < 48 else "1", "--teacher-hours": f"{pairs:.1f}"}
    # a longer stay with the singing model keeps a fifth of each batch spoken to the end: the words come from speech
    more = ["--backend", backend] + (["--speech-share-end", "0.2"] if pretrained else [])
    return [x for kv in hours.items() for x in kv] + more


COMMAND = ([sys.executable, "-m", PROGRAM, "--root", root, "--stage", "all", "--hf-repo", HF_REPO, "--size", SIZE]
           + plan(GPU_HOURS, BACKEND, TEACHER) + (["--train-on-noncommercial"] if NONCOMMERCIAL else [])
           + (["--ace-hours", str(ACE_HOURS)] if NONCOMMERCIAL else [])
           + (["--skip", *([] if CHOIRS else ["dagstuhl-choirset", "esmuc"]),
               *([] if MORE_SINGERS else ["m4singer", "opensinger"])]
              if NONCOMMERCIAL and not (CHOIRS and MORE_SINGERS) else [])
           + (["--sets-repo", SETS_REPO] if NONCOMMERCIAL and MORE_SINGERS and SETS_REPO else [])
           + (["--soulx-eval"] if SOULX_EVAL else [])
           + (["--from-best"] if RESTART_FROM_BEST else [])
           + (["--release", RELEASE] if RELEASE else [])
           + (["--teacher-pairs", str(TEACHER_PAIRS)] if TEACHER and TEACHER_PAIRS else [])
           + ["--listen-hours", str(LISTEN_HOURS)]
           + ["--patience-hours", str(PATIENCE_HOURS), "--patience-margin", "0"]
           # the voice of best.pt stayed near the singer it heard (speaker verification 0.73 to the new voice; two
           # real takes of one singer score 0.81 at the median): more lessons where the singer heard is not the
           # singer asked for.
           # The teacher's pairs (0.4 -> 0.6 of the conversion lessons), mostly the way round that asks for the real
           # take (0.5 -> 0.7), and the words heard in another voice (0.25 -> 0.5); the flow's lessons spread to the
           # end of its path, where the last noise in the frames is taken off; and the bands below 1.5 kHz of a note
           # sung below 300 Hz count twice in the flow's loss, where a low voice's harmonics are close together
           + (["--distill-share", "0.6", "--distill-forward", "0.3", "--cycle-share", "0.5", "--flow-times",
               "uniform", "--low-band-weight", "2"] if VOICE_LESSONS else []))  # fmt: skip
# 5. the run, started again in a fresh process when the GPU faulted (code 75), when the Hub could not be reached
#    at the start (code 4), or when something killed the program; a stop of this cell is never started again
again = {75: 3, 4: 2, "killed": 2, 1: 1}
while True:
    code = run(COMMAND)
    kind = "killed" if code < 0 else code
    if (root / "stop").exists() or again.get(kind, 0) <= 0:
        break
    again[kind] -= 1
    wait = {75: 30, 4: 600, "killed": 60, 1: 120}[kind]
    print(f"\nthe program ended with code {code}; it starts again in a fresh process in {wait} s", flush=True)
    time.sleep(wait)

print(f"\nthe program ended with code {code}.", flush=True)
SAID = {
    0: "Done for now: the lines above say whether every stage is done or the session ended first.",
    2: "A check before the run failed: the lines marked !! above say what and what to do. Nothing new was trained.",
    3: "Another run of the program holds this folder: stop it (or restart the kernel), then run this cell again.",
    4: "The Hub did not answer when the run's checkpoints were pulled. Nothing was trained: run the cell again later.",
    5: f"!! The newest state could not be pushed: it is only in {root}. Do not delete this machine; run the cell "
       "again to push it.",
    75: "The GPU kept faulting in fresh processes too: look at nvidia-smi and the lines marked !! above.",
    130: "Stopped as asked: the state was saved and pushed first. Run this cell again to go on.",
}
print(SAID.get(code, f"!! The run did not finish (code {code}); its newest state may be only in {root}. Do not "
                     "delete this machine before a run of this cell ends with code 0; run.log there says what "
                     "happened."), flush=True)  # fmt: skip
if code in (0, 130):
    print(f"checkpoints and benchmark results: https://huggingface.co/{HF_REPO}/tree/main", flush=True)
    print("The model to use is checkpoints/runs/<size>/best.pt (with checkpoints/codec/codec.pt beside it).")
    print("eval/listen.json has every listening of the run, and eval/pick.json what the end of it handed on.")
    print("Run this cell again at any time: it goes on from the last checkpoint.")
