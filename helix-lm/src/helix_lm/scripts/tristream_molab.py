# Copyright 2026 Nathan. Licensed under the Apache License, Version 2.0.
"""
TriStream-2 on one large GPU (written for an RTX PRO 6000 Blackwell, checked for a B300 in 2.6.1): the whole
program as one script for a notebook. From 2.7 it can take its frames, content codes and sound from published
models (``--backend pretrained``: BigVGAN v2 and HuBERT base), and then trains nothing but the singing model.

In a notebook cell:

    !pip install -q "helix-lm[music]"
    !python -m helix_lm.scripts.tristream_molab --root /workspace/tristream --stage all \
        --hf-repo CorxLabs/TriStream-2-765M

or stage by stage (``setup``, ``check``, ``data``, ``prepare``, ``codec``, ``refiner``, ``train``, ``eval``,
``push``, ``swap``). Every stage is resumable and writes a ``done`` marker; the token is read from ``$HF_TOKEN``
or ``/root/hf_token`` (never pasted into a notebook that gets shared). Stop with Ctrl-C, a SIGTERM or the stop
file ``<root>/stop``: the step ends, the state is saved and pushed; start again to continue.

What the stages do and how long they take on this GPU (estimates; the log prints measured rates):

| stage   | what                                                                                   | time        |
| ---     | ---                                                                                    | ---         |
| setup   | packages, folders                                                                      | minutes     |
| check   | before anything long: the GPU does the work, the disk has room, the token reads the    | 3 minutes   |
|         | speech data and writes to the repo, the download sites answer, and every training      |             |
|         | stage runs for a few seconds on made-up voices (docs/TRISTREAM.md section 15)          |             |
| data    | the commercially clean sources (VocalSet, an Emilia-YODAS subset, Slakh instrumentals  | minutes     |
|         | on request), plus your uploads; Dagstuhl ChoirSet and ESMUC (non-commercial licences)  | (network)   |
|         | only with ``--train-on-noncommercial``; research-only sets only with                   |             |
|         | ``--include-research`` and only for evaluation                                        |             |
| prepare | separation (HT-Demucs, MIT) for mixtures, F0, beats/key/sections, breath, dryness,     | ~1 day      |
|         | tags, singer-disjoint split, codec frames                                              | per 5k h    |
| codec   | own backend: the 25 Hz split-RVQ codec on the audio pool, then the ``refiner`` stage.  | ~12 days,   |
|         | Pretrained backend: nothing is trained; the content units are fitted (k-means over     | or minutes  |
|         | HuBERT features of the prepared audio) and saved with the vocoder as the codec file    |             |
| train   | TriStream-2 765M with Muon, bf16, speech first then singing; the averaged model is     | ~7-10 days  |
|         | scored on held-out singers and the best kept (``best.pt``); checkpoints every 20 min   | per 15B     |
|         | with a backup, pushed and checked on the Hub                                           | frames      |
| eval    | F0 RMSE/FFE, speaker similarity, breath/technique agreement, glitch rate, bleed, the   | hours       |
|         | critic's score of plans; SingMOS-Pro when installed                                   |             |
| swap    | the demo: a song + a reference voice -> the song in that voice, with the report        | minutes     |

The honest part: nothing here has been trained yet; the compute numbers come from the GPU's datasheet (about
500 TFLOPS dense bf16 inferred) and published codec/LM throughputs (docs/TRISTREAM.md). The clean-licence
singing data in the open is under a hundred hours; the script says what it found and what it did not.
"""

from __future__ import annotations

import argparse
import atexit
import contextlib
import errno
import hashlib
import json
import math
import os
import queue
import re
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import traceback
import zipfile
import zlib
from pathlib import Path

DEFAULT_REPO = "CorxLabs/Tristream-V2-SVS"
LAST_PUSH = 0.0
#: the thread of a push running in the background, if any
PUSHING: threading.Thread | None = None
#: the notebook session this run is in (:mod:`helix_lm.molab`); main() finds it. No end until then
SESSION = None
#: the same failure this many times in a row stops the run instead of trying again (2.3 tried 1,000 times)
SAME_FAILURE_LIMIT = 3

AUDIO_SUFFIXES = (".wav", ".flac", ".mp3", ".ogg", ".m4a")

STAGES = ("setup", "check", "data", "prepare", "codec", "refiner", "air", "teacher", "train", "eval", "push", "swap")
PREPARE_FOLDERS = ("uploads", "raw/vocalset", "raw/dagstuhl-choirset", "raw/esmuc", "raw/gtsinger",
                   "raw/m4singer", "raw/opensinger", "raw/ace-opencpop", "raw/ace-kising",
                   "raw/emilia-yodas")  # fmt: skip
#: prepared folders whose source is licensed for non-commercial use only (see NONCOMMERCIAL_SOURCES): never
#: prepared or trained on unless --train-on-noncommercial is given
NONCOMMERCIAL_FOLDERS = ("raw/dagstuhl-choirset", "raw/esmuc", "raw/gtsinger", "raw/m4singer", "raw/opensinger",
                         "raw/ace-opencpop", "raw/ace-kising")  # fmt: skip

# When things happen in training, counted in clips so that a bigger batch changes nothing (tests lower them).
CODEC_DISC_AFTER = 5000 * 96            # codec: the discriminator joins after this many clips
CODEC_TIME_WEIGHT_AFTER = 20000 * 96    # codec: the waveform term is lowered after this many clips
CODEC_AUDIT_EVERY = 2000                # codec: steps between codebook audits
CODEC_SAVE_EVERY = 2000                 # codec: steps between checkpoints (or SAVE_SECONDS, whichever is first)
REFINER_DISC_AFTER = 2000 * 48          # refiner: the discriminator joins after this many clips
SAVE_SECONDS = 1200.0                   # every stage: seconds between checkpoints
BACKUP_HOURS = 2.0                      # a stage's backup.pt is this many training hours behind latest.pt, or more
BAD_STEPS_LIMIT = 20                    # this many steps in a row with a loss that is not a number stop the stage
PAIRS_PER_SHARD = 2000                  # the teacher's renditions to one tar on the Hub: about 1.2 GB of 12 s clips
#: the disk a training stage of each size needs at its peak (latest.pt, its backup, the copy being written and
#: best.pt): what the teacher's pairs leave free
# 2.9.2: 35 left ts-765m 1.3 GB of margin at a save. 2.9.7: voice.pt, a second kept copy of the averaged weights
CHECKPOINT_ROOM_GB = {"ts-765m": 50.0, "ts-300m": 21.0}
PULL_TRIES = 8                          # the run's first pull from the Hub: 1, 2, 4, 8, 15, 15, 15 minutes apart
#: an old version of a file on the Hub is deleted once it is this old: younger, another machine's push may be
#: about to commit it (a push of ours keeps its own files whatever their age)
FREE_AFTER_SECONDS = 900.0
PAIRS_FOR_FULL_SHARE = 2000             # train: fewer pairs than this get a smaller share of the batches
#: a network fault (a timeout, a 429 or 5xx, a cut connection) is waited out this many times, from --retry-wait
#: doubling up to half an hour (about an hour and a half in all), before it counts as a failure of the stage
NETWORK_WAITS = 6
#: the program ends with this code when the GPU's context broke (an illegal address, a device-side assert, an
#: ECC error): no call to the card can work again in this process, and the cell starts a fresh one
RESTART_CODE = 75
#: the program ends with this code when its newest state could not be pushed to the Hub: it is only on the disk
UNPUSHED_CODE = 5
#: how long a forced push waits for one still on its way in the background; the library's uploads have no timeout
PUSH_WAIT_SECONDS = 3600.0
#: the texts of CUDA faults that leave the process's context unusable
STICKY_CUDA = ("illegal memory access", "an illegal instruction", "misaligned address", "unspecified launch failure",
               "device-side assert", "uncorrectable ECC", "CUBLAS_STATUS_EXECUTION_FAILED",
               "CUDNN_STATUS_EXECUTION_FAILED", "AcceleratorError", "CUDA error: unknown error",
               "CUDA error: an illegal", "CUDA error: launch failure")  # fmt: skip

#: set by SIGTERM or the first Ctrl-C: every loop stops at its next step, saves, and the run pushes and ends
STOP = threading.Event()
#: when the first stop signal came (time.monotonic())
STOP_AT = [0.0]
#: the run's folder, set by main(): its ``stop`` file is a stop asked for, wherever the program is
RUN_ROOT: Path | None = None


def on_stop_signal(signum, frame) -> None:
    """The first signal asks for a clean stop (finish the step, save, push); a second one, 5 seconds or more
    later, stops at once. A notebook's interrupt and a terminal's Ctrl-C reach a whole process group and the cell
    passes the stop on as well: those come milliseconds apart and are one stop. Until 2.9.2 the second of them
    ended the run in the middle of a step, before its last save."""
    if STOP.is_set():
        if time.monotonic() - STOP_AT[0] < 5.0:
            return
        raise KeyboardInterrupt
    STOP_AT[0] = time.monotonic()
    STOP.set()
    with contextlib.suppress(Exception):  # the signal fell into a print: "reentrant call"
        log(f"stop asked for (signal {signum}): finishing this step, then saving and pushing; again to stop at once")


def stop_asked(root: Path | None = None) -> bool:
    root = root if root is not None else RUN_ROOT
    return STOP.is_set() or (root is not None and (root / "stop").exists())


def pause(seconds: float, root: Path | None = None) -> bool:
    """Wait ``seconds``, or less when a stop is asked for (a signal or the stop file); True when one was. A
    plain sleep answered a stop only when it ended, after the cell that asked had given up and killed."""
    whole = int(max(0.0, seconds))
    for _ in range(whole):  # counted in sleeps of a second, not on a clock: a test's sleep returns at once
        if stop_asked(root):
            return True
        time.sleep(1.0)
    if seconds > whole and not stop_asked(root):
        time.sleep(seconds - whole)
    return stop_asked(root)


def error_text(error: BaseException) -> str:
    """``str(error)``, also for an error that cannot say itself: soundfile's error rebuilt by a batch worker from
    its message wants a number in ``__str__`` and raised a TypeError there instead of naming the file."""
    try:
        return str(error)
    except Exception:
        return " ".join(map(str, getattr(error, "args", ())))


def transient(error: BaseException | None) -> bool:
    """A network fault that passes: a timeout, a cut connection, a 408, 429 or 5xx, anywhere in the chain of
    causes. A refused token (401, 403), a missing file (404), a full disk or a NaN are not."""
    import urllib.error

    passing = (408, 425, 429, 500, 502, 503, 504)
    for _ in range(10):
        if error is None:
            return False
        if isinstance(error, urllib.error.HTTPError):  # zenodo.org and the other plain downloads
            return int(error.code) in passing
        status = getattr(getattr(error, "response", None), "status_code", None)
        if status is not None:
            return int(status) in passing
        if isinstance(error, (ConnectionError, TimeoutError, urllib.error.URLError)):
            return True
        if isinstance(error, OSError) and error.errno in (errno.ENETUNREACH, errno.EHOSTUNREACH, errno.ETIMEDOUT,
                                                         errno.ENETDOWN, errno.ECONNABORTED):  # fmt: skip
            return True
        if type(error).__name__ in (
            "ConnectTimeout", "ReadTimeout", "Timeout", "ConnectError", "ReadError", "RemoteProtocolError",
            "ProtocolError", "URLError", "IncompleteRead", "ChunkedEncodingError", "MaxRetryError",
            "RemoteDisconnected", "SSLError", "SSLEOFError", "NewConnectionError", "NameResolutionError",
            "PoolTimeout", "WriteTimeout", "WriteError", "NetworkError", "TimeoutException", "gaierror",
        ):  # fmt: skip
            return True
        error = error.__cause__ or error.__context__
    return False


def patiently(call, what: str, tries: int = 3, wait: float = 30.0):
    """``call()``, tried again after ``wait``, then twice as long, when it fails with a network fault that passes
    (:func:`transient`); any other fault, or the last one, is raised. For the checks and the stages that reach
    the network once and would otherwise give up on a minute's outage."""
    for attempt in range(tries):
        try:
            return call()
        except Exception as error:
            if attempt == tries - 1 or not transient(error):
                raise
            log(f"{what}: {type(error).__name__} ({error_text(error)[:80]}); tried again in "
                f"{wait * 2**attempt:.0f} s")  # fmt: skip
            if pause(wait * 2**attempt):
                raise
    return None


#: every line the run logs also goes to this file (``<root>/run.log``, set by main()): a run that outlives the
#: cell that started it can still be followed (``tail -f``), and the Hub keeps a copy with each push
LOG_FILE: Path | None = None
LOG_FILE_LIMIT = 100_000_000  # bytes; the file is then moved to run.log.1 and a new one begun


def log(*parts) -> None:
    line = " ".join([time.strftime("[%H:%M:%S]"), *map(str, parts)])
    if LOG_FILE is not None:
        with contextlib.suppress(Exception):
            if LOG_FILE.exists() and LOG_FILE.stat().st_size > LOG_FILE_LIMIT:
                os.replace(LOG_FILE, LOG_FILE.with_name(LOG_FILE.name + ".1"))
            with open(LOG_FILE, "a", encoding="utf-8", errors="backslashreplace") as handle:
                handle.write(line + "\n")
    try:
        print(line, flush=True)
    except UnicodeEncodeError:  # a file name the output's encoding cannot show: shown escaped, the run goes on
        with contextlib.suppress(Exception):
            print(line.encode("ascii", "backslashreplace").decode("ascii"), flush=True)
    except (BrokenPipeError, ValueError, OSError):  # the cell that read the output is gone: the run still saves
        quiet = os.open(os.devnull, os.O_WRONLY)  # and pushes (until 2.9.2 a name it could not encode did this too)
        os.dup2(quiet, 1)
        os.dup2(quiet, 2)


def token() -> str | None:
    tok = os.environ.get("HF_TOKEN")
    if not tok and Path("/root/hf_token").exists():
        tok = Path("/root/hf_token").read_text().strip()
    return tok or None


def session():
    from helix_lm.molab import Session

    global SESSION
    if SESSION is None:
        SESSION = Session(None)
    return SESSION


def keep_going(budget, root: Path) -> bool:
    """A training loop goes on while its hours last, no stop was asked for (a signal or the stop file) and the
    session is not about to end."""
    return not budget.over() and not stop_asked(root) and not session().wrap_up()


def one_more(args, taken: int, root: Path, least: int = 1) -> bool:
    """True while a stage of the rehearsal has not taken ``least`` steps yet. The rehearsal gives a stage a few
    seconds, which can be one step, and the guard skips a step whose loss is not a number (a discriminator in
    bf16 gives one now and then on its very first step). A skipped step is not a stage that cannot train, so the
    loop goes on until the steps were taken; the guard itself stops it after BAD_STEPS_LIMIT bad ones in a row."""
    return bool(getattr(args, "every_lesson", False)) and taken < least and not stop_asked(root)


def stops(say):
    """``say`` as the log of a long call that does not look at the stop flag itself (the benchmark): after each
    of its lines a stop that was asked for ends the call. Without it a SIGTERM during the benchmark was
    answered when the benchmark was over, minutes later, and the cell that sent it had given up and killed."""

    def said(*parts) -> None:
        say(*parts)
        if STOP.is_set():
            raise KeyboardInterrupt("stopped as asked")

    return said


def should_stop() -> bool:
    """For the long loops of the data and prepare stages: the session is about to end, or a stop was asked for
    (a signal, or the stop file)."""
    return stop_asked() or session().wrap_up()


def stop_if_session_ends(args, what: str) -> None:
    """After a stage saved its checkpoint: when the session is about to end, push everything and stop the run.
    The next session pulls it back and goes on. A push that fails is tried again while the session has more than
    six minutes left, and the run says truly whether it went (until 2.9.2 it said "pushed" either way). When a
    stop was asked for (SIGTERM, Ctrl-C, the stop file), the same, as an interruption: the checkpoint just saved
    holds every step done."""
    from helix_lm.molab import SessionEnding

    if stop_asked():
        raise KeyboardInterrupt(f"{what}: saved; stopping as asked")
    if session().wrap_up():
        pushed = hub_push(args, force=True, reason="session end")
        while not pushed and getattr(args, "hf_repo", "") and token() and session().left_hours() * 60.0 > 6.0:
            log("!! hub: the push before the session ends did not go through; tried again in a minute")
            if pause(60.0):
                break
            pushed = hub_push(args, force=True, reason="session end")
        said = "saved and pushed" if pushed else "saved here, NOT pushed"
        raise SessionEnding(f"{what}: {said} before the session ends", pushed=pushed)


def benchmark_singer(singer: str) -> bool:
    """VocalSet's five benchmark singers (``helix_lm.bench.data.vocalset.TEST_SINGERS``). No stage trains on them,
    so the benchmark measures voices the model has never heard. Until 2.4.1 the split was a hash of the singer's
    name, and most of the five would have been trained on."""
    from helix_lm.bench.data.vocalset import is_test_singer

    return str(singer).startswith("vocalset/") and is_test_singer(singer)


def benchmark_file(path: Path) -> bool:
    """A prepared VocalSet file (``prepared/raw_vocalset/<singer>_...``) of a benchmark singer."""
    path = Path(path)
    return path.parent.name == "raw_vocalset" and benchmark_singer("vocalset/" + path.name.split("_")[0])


def singer_split(tags) -> dict:
    """The singer-disjoint split, with the benchmark singers always held out."""
    from helix_lm.music.regularize import split_singers

    split = split_singers([t.singer for t in tags])
    # VocalSet's held-out voices are its five benchmark singers. The 5 % hash on top of them took three of its
    # fifteen others (f4, m7, m8): a fifth of the singing that can be taught, never taught
    # The ACE sets' voices (2.9.8) are a synthesizer's: none is held out. What the model is held to, in the score
    # and in the listenings, stays people, and the same people as before those sets came
    # M4Singer's and OpenSinger's singers (2.9.9) are all taught too: the hash would hold a twentieth of them out,
    # and the validation score of a model trained on would then be of other singers than it was before
    return {s: "validation" if benchmark_singer(s)
            else ("train" if str(s).startswith(("vocalset/", "ace-", "m4singer/", "opensinger/")) else side)
            for s, side in split.items()}  # fmt: skip


def done(root: Path, stage: str) -> bool:
    return (root / "markers" / stage).exists()


def new_release(root: Path, args) -> bool:
    """True when the run is asked for a release (``--release 2.1``) other than the one its singing model was
    trained as: the next model of the family, trained on from the one handed on (TRISTREAM_HANDOVER.md, 1a). Only
    then do the lessons of a model that has trained already change (more pairs from the teacher), and --from-best
    goes back to best.pt once more. A run stopped and started again in the middle of its hours is not one: its
    checkpoint says the release asked for."""
    asked = str(getattr(args, "release", "") or "")
    latest = root / "runs" / str(getattr(args, "size", "")) / "latest.pt"
    return bool(asked) and latest.exists() and asked != str(checkpoint_meta(latest).get("release", "") or "")


def has_audio(folder: Path) -> bool:
    return folder.exists() and any(p.suffix.lower() in AUDIO_SUFFIXES for p in folder.rglob("*"))


def source_on_disk(folder: Path) -> bool:
    """A source counts as present when an archive of it was extracted whole, or it ships plain audio files."""
    return any((folder / "extracted").rglob(".extracted")) or any(
        p.suffix.lower() in AUDIO_SUFFIXES for p in folder.glob("*")
    )


def noncommercial(args) -> bool:
    """True when the run was told to train on the sets licensed for non-commercial use too."""
    return bool(getattr(args, "train_on_noncommercial", False))


def source_taken(args, name: str) -> bool:
    """Whether the run takes this source: not skipped, and for a set of renditions (ACE-Opencpop, ACE-KiSing)
    hours of them asked for (--ace-hours)."""
    if name in getattr(args, "skip", []):
        return False
    info = NONCOMMERCIAL_SOURCES.get(name) or {}
    return not info.get("parquet") or float(getattr(args, "ace_hours", 0.0) or 0.0) > 0


def wanted_sources(root: Path, args) -> list[str]:
    wanted = [n for n in CLEAN_SOURCES if n not in args.skip and n != "slakh2100"]  # Slakh is opt-in (104 GB)
    if noncommercial(args):
        wanted += [n for n in NONCOMMERCIAL_SOURCES if source_taken(args, n)]
    if getattr(args, "emilia_hours", 0) > 0 and token():
        wanted.append("emilia-yodas")
    return wanted


def missing_sources(root: Path, args) -> list[str]:
    """The sources the run wants that are not whole on the disk. The speech counts by its archives: one of five
    on the disk (a Hub blip during the others) was the whole source until 2.9.2, and the run kept a fifth of its
    speech without a word."""
    found_file = root / "data_found.json"
    try:
        found = json.loads(found_file.read_text()) if found_file.exists() else {}
    except (OSError, ValueError):  # cut short by a kill: everything is looked at again
        found = {}
    wanted = wanted_sources(root, args)
    gone = [n for n in wanted if found.get(n, 0) <= 0 or not source_on_disk(root / "raw" / n)]
    speech = "emilia-yodas"
    if speech in wanted and speech not in gone and found.get(speech, 0) < emilia_shards(args.emilia_hours):
        gone.append(speech)
    return gone


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def take_lock(root: Path) -> bool:
    """One run per root. A notebook cell stopped and started again leaves the first process alive: two runs on
    one folder race on the same downloads and checkpoints, so the second refuses to start while the first lives."""
    from helix_lm.molab import command_line, process_start

    lock = root / "run.lock"
    if lock.exists():
        try:
            holder = json.loads(lock.read_text())
            pid = int(holder.get("pid", 0))
        except Exception:
            holder, pid = {}, 0
        since, began = holder.get("since"), process_start(pid) if pid else None
        if since is not None and began is not None:
            mine = abs(began - float(since)) < 2.0  # the very process that took the lock, not a pid reused since
        else:  # a lock from before 2.9.2, or no /proc: the program's own command line (not the cell's file name)
            line = command_line(pid)
            mine = not Path("/proc").is_dir() or bool(re.search(r"tristream_molab(\.py)?(\s|$)", line))
        if pid and pid != os.getpid() and pid_alive(pid) and mine:
            log(f"!! another run (pid {pid}, started {holder.get('started', '?')}) holds {root}")
            log("   stop it first (restart the notebook kernel, or kill that pid), or delete run.lock")
            return False
    lock.write_text(json.dumps({"pid": os.getpid(), "since": process_start(os.getpid()),
                                "started": time.strftime("%Y-%m-%d %H:%M:%S")}))  # fmt: skip

    def release() -> None:
        try:
            if lock.exists() and json.loads(lock.read_text()).get("pid") == os.getpid():
                lock.unlink()
        except Exception:
            pass

    atexit.register(release)
    return True


def files_added(folder: Path, manifest: dict | None) -> list:
    """The sound files in ``folder`` that its prepared manifest does not list: they came after it was made."""
    from helix_lm.music.data import find_audio

    if manifest is None:
        return []
    listed = {str(clip.get("path")) for clip in manifest.get("clips", [])}
    return [f for f in find_audio([folder]) if str(f) not in listed]


def prepared_before(manifest: Path) -> bool:
    """True when a prepared folder's manifest was written under another pitch tracker or dryness rule than this
    program's: stage_prepare measures that folder again, so the prepare stage is not complete."""
    from helix_lm.audio.data import RESAMPLER
    from helix_lm.music.data import PITCH_TRACKER
    from helix_lm.music.prepare_cache import RULE

    made = json.loads(manifest.read_text())
    return (made.get("pitch_tracker") != PITCH_TRACKER or made.get("rule") != RULE
            or made.get("resampler") != RESAMPLER)  # fmt: skip


def complete(root: Path, stage: str, args) -> bool:
    """A stage counts as done when its marker AND its artifact exist: a marker pulled from the Hub without the
    file behind it, or a prepared folder that was never copied to this machine, is not done."""
    if not done(root, stage):
        return False
    if stage == "prepare":
        if not any((root / "prepared").rglob("manifest.json")):
            return False
        # a source that arrived after the last prepare (a download retried on a later run) is prepared now
        for folder in PREPARE_FOLDERS:
            if folder in NONCOMMERCIAL_FOLDERS and not noncommercial(args):
                continue
            manifest = root / "prepared" / folder.replace("/", "_") / "manifest.json"
            if has_audio(root / folder) and not manifest.exists():
                return False
            try:
                if has_audio(root / folder) and prepared_before(manifest):
                    return False  # by an older program (pitch tracker, dryness rule): stage_prepare measures it again
                if has_audio(root / folder) and files_added(root / folder, json.loads(manifest.read_text())):
                    return False  # files came after it was prepared (a speech archive fetched later)
            except (OSError, ValueError):  # a manifest cut short: stage_prepare makes it again
                return False
        return True
    if stage == "data":
        # a source that failed (a cut-short download, a corrupt archive) is fetched again on the next run
        return not missing_sources(root, args)
    if stage in ("codec", "refiner") and backend_of(args, root) == "pretrained":
        # nothing is trained: the codec stage fits the units and writes the file, the refiner stage has no work
        return stage == "refiner" or (root / "codec" / "codec.pt").exists()
    if stage == "teacher":
        # the pairs are on this machine or they are not: a marker pulled from the Hub does not bring them. Without
        # a teacher asked for there is nothing to have; with more hours asked than were spent, the stage goes on
        if not teacher_on(args):
            return True
        state = teacher_state(root)
        spent = state.get("hours", 0.0) + 0.02 >= args.teacher_hours
        if new_release(root, args) and state.get("release") != args.release and not spent:
            return False  # a new release, and the pairs were planned for the one before: the stage plans again
        return (root / "teacher" / "manifest.json").exists() and (state.get("exhausted", False) or spent)
    if stage in ("codec", "refiner", "air", "train") and getattr(args, f"{stage}_hours", 0) <= 0:
        return True
    artifact = {
        "codec": root / "codec" / "codec.pt",
        "refiner": root / "refiner" / "refiner.pt",
        "air": root / "air" / "air.pt",
        "train": root / "runs" / args.size / "latest.pt",
        "eval": root / "eval" / "summary.json",
    }.get(stage)
    if artifact is None:
        return True
    if not artifact.exists():
        return False
    budget = getattr(args, f"{stage}_hours", None)
    meta = checkpoint_meta(artifact)
    # more hours were asked for than this stage has trained: it continues where it stopped. Unless it ended early
    # by its own choice (the score on held-out singers stopped improving) with these very hours asked for
    ended_early = stage == "train" and hours_match(meta.get("finished_at", -1.0), budget or 0.0, at_least=True)
    if budget is not None and meta.get("hours", budget) + 0.02 < budget and not ended_early:
        return False
    # --from-best on a run that has not gone back yet opens the stage again (once), when it has hours left
    if (stage == "train" and getattr(args, "from_best", False) and meta.get("restarted_from") is None
            and budget is not None and meta.get("hours", budget) + 0.02 < budget
            and 0 < checkpoint_meta(artifact.with_name("best.pt")).get("step", 0) < meta.get("step", 0)):  # fmt: skip
        return False
    if stage == "eval":
        # the scores belong to a model: after more training they are measured again
        trained = root / "runs" / args.size / "latest.pt"
        return not trained.exists() or artifact.stat().st_mtime >= trained.stat().st_mtime
    return True


def hours_match(then: float, now: float, at_least: bool = False) -> bool:
    """Whether hours asked for ``then`` and ``now`` are the same ones (``at_least``: or ``then`` the more), give or
    take the rounding of a plan: a hundredth of them, 0.02 h at most. Until 2.9.2 it was 0.02 h whatever the hours,
    and in a rehearsal of seconds one and a half times the hours counted as the same: a stage that had ended early
    was never opened again, and the rehearsal failed."""
    room = min(0.02, 0.01 * abs(now))
    return then + room >= now if at_least else abs(then - now) <= room


class Budget:
    """Hours of a stage that carry across restarts: a stage stopped at hour 30 of 48 resumes with 18 left,
    not 48 again."""

    def __init__(self, hours: float, elapsed: float = 0.0) -> None:
        self.hours, self.before, self.start = hours, elapsed, time.monotonic()

    def restart(self) -> None:
        """The hours count from now: training, not the set-up before it."""
        self.start = time.monotonic()

    @property
    def elapsed(self) -> float:  # a clock set back or forward (NTP on a new machine) changes no budget
        return self.before + (time.monotonic() - self.start) / 3600

    @property
    def remaining(self) -> float:
        return max(0.0, self.hours - self.elapsed)

    def over(self) -> bool:
        return self.remaining <= 0


def backup_of(path: Path) -> Path:
    """``latest.pt`` -> ``latest.backup.pt``: the earlier checkpoint kept beside the newest one."""
    return path.with_name(f"{path.stem}.backup{path.suffix}")


def keep_as(source: Path, target: Path) -> None:
    """``target`` becomes a second name for what ``source`` holds now. ``source`` is never missing on the way: a
    push in the background may be reading it (until 2.6.2 the file was renamed away for an instant, and a push
    that fell in that instant failed and waited for the next checkpoint)."""
    if not source.exists():
        return
    spare = target.with_name(target.name + ".new")
    spare.unlink(missing_ok=True)
    try:
        os.link(source, spare)
    except OSError:  # a disk without hard links
        shutil.copy2(source, spare)
    os.replace(spare, target)


class CheckpointUnreadable(RuntimeError):
    """A checkpoint and its backup are on the disk and neither loads."""


def load_checkpoint(path: Path, device, what: str) -> dict | None:
    """The checkpoint at ``path``; when that file does not load (cut short, a bad disk block), its backup, which
    then takes its place. None when there is nothing to go on from: no file at all. When there are files and none
    loads, :class:`CheckpointUnreadable`: until 2.9.2 that also returned None, and the stage started again from
    step 0, deleted best.pt and, at its first push, wrote over the Hub's good copies. Now the run's retry pulls
    the Hub's copy instead. A file set aside takes its sidecar with it, so that no step is claimed for it and the
    pull brings the Hub's copy back."""
    import torch

    found = False
    for candidate in (path, backup_of(path)):
        if not candidate.exists():
            continue
        found = True
        try:
            state = torch.load(candidate, map_location=device)
        except (MemoryError, torch.cuda.OutOfMemoryError):
            raise  # no room to read it is not a bad file
        except Exception as error:
            log(f"!! {what}: {candidate.name} does not load ({type(error).__name__}: {str(error)[:80]}); set aside")
            for bad in (candidate, candidate.with_suffix(".json")):
                if bad.exists():
                    os.replace(bad, bad.with_name(bad.name + ".unreadable"))
            continue
        if candidate != path:
            log(f"!! {what}: going on from the backup (step {state.get('step', '?')})")
            keep_as(candidate, path)  # a second name, not a copy of several GB
            keep_as(candidate.with_suffix(".json"), path.with_suffix(".json"))
        return state
    if found:
        raise CheckpointUnreadable(f"{what}: {path.name} and its backup do not load; not starting again from nothing "
                                   "over them (the run pulls the Hub's copy and tries again)")  # fmt: skip
    return None


def load_or_pull(args, path: Path, device, what: str) -> dict | None:
    """:func:`load_checkpoint`, and when a file here did not load, the Hub's copy: pushed within the hour, it is
    often newer than the backup the run would otherwise go on from. Raises when there was something here and
    nothing loads, here or from the Hub."""
    try:
        state = load_checkpoint(path, device, what)
        unreadable = any(path.parent.glob(f"{path.stem}*.unreadable"))
    except CheckpointUnreadable:
        state, unreadable = None, True
    if unreadable and getattr(args, "hf_repo", "") and token() and not getattr(args, "no_pull", False):
        before = checkpoint_meta(path).get("step", -1)
        try:
            hub_pull(args)
        except Exception as error:
            log(f"!! {what}: the Hub's copy could not be pulled ({type(error).__name__}: {str(error)[:80]})")
        if state is None or checkpoint_meta(path).get("step", -1) > before:
            state = load_checkpoint(path, device, what)
    if state is None and unreadable:
        raise CheckpointUnreadable(f"{what}: the checkpoints here do not load and none came from the Hub; not "
                                   "starting again from nothing over them")  # fmt: skip
    for spent in path.parent.glob(f"{path.stem}*.unreadable"):  # nothing will read them, and they are GBs
        spent.unlink(missing_ok=True)
    return state


def best_to_go_on_from(args, state: dict | None, best_file: Path, device) -> dict | None:
    """With --from-best: best.pt, for the singing model to go on from instead of latest.pt (the averaged weights
    that scored best, and the steps after them left behind). Once per run: a run that went back before goes on
    from latest.pt, also when the program starts again after a fault. None when there is nothing to go back to.
    For a run whose later steps went wrong: in the B300 run of 2.9.2 the singer adversary ran away after step
    7,645, and every score after it was worse than that one. And once more for each new release (``--release``):
    the next model of the family is trained on from the one handed on."""
    if not getattr(args, "from_best", False) or state is None:
        return None
    asked, trained_as = str(getattr(args, "release", "") or ""), str(state.get("release", "") or "")
    if state.get("restarted_from") is not None:
        if not asked or asked == trained_as:
            log(f"train: this run went back to best.pt (step {state['restarted_from']}) before; it goes on from "
                "latest.pt")  # fmt: skip
            return None
        # a new release (2.9.7): trained on from the model handed on. Until then a run that had gone back once
        # (the B300 run of 2.9.3, to step 7,645) could never go on from its best.pt again
        log(f"train: release {asked} is asked for and these weights were trained as "
            f"{trained_as or 'the release before it'}: the run goes back to best.pt once more, for it")  # fmt: skip
    try:
        kept = load_checkpoint(best_file, device, "best.pt") if best_file.exists() else None
    except CheckpointUnreadable as error:
        log(f"!! train: --from-best: {error}; the run goes on from latest.pt")
        return None
    if kept is None or kept.get("model") is None or kept.get("speaker") is None:
        log("!! train: --from-best: there is no best.pt to go back to; the run goes on from latest.pt")
        return None
    if int(kept.get("step", 0)) >= int(state.get("step", 0)):
        log(f"train: --from-best: best.pt is step {kept.get('step', 0)}, the newest; the run goes on from latest.pt")
        return None
    if kept.get("units_id") and state.get("units_id") and kept["units_id"] != state["units_id"]:
        log(f"!! train: --from-best: best.pt learned on other content units ({kept['units_id']}) than latest.pt "
            f"({state['units_id']}); the run goes on from latest.pt")  # fmt: skip
        return None
    return kept


def state_bytes(obj) -> int:
    """The bytes of the tensors in a nested checkpoint dict: what saving it will write."""
    import torch

    if torch.is_tensor(obj):
        return obj.numel() * obj.element_size()
    if isinstance(obj, dict):
        return sum(state_bytes(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(state_bytes(v) for v in obj)
    return 0


def make_room(path: Path) -> None:
    """Disk freed for a save: files set aside as unreadable, and the files a push in the background still holds
    (it reads hard links of the checkpoints a save replaces, until it ends)."""
    for stale in path.parent.glob("*.unreadable"):
        log(f"!! disk: {stale.name} deleted to make room")
        stale.unlink(missing_ok=True)
    finish_push()
    for thread in STALLED:  # a push left behind holds hard links of checkpoints replaced since: GBs each
        folder = getattr(thread, "folder", None)
        if folder is not None and Path(folder).exists():
            log(f"!! disk: the files of a push left behind ({Path(folder).name}) deleted to make room")
            shutil.rmtree(folder, ignore_errors=True)


def all_finite(*modules) -> bool:
    """True when no weight of ``modules`` is infinite or not a number: checked before every save, so a checkpoint
    on disk or on the Hub is always one a run can go on from."""
    import torch

    return all(
        bool(torch.isfinite(t).all())
        for module in modules
        for t in (*module.parameters(), *module.buffers())  # a codebook's running averages are buffers
    )


class Watch:
    """The guard of a training loop. A step whose loss or gradient is not a number is skipped: the weights and
    the optimizer stay as they were. After half of BAD_STEPS_LIMIT such steps in a row the stage goes on in full
    precision instead of bf16 (slower, and the usual cure); after BAD_STEPS_LIMIT in a row it stops with an
    error, and the run starts it again from the last checkpoint."""

    def __init__(self, what: str, device) -> None:
        self.what, self.device, self.bad, self.skipped = what, device, 0, 0
        self.bf16 = device.type == "cuda" or os.environ.get("HELIX_FORCE_BF16") == "1"
        # full precision is a cure, not a sentence: bf16 is tried again after this many good steps (0: not now),
        # twice as many after each fall back. Until 2.9.2 one burst of bad steps halved the speed until a restart
        self.good, self.retry_bf16, self.fallbacks = 0, 0, 0

    def cast(self):
        import torch

        return torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.bf16)

    def ok(self, value) -> bool:
        """True when the step may be taken. ``value`` is its gradient norm (or its loss)."""
        import torch

        if bool(torch.isfinite(value).all()):
            self.bad = 0
            self.good += 1
            if self.retry_bf16 and self.good >= self.retry_bf16:
                log(f"{self.what}: {self.good:,} good steps in full precision; trying bf16 again")
                self.bf16, self.good, self.retry_bf16 = True, 0, 0
            return True
        self.good = 0
        self.bad += 1
        self.skipped += 1
        if self.bad == 1 or self.bad % 5 == 0:
            log(f"!! {self.what}: a loss or gradient that is not a number; step skipped ({self.bad} in a row)")
        if self.bad >= BAD_STEPS_LIMIT:
            raise Diverged(f"{self.what}: {self.bad} steps in a row gave a loss that is not a number")
        if self.bf16 and self.bad >= BAD_STEPS_LIMIT // 2:
            self.bf16 = False
            self.retry_bf16 = 2000 * 2 ** min(self.fallbacks, 4)
            self.fallbacks += 1
            log(f"!! {self.what}: {self.bad} such steps in a row in bf16; going on in full precision (bf16 is tried "
                f"again after {self.retry_bf16:,} good steps)")  # fmt: skip
        return False


class Diverged(RuntimeError):
    """A training stage whose loss stopped being a number for BAD_STEPS_LIMIT steps in a row."""


def save_checkpoint(obj: dict, path: Path, backup: bool = True) -> None:
    """Atomic save (a crash mid-write never leaves a torn file) plus a small sidecar with the step and the hours,
    so a pull can compare checkpoints without loading them. The checkpoint being replaced becomes the backup
    (``<name>.backup.pt``) when there is none yet or the backup is BACKUP_HOURS of training behind it, so one
    earlier state always survives a file that will not load or hours that went wrong. ``backup=False`` for a
    file that is itself a kept copy (``best.pt``)."""
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.unlink(missing_ok=True)  # a save cut short before (a kill, a full disk) is not room in use
    need_gb = max(path.stat().st_size if path.exists() else 0, state_bytes(obj)) * 1.2 / 1e9 + 0.5
    if shutil.disk_usage(path.parent).free / 1e9 < need_gb:
        make_room(path)
    free_gb = shutil.disk_usage(path.parent).free / 1e9
    if free_gb < need_gb:
        raise OSError(f"{free_gb:.1f} GB free on the disk and {path.name} needs {need_gb:.1f} GB: not saved")
    try:
        torch.save(obj, tmp)
        with open(tmp, "rb") as handle:  # on the disk before it takes the name: a machine lost just after keeps it
            os.fsync(handle.fileno())
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    earlier = backup_of(path)
    if path.exists() and backup:
        behind = checkpoint_meta(path).get("hours", 0.0) - checkpoint_meta(earlier).get("hours", 0.0)
        if not earlier.exists() or behind >= BACKUP_HOURS:
            keep_as(path, earlier)  # the newest becomes the backup just before it is replaced
            keep_as(path.with_suffix(".json"), earlier.with_suffix(".json"))
    os.replace(tmp, path)
    side = {
        "step": int(obj.get("step", 0)),
        "hours": float(obj.get("hours", 0.0)),
        "saved": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    if obj.get("backend"):  # which kind of codec the file holds, readable without loading it
        side["backend"] = obj["backend"]
    if obj.get("finished_at") is not None:  # the stage ended before its hours did, at this many hours asked for
        side["finished_at"] = float(obj["finished_at"])
    # the units a model learned on; a step gone back from; a score; the best.pt a run went on from (--from-best);
    # what a listening locked with the weights (2.9.7): the highs, what they were measured with, and how the
    # weights convert; and what is said of weights kept by a listening (2.9.8): what they were heard as, why they
    # were kept (``picked``), and for a contender what it is under and against which locked weights
    for key in ("units_id", "supersedes", "score", "restarted_from", "records", "listened", "sampler", "hide_voice",
                "strength", "release", "picked", "heard", "fell", "against"):  # fmt: skip
        if obj.get(key) is not None:
            side[key] = obj[key]
    with contextlib.suppress(Exception):  # who wrote it: a resumed state says what it was made by
        import helix_lm

        side["version"] = helix_lm.__version__
    side_tmp = path.with_suffix(f".json.{os.getpid()}.tmp")
    side_tmp.write_text(json.dumps(side))
    os.replace(side_tmp, path.with_suffix(".json"))


def checkpoint_meta(path: Path) -> dict:
    side = path.with_suffix(".json")
    if side.exists():
        try:
            return json.loads(side.read_text())
        except Exception:
            pass
    return {"step": 0 if path.exists() else -1, "hours": 0.0}


def warn_if_codec_moved(root: Path, ckpt: Path, what: str) -> None:
    """The refiner and the singing model learn the codec's frames: when the codec trained again after them, they
    must train again too, or they speak an older dialect of it."""
    codec = root / "codec" / "codec.pt"
    if ckpt.exists() and codec.exists() and codec.stat().st_mtime > ckpt.stat().st_mtime + 60:
        log(
            f"!! the codec trained after the {what}: give the {what} more hours too so it adapts to the new codec "
            "(raising GPU_HOURS in the cell does this for every stage)"
        )


def usable_cores() -> int:
    """The CPUs this process may really use: its affinity mask, and a cgroup CPU quota when there is one. In a
    container os.cpu_count() is the host's count (a 24-CPU slice of a 224-core node says 224), and a feeder
    sized by it starves the thread that feeds the GPU."""
    try:
        cores = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        cores = os.cpu_count() or 4
    try:  # cgroup v2: "max 100000" or "2400000 100000"
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()[:2]
        if quota != "max":
            cores = min(cores, max(1, int(quota) // int(period)))
    except (OSError, ValueError):
        try:  # cgroup v1
            quota = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read_text())
            period = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text())
            if quota > 0:
                cores = min(cores, max(1, quota // period))
        except (OSError, ValueError):
            pass
    return max(1, cores)


def loader_workers(requested: int = 0) -> int:
    """CPU threads that build batches: every core but two (one feeds the GPU, one is for the system)."""
    if requested > 0:
        return requested
    return max(2, min(32, usable_cores() - 2))


#: what a feeder that is gone says (a worker killed, a worker that stopped answering): the feeder then goes on
#: in threads. Any other error came from building a batch and is raised as it is
FEEDER_GONE = ("DataLoader worker", "DataLoader timed out", "Pin memory thread exited", "Too many open files",
               "items of ancdata")  # the last two: the process ran out of file descriptors to receive chunks by
#: seconds a feeder may give nothing before it counts as stuck: worker processes then give way to threads, and
#: threads raise, so that the stage starts again (until 2.9.2 a stuck feeder held the run for ever, silently)
FEED_PATIENCE = {"process": 300.0, "thread": 900.0}


def _pin(data):
    import torch

    if isinstance(data, torch.Tensor):
        return data.pin_memory()
    if isinstance(data, tuple):
        return tuple(_pin(x) for x in data)
    if isinstance(data, list):
        return [_pin(x) for x in data]
    return data


class _Chunk:
    """A chunk as it crosses from a worker process: torch's loader turns tuples into lists (and would scramble
    the fields of a batch); an object of its own passes through untouched, and pins itself."""

    __slots__ = ("data",)

    def __init__(self, data) -> None:
        self.data = data

    def pin_memory(self, *_):
        return _Chunk(_pin(self.data))


def _identity(item):
    return item


def _combine(items: list, device=None):
    """Join chunks into one batch: tensors are concatenated (on the GPU when a device is given, so pinned chunks
    copy asynchronously), lists are joined, counts are added; a tuple is joined field by field."""
    import torch

    first = items[0]
    if isinstance(first, torch.Tensor):
        if device is not None and device.type == "cuda":
            return torch.cat([x.to(device, non_blocking=True) for x in items])
        return torch.cat(items)
    if isinstance(first, tuple):
        return tuple(_combine([item[k] for item in items], device) for k in range(len(first)))
    if isinstance(first, list):
        return [x for item in items for x in item]
    if isinstance(first, int):
        return sum(items)
    return first


def _take(item, n: int):
    """The first ``n`` clips of a batch (the last chunk may overshoot the batch size)."""
    import torch

    if isinstance(item, (torch.Tensor, list)):
        return item[:n]
    if isinstance(item, tuple):
        return tuple(_take(x, n) for x in item)
    if isinstance(item, int):
        return min(item, n)
    return item


def shared_memory_gb() -> float:
    try:
        return shutil.disk_usage("/dev/shm").free / 1e9
    except OSError:
        return 0.0


class Prefetcher:
    """
    Builds the next batches on the CPU while the GPU trains on this one. File reads, augmentation and pitch
    tracks are CPU work, and one thread cannot keep a Blackwell card busy, so:

    * **worker processes** (one per core but two) each build small chunks of clips, ``make(gen, n)`` with
      their own random generator and one CPU thread each; the main process joins the chunks into a batch of
      ``size()`` clips on the GPU. Chunks keep memory in flight small whatever the batch size, and a resize
      takes effect on the very next batch;
    * worker processes pass chunks through shared memory (``/dev/shm``); when it is small (a container
      started without ``--shm-size``) or a worker dies, the feeder falls back to threads by itself;
    * on a CPU-only machine one thread builds the batches, as before;
    * ``wait_share()`` says how much of the time the GPU waited for data: near zero means the GPU is the limit.
    """

    def __init__(self, make, size, chunk: int = 16, workers: int = 1, seed: int = 0, device=None,
                 mode: str = "auto", log=log) -> None:  # fmt: skip
        self.make, self.size, self.chunk, self.seed, self.device, self.log = make, size, chunk, seed, device, log
        self.workers = max(1, workers)
        self.waited, self.started = 0.0, time.time()
        self.it, self.threads, self.stop, self.queue = None, [], threading.Event(), None
        self.saved_threads = None
        on_gpu = device is not None and device.type == "cuda"
        if mode == "auto":
            if not on_gpu or self.workers == 1:
                mode = "thread"
            elif shared_memory_gb() < 4.0:
                self.log(
                    f"  shared memory /dev/shm has {shared_memory_gb():.1f} GB free: batch workers run as threads "
                    "(start the container with --shm-size=32g for full speed)"
                )
                mode = "thread"
            else:
                mode = "process"
        self.mode = mode
        if mode == "process":
            try:
                self._start_processes()
            except Exception as error:  # fork refused (memory, a process limit): threads do the same work
                self.log(f"  batch worker processes could not start ({error_text(error)[:80]}); threads instead")
                self._stop_processes()
                self._start_threads(self.workers)
        else:
            self._start_threads(self.workers if on_gpu or mode == "thread-forced" else 1)

    # -- processes
    def _start_processes(self) -> None:
        import torch

        make, chunk, seed = self.make, self.chunk, self.seed

        class Chunks(torch.utils.data.IterableDataset):
            def __iter__(self):
                info = torch.utils.data.get_worker_info()
                gen = torch.Generator().manual_seed(seed * 1000 + (info.id if info else 0))
                while True:
                    yield _Chunk(make(gen, chunk))

        loader = torch.utils.data.DataLoader(
            Chunks(),
            batch_size=None,
            collate_fn=_identity,
            num_workers=self.workers,
            multiprocessing_context="fork",
            pin_memory=self.device is not None and self.device.type == "cuda",
            prefetch_factor=4,
            persistent_workers=False,
            timeout=FEED_PATIENCE["process"],  # a worker that stops answering: threads take over
        )
        self.it = iter(loader)
        # torch's SIGCHLD handler raises a worker's death wherever the main thread is at that moment: inside a
        # training step, a score or a save, where nothing expects it. Without it next() notices within seconds
        # and the feeder goes on in threads, as it was meant to
        import signal

        with contextlib.suppress(ValueError, OSError, AttributeError):
            signal.signal(signal.SIGCHLD, signal.SIG_DFL)

    # -- threads
    def _start_threads(self, n: int) -> None:
        import torch

        if n > 1:
            # torch's own thread pool fights the workers for the cores: one compute thread per worker instead
            self.saved_threads = torch.get_num_threads()
            torch.set_num_threads(1)
        self.mode = "thread"
        self.stop = threading.Event()
        self.queue = queue.Queue(maxsize=max(4, 4 * n))
        self.threads = []
        for i in range(n):
            gen = torch.Generator().manual_seed(self.seed * 1000 + i)
            thread = threading.Thread(target=self._run, args=(gen,), daemon=True)
            thread.start()
            self.threads.append(thread)

    def _run(self, gen) -> None:
        while not self.stop.is_set():
            try:
                item = self.make(gen, self.chunk)
            except Exception as error:  # surfaces in get()
                item = error
            while not self.stop.is_set():
                try:
                    self.queue.put(item, timeout=0.5)
                    break
                except queue.Full:
                    continue

    def _next_chunk(self):
        if self.mode == "process":
            try:
                return next(self.it).data
            except Exception as error:
                text = error_text(error)
                if not any(sign in text for sign in FEEDER_GONE):
                    # an error inside make(), rebuilt by torch from its text: raised plain and printable (a
                    # soundfile error rebuilt that way could not even say its own message)
                    raise RuntimeError(f"{type(error).__name__}: {text}") from None
                self.log(f"  the batch worker processes stopped ({text[:100]}); switching to threads")
                self._stop_processes()
                self._start_threads(self.workers)
        began = time.monotonic()
        while True:
            try:
                item = self.queue.get(timeout=5.0)
                break
            except queue.Empty:
                waited = time.monotonic() - began
                if not any(thread.is_alive() for thread in self.threads) or waited > FEED_PATIENCE["thread"]:
                    raise RuntimeError(f"no batch from the {len(self.threads)} batch threads in {waited:.0f} s; "
                                       "the stage starts again") from None  # fmt: skip
        if isinstance(item, Exception):
            raise item
        return item

    def get(self):
        begin = time.time()
        n = max(1, int(self.size()))
        items, have = [], 0
        while have < n:
            item = self._next_chunk()
            items.append(item)
            have += self._count(item)
        batch = _take(_combine(items, self.device), n)
        self.waited += time.time() - begin
        return batch

    @property
    def kind(self) -> str:
        return "worker processes" if self.mode == "process" else ("worker threads" if self.threads[1:] else "thread")

    @staticmethod
    def _count(item) -> int:
        import torch

        first = item[0] if isinstance(item, tuple) else item
        return int(first.shape[0]) if isinstance(first, torch.Tensor) else len(first)

    def wait_share(self, reset: bool = True) -> float:
        share = self.waited / max(1e-6, time.time() - self.started)
        if reset:
            self.waited, self.started = 0.0, time.time()
        return share

    def drain(self) -> None:
        if self.queue is not None:
            while True:
                try:
                    self.queue.get_nowait()
                except queue.Empty:
                    break

    def _stop_processes(self) -> None:
        it, self.it = self.it, None
        if it is not None and hasattr(it, "_shutdown_workers"):
            with contextlib.suppress(Exception):  # workers already gone
                it._shutdown_workers()

    def close(self) -> None:
        """Stop every worker and wait for it: a thread killed mid-computation at exit aborts the program."""
        import torch

        self._stop_processes()
        self.stop.set()
        self.drain()
        for thread in self.threads:
            thread.join(timeout=60)
        self.threads = []
        if self.saved_threads is not None:
            torch.set_num_threads(self.saved_threads)
            self.saved_threads = None


class BatchSizer:
    """Find the batch that trains fastest on this card, instead of a fixed one. Starting from the stage's batch,
    it measures clips per second, doubles the batch while that keeps rising by more than 8 %, and keeps the
    fastest. Past that point a bigger batch only fills memory: the card is already busy and fewer, larger steps
    learn less per clip. On out-of-memory it goes back to the last batch that fit. ``--batch N`` fixes it."""

    def __init__(self, start: int, name: str, device, fixed: bool = False, cap: int = 2048, log=log,
                 gain: float = 1.08) -> None:  # fmt: skip
        self.size, self.name, self.cap, self.log, self.gain = start, name, cap, log, gain
        self.done = fixed or device.type != "cuda"
        self.best: tuple[int, float] | None = None
        self._reset()

    def _reset(self) -> None:
        self.warm, self.steps, self.clips, self.start = 0, 0, 0, None

    def tick(self, clips: int) -> None:
        """After every successful step, with the clips that step trained on."""
        if self.done or clips != self.size:
            return  # a batch built before the last resize says nothing about the size being measured
        if self.start is None:  # the first steps at a new size are warm-up (cuDNN autotuning, allocator)
            self.warm += 1
            if self.warm >= 5:
                self.start = time.time()
            return
        self.steps += 1
        self.clips += clips
        if self.steps < 25:
            return
        rate = self.clips / max(1e-6, time.time() - self.start)
        if self.best is None or rate > self.gain * self.best[1]:
            self.best = (self.size, rate)
            if self.size * 2 > self.cap:
                self._finish(f"batch {self.size} ({rate:.1f} clips/s), the cap")
            else:
                self.size *= 2
                self.log(f"{self.name}: {rate:.1f} clips/s at batch {self.size // 2}; trying {self.size}")
        else:
            self.size = self.best[0]
            self._finish(f"batch {self.size} is the fastest ({self.best[1]:.1f} clips/s); larger was not faster")
        self._reset()

    def _finish(self, why: str) -> None:
        import torch

        self.done = True
        free, total = torch.cuda.mem_get_info()
        self.log(f"{self.name}: {why}; GPU memory in use {(total - free) / 1e9:.0f} of {total / 1e9:.0f} GB")

    def out_of_memory(self) -> int:
        if self.best is not None and self.size > self.best[0]:
            self.size = self.best[0]  # the doubling did not fit: back to the last size that did
            self._finish(f"batch {self.size} (the next size did not fit)")
        else:
            self.size = max(1, int(self.size * 0.75))
            self.done = True
        self._reset()
        return self.size


def gpu_max() -> None:
    """The settings that let a Blackwell card run flat out: TF32 matmuls, cuDNN autotuning, high precision mode.
    And room kept for the libraries: PyTorch's allocator may take 95 % of the card, so cuFFT plans, cuBLAS and
    cuDNN workspaces (allocated beside it) never find it full; on a full card they fail with a plain
    RuntimeError ("CUFFT_ALLOC_FAILED") that no out-of-memory handler caught."""
    import torch

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
        with contextlib.suppress(Exception):
            torch.cuda.set_per_process_memory_fraction(0.95)
        with contextlib.suppress(Exception):  # a plan may hold card memory: the cache is kept small
            torch.backends.cuda.cufft_plan_cache.max_size = 256


#: what a CUDA library says when it ran out of card memory: an out-of-memory too, though not raised as one
OOM_SIGNS = ("out of memory", "CUFFT_ALLOC_FAILED", "CUBLAS_STATUS_ALLOC_FAILED", "CUDNN_STATUS_ALLOC_FAILED",
             "CUDNN_STATUS_NOT_ENOUGH_WORKSPACE", "cudaErrorMemoryAllocation")  # fmt: skip


def out_of_memory(error: BaseException) -> bool:
    """An out-of-memory error, also when a CUDA library (cuFFT, cuBLAS, cuDNN) ran out and said so as a plain
    RuntimeError."""
    import torch

    if isinstance(error, (torch.cuda.OutOfMemoryError, MemoryError)):
        return True
    return isinstance(error, RuntimeError) and any(sign in error_text(error) for sign in OOM_SIGNS)


def extract_archives(folder: Path, delete: bool = False) -> int:
    """Unpack every zip / tar under ``folder`` into ``folder/extracted/<name>`` once (a marker per archive)."""
    count = 0
    for archive in sorted(folder.rglob("*")):
        if archive.is_dir() or "extracted" in archive.relative_to(folder).parts:
            continue
        lower = archive.name.lower()
        if not lower.endswith((".zip", ".tar", ".tar.gz", ".tgz")):
            continue
        target = folder / "extracted" / re.sub(ARCHIVE_SUFFIX, "", archive.name)
        marker = target / ".extracted"
        if marker.exists():
            if delete:
                archive.unlink(missing_ok=True)  # already unpacked: the archive is only disk space
            continue
        size = archive.stat().st_size
        valid = zipfile.is_zipfile(archive) if lower.endswith(".zip") else tarfile.is_tarfile(archive)
        if not valid:
            log(f"{archive.name} is not a whole archive ({size / 1e6:.1f} MB); deleted, to be downloaded again")
            archive.unlink()
            continue
        free = shutil.disk_usage(folder).free
        if free < 1.1 * size + (1 << 28):  # unpacked, audio takes about what its archive takes
            log(f"!! {archive.name}: {size / 1e9:.1f} GB to unpack and {free / 1e9:.1f} GB free; kept, not unpacked")
            continue
        target.mkdir(parents=True, exist_ok=True)
        log(f"extracting {archive.name} ({size / 1e9:.2f} GB)")
        try:
            if lower.endswith(".zip"):
                with zipfile.ZipFile(archive) as handle:
                    bad = handle.testzip()
                    if bad is not None:
                        raise zipfile.BadZipFile(f"corrupt member {bad}")
                    handle.extractall(target)
            else:
                with tarfile.open(archive) as handle:
                    if hasattr(tarfile, "data_filter"):  # Python 3.10.12, 3.11.4, 3.12 and later
                        handle.extractall(target, filter="data")
                    else:  # before them the filter is not there, and asking for it deleted every good archive
                        handle.extractall(target, members=safe_members(handle, target))
            marker.write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
            count += 1
            if delete:
                archive.unlink()
        except Exception as error:
            shutil.rmtree(target, ignore_errors=True)
            if not isinstance(error, (tarfile.TarError, zipfile.BadZipFile, EOFError)):
                # the disk or the machine (ENOSPC, EIO), or this Python, not the archive: the file is kept
                log(f"!! could not extract {archive.name}: {type(error).__name__}: {str(error)[:80]}; kept")
                continue
            log(f"  could not extract {archive.name}: {type(error).__name__}: {str(error)[:80]}; deleted")
            archive.unlink(missing_ok=True)
            _stamp(archive).unlink(missing_ok=True)
    return count


def safe_members(handle, target: Path) -> list:
    """The members of a tar that may be unpacked under ``target`` on a Python without tarfile's data filter: plain
    files and folders whose path stays inside it, no links, no devices."""
    base = Path(target).resolve()
    keep = []
    for member in handle.getmembers():
        if not (member.isfile() or member.isdir()) or member.name.startswith(("/", "\\")):
            continue
        if ".." in Path(member.name).parts or not str((base / member.name).resolve()).startswith(str(base)):
            continue
        keep.append(member)
    return keep


# -------------------------------------------------------------------------------------------- hub --
def spread_over(items: list, key, count: int) -> list:
    """``count`` of ``items``, taken in turn from the groups ``key`` makes of them (in the order the groups first
    appear): every group is in what is picked before any group is there twice."""
    groups: dict = {}
    for item in items:
        groups.setdefault(key(item), []).append(item)
    picked, depth = [], 0
    while len(picked) < count and any(depth < len(group) for group in groups.values()):
        for group in groups.values():
            if depth < len(group) and len(picked) < count:
                picked.append(group[depth])
        depth += 1
    return picked


def spoken_take(path) -> bool:
    """True for a take in which a singer reads the words of a song and does not sing them. VocalSet has them
    for its singers (``.../excerpts/spoken/f1_row_spoken.wav``)."""
    path = Path(str(path))
    return path.parent.name.lower() == "spoken" or path.stem.lower().endswith("_spoken")


def prepared_records(root: Path, args=None) -> list[dict]:
    """Every clip the prepare stage accepted, with the folder its files are in: what the stages after it train
    on, pair and score. A singer's spoken take counts as speech here, whatever set it came in (VocalSet's were
    prepared as singing): it is drawn with the speech, it is never a take for the teacher to sing, and it is the
    one recording of a voice speaking that has the same voice singing next to it."""
    def vocal_there(folder: Path, stem: str) -> bool:  # what the stages read of a clip: its vocal
        try:
            return (folder / f"{stem}.vocal.wav").stat().st_size > 44
        except OSError:
            return False

    allowed = noncommercial(args) if args is not None else bool(TRAIN_ON_NONCOMMERCIAL[0])
    closed = {folder.replace("/", "_") for folder in NONCOMMERCIAL_FOLDERS}
    records, gone = [], 0
    for manifest in sorted((root / "prepared").rglob("manifest.json")):
        if manifest.parent.name in closed and not allowed:
            # a set licensed for non-commercial use, prepared by an earlier run (or one that allowed it): never
            # trained on unless this run allows it (until 2.9.2 whatever was on the disk was trained on)
            say_once(f"!! prepared/{manifest.parent.name}: licensed for non-commercial use only; left out "
                     "(--train-on-noncommercial takes it)")  # fmt: skip
            continue
        try:
            data = json.loads(manifest.read_text())
            clips = list(data["clips"])
        except (OSError, ValueError, KeyError, TypeError):
            say_once(f"!! prepared/{manifest.parent.name}: its manifest does not read; its clips are left out "
                     "until the prepare stage writes it again")  # fmt: skip
            continue
        for clip in clips:
            if not clip.get("accepted"):
                continue
            if not vocal_there(manifest.parent, Path(clip.get("path", "")).stem):
                gone += 1  # its vocal is gone or empty (a disk cleaned, a copy cut short)
                continue
            record = {**clip, "dir": str(manifest.parent)}
            if spoken_take(clip.get("path", "")) and (clip.get("tags") or {}).get("domain") != "speech":
                record["tags"] = {**clip["tags"], "domain": "speech"}
            records.append(record)
    if gone:
        say_once(f"!! prepared: {gone} accepted clips whose vocal is gone are left out")
    return records


#: whether this run trains on the sets licensed for non-commercial use (set by main from its arguments)
TRAIN_ON_NONCOMMERCIAL = [False]
#: lines already said once in this process
SAID: set = set()


def say_once(line: str) -> None:
    if line not in SAID:
        SAID.add(line)
        log(line)


def hub_api():
    tok = token()
    if not tok:
        return None
    from huggingface_hub import HfApi

    return HfApi(token=tok)


def repo_missing(error: BaseException) -> bool:
    """The Hub says the repo is not there (or not there for this token): a new run, nothing to pull."""
    try:
        from huggingface_hub.errors import RepositoryNotFoundError
    except ImportError:  # an older huggingface_hub
        from huggingface_hub.utils import RepositoryNotFoundError
    return isinstance(error, RepositoryNotFoundError)


def checkpoint_files(root: Path, size: str, backups: bool = True) -> list[tuple[Path, str]]:
    """``(file on disk, path on the Hub)`` of every checkpoint, each followed by its backup; then ``best.pt``,
    the averaged weights that scored best on held-out clips, ``voice.pt``, the averaged weights whose highs are
    locked (2.9.7), and ``contender.pt``, the best weights the lock turned away (2.9.8; each a kept copy itself:
    they have no backup)."""
    files = [
        (root / "codec" / "codec.pt", "checkpoints/codec/codec.pt"),
        (root / "refiner" / "refiner.pt", "checkpoints/refiner/refiner.pt"),
        (root / "air" / "air.pt", "checkpoints/air/air.pt"),
        (root / "runs" / size / "latest.pt", f"checkpoints/runs/{size}/latest.pt"),
    ]
    best = (root / "runs" / size / "best.pt", f"checkpoints/runs/{size}/best.pt")
    lock = (root / "runs" / size / "voice.pt", f"checkpoints/runs/{size}/voice.pt")
    contender = (root / "runs" / size / "contender.pt", f"checkpoints/runs/{size}/contender.pt")
    if not backups:
        return [*files, best, lock, contender]
    both = []
    for local, remote in files:
        both += [(local, remote), (backup_of(local), remote[:-3] + ".backup.pt")]
    return [*both, best, lock, contender]


def hub_pull(args) -> None:
    """Resume from the Hub: every checkpoint the repo holds that is newer (more steps) than the local one is
    downloaded, with its marker and the eval summary, so a fresh machine continues where the last one stopped."""
    api = hub_api()
    if api is None or not args.hf_repo or args.no_pull:
        return
    from huggingface_hub import hf_hub_download

    root = Path(args.root)
    try:
        files = set(api.list_repo_files(args.hf_repo))
    except Exception as error:
        if not repo_missing(error):
            # a timeout, a 429 or a 5xx: main() waits and tries again. Until 2.9.2 any fault here read as an empty
            # repo: the run started from nothing, and its first push wrote over the Hub's newer checkpoints and
            # squashed their history, which cannot be undone
            raise
        log(f"hub: nothing to pull ({args.hf_repo} does not exist yet, or this token cannot see it)")
        return
    cache = root / "hf" / "pull"
    sides: dict[str, dict] = {}

    def remote_meta_of(remote: str) -> dict:
        side = remote[:-3] + ".json"
        if side not in files:
            return {"step": 0, "hours": 0.0}
        if side not in sides:
            got = hf_hub_download(args.hf_repo, side, token=token(), local_dir=str(cache))
            sides[side] = json.loads(Path(got).read_text())
        return sides[side]

    # a singing model goes with the content units it learned on: the codec comes from the Hub when the model the
    # run goes on from (the Hub's or this machine's, whichever has more steps) was trained on the units of the
    # Hub's codec and not on those of the codec here (a disk kept from an earlier session, a refit). A codec of
    # the pretrained backend is always step 1: compared by steps alone, the one here was kept (2.9.2)
    model = f"checkpoints/runs/{args.size}/latest.pt"
    here = checkpoint_meta(root / "runs" / args.size / "latest.pt")
    there = remote_meta_of(model) if model in files else {"step": -1}
    trained_on = (there if there.get("step", -1) > here.get("step", -1) else here).get("units_id")
    pulled = 0
    for local, remote in checkpoint_files(root, args.size):
        if remote not in files:
            continue
        remote_meta = remote_meta_of(remote)
        local_meta = checkpoint_meta(local)
        newer = not local.exists() or (local_meta.get("step", 0) < remote_meta.get("step", 0)
                                        and remote_meta.get("step", 0) > local_meta.get("supersedes", -1))  # fmt: skip
        units = (
            remote == "checkpoints/codec/codec.pt" and trained_on is not None and local.exists()
            and local_meta.get("units_id") != trained_on and remote_meta.get("units_id") == trained_on
        )  # fmt: skip
        if not newer and not units:
            continue
        if units:
            log("hub: the singing model learned on the content units of the Hub's codec.pt, not on this one's: the "
                "Hub's comes in its place")  # fmt: skip
        log(f"hub: pulling {remote} (step {remote_meta.get('step')}, {remote_meta.get('hours', 0):.1f} h, saved "
            f"{remote_meta.get('saved', '?')} by helix-lm {remote_meta.get('version', 'before 2.9.2')})")  # fmt: skip
        got = Path(hf_hub_download(args.hf_repo, remote, token=token(), local_dir=str(cache)))
        local.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(got), str(local))
        local.with_suffix(".json").write_text(json.dumps(remote_meta))
        pulled += 1
    pull_pairs(args, root, files,
               lambda name: hf_hub_download(args.hf_repo, name, token=token(), local_dir=str(cache)))  # fmt: skip
    for name in ("codec", "refiner", "air", "teacher", "no-teacher", "train", "eval"):
        if f"markers/{name}" in files and not (root / "markers" / name).exists():
            got = Path(hf_hub_download(args.hf_repo, f"markers/{name}", token=token(), local_dir=str(cache)))
            (root / "markers").mkdir(parents=True, exist_ok=True)
            shutil.move(str(got), str(root / "markers" / name))
    for name in ("eval/summary.json", "eval/listen.json"):  # the scores, and the story of the listenings (2.9.7)
        if name in files and not (root / name).exists():
            got = Path(hf_hub_download(args.hf_repo, name, token=token(), local_dir=str(cache)))
            (root / "eval").mkdir(parents=True, exist_ok=True)
            shutil.move(str(got), str(root / name))
    log(f"hub: {pulled} checkpoint(s) pulled from https://huggingface.co/{args.hf_repo}")


def model_card(root: Path, args) -> str:
    rows = []
    for stage in STAGES:
        marker = root / "markers" / stage
        rows.append(f"| {stage} | {'done ' + marker.read_text().strip() if marker.exists() else 'pending'} |")
    checkpoints = []
    for local, remote in checkpoint_files(root, args.size, backups=False):
        if local.exists():
            meta = checkpoint_meta(local)
            try:
                size_gb = local.stat().st_size / 1e9
            except OSError:  # replaced this instant
                continue
            checkpoints.append(
                f"| `{remote}` | {meta.get('step', 0):,} | {meta.get('hours', 0.0):.1f} h | {size_gb:.2f} GB |"
            )
    summary = root / "prepared" / "summary.json"
    data = json.loads(summary.read_text()) if summary.exists() else {}
    evals = root / "eval" / "summary.json"
    results = json.loads(evals.read_text()) if evals.exists() else {}
    import helix_lm

    restricted = [f for f in NONCOMMERCIAL_FOLDERS if f in data.get("sources", [])]
    pretrained = checkpoint_meta(root / "codec" / "codec.pt").get("backend") == "pretrained"
    made_of = (
        [
            "## What is inside",
            "",
            "Frames are a 100-band log-mel spectrogram at 93.75 a second. `checkpoints/codec/codec.pt` holds the",
            "parts that were not trained here, with the content units fitted on this run's audio:",
            "",
            "* the vocoder: [BigVGAN v2](https://huggingface.co/nvidia/bigvgan_v2_24khz_100band_256x), 24 kHz,",
            "  100 bands (Copyright (c) 2024 NVIDIA CORPORATION, MIT licence);",
            "* the content model: nine layers of [HuBERT base](https://huggingface.co/facebook/hubert-base-ls960)",
            "  (Meta, Apache-2.0).",
            "",
            f"`checkpoints/runs/{args.size}/best.pt` is the model: the averaged weights the end of training handed",
            "on. `voice.pt` is the averaged weights whose scores are locked while training goes on (weights are",
            "kept over them only when none of their scores on held-out singers falls and one rises;",
            "`eval/listen.json` has every listening). `latest.pt` is the state training goes on from.",
            "",
        ]
        if pretrained
        else []
    )
    pairs = kept_pairs(root)
    taught_by = (
        [
            "",
            f"{len(pairs)} of the conversion lessons are pairs of one take in two voices, made from those recordings",
            "by [SoulX-Singer-SVC](https://huggingface.co/Soul-AILab/SoulX-Singer) (Soul AI Lab, Apache-2.0) and",
            "checked for pitch, words, voice and consonants before use. In most of them, and in every other",
            "lesson, what the model is asked to produce is a recording. While this repo is private the pairs are",
            "kept in `teacher/`, so that a run going on from another machine does not make them again. They are",
            "real voices singing what those people never sang: for training, not for sharing.",
        ]
        if pairs
        else []
    )
    return "\n".join(
        [
            "---",
            "license: cc-by-nc-sa-4.0" if restricted else "license: apache-2.0",
            "library_name: helix-lm",
            "pipeline_tag: audio-to-audio",
            "tags:",
            "- singing-voice-synthesis",
            "- svs",
            "- voice-conversion",
            "- zero-shot-voice-cloning",
            "- tristream",
            "- anansi",
            "- helix-lm",
            "---",
            "",
            "# TriStream-V2-SVS",
            "",
            f"TriStream-2 `{args.size}` singing voice synthesis and conversion, trained by the helix-lm",
            f"{helix_lm.__version__} molab program (`python -m helix_lm.scripts.tristream_molab`).",
            "This repository is the live state: pushed on a schedule while training runs and pulled back on",
            "restart, so a stopped run",
            "continues from here. Nothing here is a finished model until the `eval` row says done.",
            "",
            "## Status",
            "",
            "| stage | state |",
            "|---|---|",
            *rows,
            "",
            "## Checkpoints",
            "",
            "| file | steps | hours trained | size |",
            "|---|---|---|---|",
            *(checkpoints or ["| none yet | | | |"]),
            "",
            *made_of,
            "## Data",
            "",
            f"Prepared: {data.get('hours', 0):.1f} h accepted over {data.get('accepted', 0)} clips",
            f"from {data.get('sources', [])}. Singing and speech are sampled by domain share (speech share annealed",
            f"{args.speech_share_start:.0%} -> {args.speech_share_end:.0%}), never by corpus size.",
            "Sources: VocalSet and Emilia-YODAS speech (both CC BY 4.0) plus the uploads folder.",
            (
                f"This run also trained on {' and '.join(NONCOMMERCIAL_NAMES[f] for f in restricted)}: "
                "**the model is not for commercial use**, and is shared under CC BY-NC-SA 4.0."
                if restricted
                else "Sets licensed for non-commercial use were left out of training."
            ),
            *(["The ACE sets are renditions by a singing synthesizer (ACE Studio), not recordings of people: they "
               f"are held to {float(getattr(args, 'ace_share', 0.25)):.0%} of the sung clips drawn, and none of "
               "their voices is among the voices the model is scored on."]
              if any(f.startswith("raw/ace-") for f in restricted) else []),  # fmt: skip
            *taught_by,
            "",
            "## Evaluation",
            "",
            "```json",
            json.dumps(results, indent=1) if results else "{}",
            "```",
            "",
            "## Use",
            "",
            "```bash",
            "pip install 'helix-lm[music]'",
            f"helix music swap song.wav reference.wav --out out.wav --root <folder with codec/ and runs/{args.size}/>",
            "```",
            "",
            "A voice is a person's. Convert into a voice only with the consent of whose voice it is, and say that",
            "a recording was made this way when you share it. Outputs pass through the fail-safe loop",
            "(docs/TRISTREAM.md section 12) and carry a report naming what was done. When the reference is speech,",
            "say so (`--reference-kind spoken`): the key the melody is moved to depends on it.",
        ]
    )


def push_snapshot(root: Path, size: str) -> tuple[Path, list[tuple[Path, str]]] | None:
    """Hard links of every checkpoint (and its sidecar) in a folder of their own under ``root/push``: an upload
    in the background reads these while training replaces the real files. Each push has its own folder, so a
    stalled upload left behind never has its files taken away by the next one. None on a disk without hard
    links."""
    folder = root / "push" / f"{time.time():.3f}"
    files = []
    try:
        for local, remote in checkpoint_files(root, size):
            for path, name in ((local, remote), (local.with_suffix(".json"), remote[:-3] + ".json")):
                if path.exists():
                    link = folder / name
                    link.parent.mkdir(parents=True, exist_ok=True)
                    os.link(path, link)
                    files.append((link, name))
    except OSError:
        shutil.rmtree(folder, ignore_errors=True)
        return None
    return folder, files


def push_files(root: Path, size: str) -> list[tuple[Path, str]]:
    files = []
    for local, remote in checkpoint_files(root, size):
        for path, name in ((local, remote), (local.with_suffix(".json"), remote[:-3] + ".json")):
            if path.exists():
                files.append((path, name))
    return files


def remote_size(info) -> int:
    """The size of a file on the Hub from its listing entry (a large file's real size is in its ``lfs`` part)."""
    lfs = getattr(info, "lfs", None)
    size = (lfs.get("size") if isinstance(lfs, dict) else getattr(lfs, "size", None)) if lfs else None
    return int(size or getattr(info, "size", 0) or 0)


def remote_sha256(info) -> str | None:
    """The sha256 of a large file on the Hub from its listing entry, when the listing gives one."""
    lfs = getattr(info, "lfs", None)
    found = (lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)) if lfs else None
    return str(found) if found else None


def push_problem(api, repo: str, files: list[tuple[Path, str]], sums: dict | None = None) -> str | None:
    """None when every checkpoint just pushed is on the Hub with the size it has on disk, and with the sha256
    the upload computed when the listing gives one (every checkpoint of a model has the same size, so an older
    file passed a check of sizes alone), else what is wrong."""
    want = {name: path.stat().st_size for path, name in files if name.endswith(".pt") and path.exists()}
    if not want:
        return None
    try:
        infos = {info.path: info for info in api.get_paths_info(repo, list(want))}
    except Exception as error:
        return f"the pushed files could not be checked ({type(error).__name__}: {error_text(error)[:60]})"
    for name, size in want.items():
        info = infos.get(name)
        have = remote_size(info) if info is not None else 0
        if have != size:
            return f"{name} has {have:,} bytes on the Hub and {size:,} on disk"
        theirs, ours = remote_sha256(info), (sums or {}).get(name)
        if theirs and ours and theirs != ours:
            return f"{name} on the Hub is not the file pushed (sha256 {theirs[:12]} there, {ours[:12]} here)"
    return None


def hub_ahead(api, repo: str, root: Path, files: list[tuple[Path, str]], size: str | None = None) -> str | None:
    """What the Hub holds further on than this machine: a checkpoint whose sidecar there counts more steps than
    the one about to replace it (a second machine on the same repo, or a run that started behind the Hub), or a
    codec with other content units than the Hub's while the Hub's singing model learned on the Hub's and no model
    of this machine replaces it. None when nothing is. Raises when the Hub's sidecars cannot be read: a push that
    cannot check does not write. A sidecar may say it ``supersedes`` a step (a stage that went back to its backup
    after its loss blew up): the Hub's file up to that step is then not further on."""
    sides = {name: path for path, name in files if name.startswith("checkpoints/") and name.endswith(".json")}
    if not sides:
        return None
    models = {name.rsplit("/", 1)[0] + "/latest.json" for name in sides if name.startswith("checkpoints/runs/")}
    if size:  # the Hub's singing model, also when this push carries none (the units stage)
        models.add(f"checkpoints/runs/{size}/latest.json")
    asked = sorted(set(sides) | models)
    there = {info.path for info in api.get_paths_info(repo, asked)}

    def theirs_of(name: str) -> dict:
        got = api.hf_hub_download(repo, name, local_dir=str(root / "hf" / "ahead"))
        return json.loads(Path(got).read_text())

    theirs = {name: theirs_of(name) for name in asked if name in there}
    ours = {name: json.loads(path.read_text()) for name, path in sides.items()}
    for name, mine in ours.items():
        if name not in theirs:
            continue
        step = int(theirs[name].get("step", 0))
        if step > int(mine.get("step", 0)) and step > int(mine.get("supersedes", -1)):
            return (f"{name}: step {step} on the Hub (saved {theirs[name].get('saved', '?')}), {mine.get('step', 0)} "
                    "here")  # fmt: skip
    codec = "checkpoints/codec/codec.json"
    if codec in ours and codec in theirs:
        mine_units, hub_units = ours[codec].get("units_id"), theirs[codec].get("units_id")
        if mine_units and hub_units and mine_units != hub_units:
            hub_models = [n for n in theirs if n.startswith("checkpoints/runs/") and n.endswith("latest.json")
                          and theirs[n].get("units_id") == hub_units]  # fmt: skip
            replaced = [n for n in hub_models if ours.get(n, {}).get("units_id") == mine_units]
            if len(replaced) < len(hub_models):
                return (f"{codec}: its content units ({mine_units}) are not the Hub's ({hub_units}), and the Hub's "
                        "singing model learned on the Hub's")  # fmt: skip
    return None


def safe_model_card(root: Path, args) -> str:
    """The model card; a short one when the full card cannot be written (a cut-short summary.json once made
    every push fail)."""
    try:
        return model_card(root, args)
    except Exception as error:
        log(f"hub: the model card could not be written ({type(error).__name__}: {error_text(error)[:80]}); a "
            "short one goes instead")  # fmt: skip
        return (f"# TriStream-V2-SVS\n\nThe live state of a TriStream-2 `{getattr(args, 'size', '?')}` training run "
                "(the full page could not be written this time; it comes back with the next push).\n")


def seconds_since(when) -> float:
    """Seconds from ``when`` (a datetime, UTC when it does not say) to now; 0 when it cannot be read."""
    from datetime import datetime, timezone

    try:
        if isinstance(when, str):
            when = datetime.fromisoformat(when.replace("Z", "+00:00"))
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        return time.time() - when.timestamp()
    except Exception:
        return 0.0


def free_old_versions(api, repo: str, keep=(), older_than: float | None = None) -> int:
    """Delete for good the stored files that no branch, tag or pull request of ``repo`` holds any more; the bytes
    freed. A push replaces the checkpoints and the history is squashed to one commit, but the Hub keeps every
    earlier version of every file and counts it against the owner's storage: in the B300 run of 2.9.2 the repo
    held 32 GB of files and 98 GB in all, and from then on every push was refused (the storage was full).

    Left alone: a file pushed less than ``older_than`` seconds ago (FREE_AFTER_SECONDS; another machine may be
    about to commit it), the files whose sha256 is in ``keep`` (the push under way), and everything when one file
    the repo holds now is not among the stored ones (a listing that is not read right deletes nothing). Never
    raises: a push goes ahead whether this freed anything or not."""
    lister, remover = getattr(api, "list_lfs_files", None), getattr(api, "permanently_delete_lfs_files", None)
    if lister is None or remover is None:  # a huggingface_hub before 0.25 has neither
        return 0
    older_than = FREE_AFTER_SECONDS if older_than is None else older_than
    try:
        heads = ["main"]
        try:
            refs = api.list_repo_refs(repo, include_pull_requests=True)
            found = {ref.target_commit for kind in ("branches", "tags", "converts", "pull_requests")
                     for ref in (getattr(refs, kind, None) or [])}  # fmt: skip
            heads = sorted(found) or heads
        except Exception as error:
            log(f"hub: the repo's branches could not be listed ({type(error).__name__}); main only")
        live = set()
        for head in heads:
            for sibling in api.repo_info(repo, revision=head, files_metadata=True).siblings or []:
                lfs = getattr(sibling, "lfs", None)
                if not lfs:
                    continue
                sha = lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)
                if not sha:
                    log(f"hub: old versions not deleted ({sibling.rfilename} has no sha256 in the listing)")
                    return 0
                live.add(sha)
        stored = list(lister(repo))
        unseen = live - {f.file_oid for f in stored}
        if unseen:
            log(f"hub: old versions not deleted ({len(unseen)} of the files in the repo are not among the stored "
                "ones: this listing is not read right)")  # fmt: skip
            return 0
        keep = set(keep)
        old = [f for f in stored
               if f.file_oid not in live and f.file_oid not in keep and seconds_since(f.pushed_at) >= older_than]
        if not old:
            return 0
        freed = sum(int(f.size or 0) for f in old)
        remover(repo, old)
        log(f"hub: {len(old)} old versions of files the repo no longer holds deleted for good ({freed / 1e9:.1f} GB "
            "of storage freed)")  # fmt: skip
        return freed
    except Exception as error:
        log(f"hub: old versions not deleted ({type(error).__name__}: {error_text(error)[:80]})")
        return 0


def push_now(args, root: Path, reason: str, files: list[tuple[Path, str]], snapshot: Path | None = None) -> bool:
    """One push: the model card, the markers, the manifests, the eval and ``files``. Nothing is written when
    the Hub holds a checkpoint further on than this machine's (:func:`hub_ahead`). The history is squashed only
    after the checkpoints were found on the Hub with their sizes and hashes. Old versions of the files are deleted
    before the push, after an attempt that failed and after the squash (:func:`free_old_versions`), so that the
    storage they fill cannot refuse it. Never raises."""
    global LAST_PUSH
    try:
        from huggingface_hub import CommitOperationAdd

        api = hub_api()
        try:
            api.create_repo(args.hf_repo, exist_ok=True, private=not args.public)
        except Exception as error:  # a token that may write but not create: the repo exists, carry on
            log(f"hub: create_repo skipped ({type(error).__name__})")
        try:
            ahead = hub_ahead(api, args.hf_repo, root, files, getattr(args, "size", None))
        except Exception as error:
            ahead = (f"the Hub's checkpoints could not be compared with these ({type(error).__name__}: "
                     f"{error_text(error)[:60]})")  # fmt: skip
        if ahead:
            LAST_PUSH = 0.0
            PUSH_REFUSED.append(ahead)
            log(f"!! hub: not pushed, so as not to write over what the Hub holds: {ahead}")
            return False
        PUSH_REFUSED.clear()
        ops = [CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=safe_model_card(root, args).encode())]
        small = list((root / "markers").glob("*")) + list((root / "eval").glob("*.json"))
        small += list((root / "eval" / "blind").glob("*"))  # the head-to-head's blind listen (2.9.6)
        small += list((root / "prepared").rglob("manifest.json")) + list((root / "prepared").glob("summary.json"))
        small += [p for p in (root / "data_found.json", root / "codec" / "audit.json") if p.exists()]
        for path in small:
            if path.is_file():
                ops.append(CommitOperationAdd(path_in_repo=str(path.relative_to(root)), path_or_fileobj=str(path)))
        big = [CommitOperationAdd(path_in_repo=name, path_or_fileobj=str(path)) for path, name in files]
        ops += big
        sums = {}
        for op in big:
            with contextlib.suppress(Exception):
                sums[op.path_in_repo] = op.upload_info.sha256.hex()
        # the old versions go first: with the history squashed nothing points at them, and they fill the storage
        # (with --no-squash the history keeps them, and they stay)
        tidy = not args.no_squash
        if tidy:
            free_old_versions(api, args.hf_repo, keep=sums.values())
        for attempt in range(3):
            try:
                api.create_commit(
                    args.hf_repo, operations=ops, commit_message=f"{reason} {time.strftime('%Y-%m-%d %H:%M')}"
                )
                break
            except Exception as error:
                log(f"hub: push attempt {attempt + 1} failed ({type(error).__name__}: {error_text(error)[:80]})")
                if attempt < 2:
                    if tidy:  # a full storage refuses a push: what can go, goes before the next attempt
                        free_old_versions(api, args.hf_repo, keep=sums.values())
                    time.sleep(30 * (attempt + 1))
        else:
            LAST_PUSH = 0.0  # tried again with the next checkpoint
            return False
        problem = push_problem(api, args.hf_repo, files, sums)
        if problem:
            log(f"!! hub: {problem}; the history is kept as it is and the push is tried again")
            LAST_PUSH = 0.0
            return False
        if not args.no_squash:
            try:
                api.super_squash_history(args.hf_repo)
                free_old_versions(api, args.hf_repo, keep=sums.values())  # the files this push replaced
            except Exception as error:
                log(f"hub: history not squashed ({type(error).__name__}: {error_text(error)[:80]})")
        LAST_PUSH = time.time()
        log(f"hub: pushed ({reason}) to https://huggingface.co/{args.hf_repo}, checked")
        return True
    except Exception as error:
        LAST_PUSH = 0.0
        log(f"hub: push failed ({type(error).__name__}: {error_text(error)[:100]}); the run continues")
        return False
    finally:
        if snapshot is not None:
            shutil.rmtree(snapshot, ignore_errors=True)
            with contextlib.suppress(OSError):  # the pushes' folder, when no other push holds one there
                snapshot.parent.rmdir()


#: when the push in the background started (time.monotonic())
PUSH_STARTED = [0.0]
#: why the last push was refused (the Hub holds a state further on than this machine), when it was
PUSH_REFUSED: list = []
#: pushes in the background given up on: an upload that never returned
STALLED: list = []


def finish_push(timeout: float | None = None) -> bool:
    """Wait for a push still going in the background (before a forced push, and before the program ends), until
    PUSH_WAIT_SECONDS after it started at most. The library's uploads have no timeout of their own: until 2.9.2 a
    stalled one held every later push, and the end of the run, for ever. One still going then is left behind
    (the next push uploads from the files themselves). True when nothing is still going."""
    global PUSHING
    thread = PUSHING
    if thread is not None and thread.is_alive():
        if timeout is None:
            timeout = max(60.0, PUSH_WAIT_SECONDS - (time.monotonic() - PUSH_STARTED[0]))
        log("hub: waiting for the push in the background to finish")
        thread.join(timeout)
        if thread.is_alive():
            log(f"!! hub: the push in the background has not finished after "
                f"{(time.monotonic() - PUSH_STARTED[0]) / 60:.0f} minutes; it is left behind and the next push "
                "goes without it")  # fmt: skip
            STALLED.append(thread)
            PUSHING = None
            return False
    PUSHING = None
    return True


def hub_push(args, force: bool = False, reason: str = "checkpoint") -> bool:
    """Push the checkpoints and their backups, markers, manifests, eval and the model card; throttled to
    --push-every-hours unless forced; never raises (a failed push must not stop a run). A push on the schedule
    runs in the background on hard links of the checkpoints, so the GPU does not wait for an upload; a forced
    one (a stage's end, a stop, a failure) waits for it and runs here. What arrived is checked against the
    files on disk before the repo history is squashed to one copy of each file."""
    global LAST_PUSH, PUSHING
    if not args.hf_repo or not token():
        return False
    if not force and time.time() - LAST_PUSH < args.push_every_hours * 3600:
        return False
    root = Path(args.root)
    if force or getattr(args, "push_in_foreground", False):
        finish_push()
        return push_now(args, root, reason, push_files(root, args.size))
    if PUSHING is not None and PUSHING.is_alive():
        running = (time.monotonic() - PUSH_STARTED[0]) / 60
        if running * 60 < PUSH_WAIT_SECONDS:
            log(f"hub: the push before is still on its way ({running:.0f} min); this checkpoint goes with the next")
            return False
        log(f"!! hub: the push in the background has run {running:.0f} minutes; it is left behind and this "
            "checkpoint goes in a push of its own")  # fmt: skip
        STALLED.append(PUSHING)
        PUSHING = None
    taken = push_snapshot(root, args.size)
    if taken is None:
        return push_now(args, root, reason, push_files(root, args.size))
    folder, files = taken
    LAST_PUSH = time.time()  # the schedule counts from the start of a push
    PUSH_STARTED[0] = time.monotonic()
    PUSHING = threading.Thread(target=push_now, args=(args, root, reason, files, folder), daemon=True,
                               name="hub-push")  # fmt: skip
    PUSHING.folder = folder
    PUSHING.start()
    return True


def push_patiently(args, reason: str, waits: tuple = (120.0, 600.0)) -> bool:
    """A forced push, tried again after each of ``waits`` while it does not go through: the push after the last
    step of training is the one the evaluation and the owner count on."""
    pushed = hub_push(args, force=True, reason=reason)
    for wait in waits:
        if pushed or not (args.hf_repo and token()) or stop_asked() or PUSH_REFUSED:
            break
        log(f"!! hub: the push ({reason}) did not go through; tried again in {wait / 60:.0f} min")
        if pause(wait):
            break
        pushed = hub_push(args, force=True, reason=reason)
    return pushed


def mark(root: Path, stage: str) -> None:
    (root / "markers").mkdir(parents=True, exist_ok=True)
    (root / "markers" / stage).write_text(time.strftime("%Y-%m-%d %H:%M:%S"))


# ------------------------------------------------------------------------------------------ check --
def set_environment(root: Path | None = None) -> None:
    """Settings that have to be in place before the libraries that read them are loaded: where the Hub keeps its
    files, its fast transfer path, and an allocator that does not fragment while the batch size is being found.
    A value already set is left alone."""
    if root is not None:
        os.environ.setdefault("HF_HOME", str(root / "hf"))
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")  # measured: 138 MB/s against 14 MB/s on one connection
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    more_open_files()


def more_open_files(want: int = 1 << 16) -> None:
    """The soft limit on open files raised toward the hard one. Newer container runtimes start a process with
    1,024; the batch workers pass every chunk through a file descriptor, and the Hub's transfers, the pinned
    memory and the card hold their own, so a busy step could run out ("Too many open files")."""
    try:
        import resource

        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        target = want if hard == resource.RLIM_INFINITY else min(want, hard)
        if soft != resource.RLIM_INFINITY and soft < target:
            resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
    except (ImportError, ValueError, OSError):
        pass  # not on this system, or not allowed: the feeder falls back to threads if it runs out


def machine() -> dict:
    """CPU cores, RAM and shared memory this process may use (GB): in a container, its share of the host (its
    cgroup's limits), not the host's own numbers, which /proc shows."""
    ram = 0.0
    try:
        with open("/proc/meminfo") as handle:
            for line in handle:
                if line.startswith("MemTotal:"):
                    ram = int(line.split()[1]) / 1e6
    except OSError:
        pass
    for limit in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            value = Path(limit).read_text().strip()
        except OSError:
            continue
        if value.isdigit() and int(value) < (1 << 60):  # "max", or v1's huge number: no limit
            ram = min(ram, int(value) / 1e9) if ram > 0 else int(value) / 1e9
        break
    return {"cores": usable_cores(), "ram_gb": ram, "shm_gb": shared_memory_gb()}


def disk_needed_gb(args, root: Path | None = None) -> float:
    """Disk the run still fills: each speech archive twice while it is unpacked and VocalSet, the prepared audio
    (16-bit at 24 kHz is 0.17 GB an hour), the checkpoints with their backups, the pretrained weights, and the
    teacher's weights (3.1 GB) and pairs (about 10 GB, and a tar of them on its way to the Hub). Less what of
    each is already under ``root``: a run going on from the Hub has pulled 25 to 30 GB of it, which until 2.9.2
    was asked for again, and a disk that fits stopped the run."""
    shards = emilia_shards(args.emilia_hours)
    teacher = teacher_on(args)

    def here(*patterns: str) -> float:
        total = 0
        for pattern in patterns if root is not None else ():
            for path in root.glob(pattern):
                with contextlib.suppress(OSError):
                    if path.is_file():
                        total += path.stat().st_size
        return total / 1e9

    # GTSinger (2.9.7): its 36 GB are in hf/gtsinger (raw/gtsinger holds second names for the same files), and
    # its 97 h of sung and spoken takes are prepared at the run's rate
    songs = noncommercial(args) and "gtsinger" not in getattr(args, "skip", [])
    # the ACE sets (2.9.8): the hours of them that are kept, as the sets hold them (16-bit at 48 kHz, kept as FLAC:
    # 0.17 GB an hour) and prepared at the run's rate; four shards of half a GB are on the disk while they are
    # unpacked
    ace = sum(ace_share(getattr(args, "ace_hours", 0.0) or 0.0) * info["hours"]
              for name, info in NONCOMMERCIAL_SOURCES.items()
              if info.get("parquet") and noncommercial(args) and source_taken(args, name))  # fmt: skip
    # M4Singer and OpenSinger (2.9.9): each one archive, on the disk beside what it unpacks to until it is deleted;
    # the unpacked takes stay (raw/<set> holds second names for them), and their hours are prepared
    archives = [info for name, info in NONCOMMERCIAL_SOURCES.items()
                if "drive" in info and noncommercial(args) and source_taken(args, name)
                and not (root is not None and (root / "raw" / name / ".fetched").exists())]  # fmt: skip
    people = sum(info["hours"] for name, info in NONCOMMERCIAL_SOURCES.items()
                 if "drive" in info and noncommercial(args) and source_taken(args, name))  # fmt: skip
    raw = max(0.0, 2.2 * shards + 6.0 + 0.17 * ace + (2.0 if ace else 0.0) - here("raw/**/*")) + (
        max(0.0, 36.0 - here("hf/gtsinger/**/*.wav")) if songs else 0.0) + sum(
        info["gb"] + info["unpacked_gb"] for info in archives)  # fmt: skip
    prepared = max(0.0, 0.18 * (shards * EMILIA_SHARD_HOURS + 12 + (97 if songs else 0) + ace + people)
                   - here("prepared/**/*.wav"))  # fmt: skip
    size = getattr(args, "size", "ts-765m")
    checkpoints = max(0.0, 40.0 - here("codec/*.pt", "refiner/*.pt", "air/*.pt", f"runs/{size}/*.pt"))
    weights = max(0.0, 3.0 + (3.1 if teacher else 0.0) - here("hf/hub/**/blobs/*"))
    # a pair is 12 s of sound, 0.58 MB: 12.9 GB for the 16,098 of a first plan with a tar on its way to the Hub,
    # and as much again for each such number asked for (--teacher-pairs)
    asked = max(16098, int(getattr(args, "teacher_pairs", 0) or 0))
    pairs = max(0.0, 12.9 * asked / 16098 - here("teacher/pairs/*.wav")) if teacher else 0.0
    return raw + prepared + checkpoints + weights + pairs


def speech_that_fits(args, root: Path, free_gb: float) -> float:
    """The most hours of speech, in whole archives, that the free disk takes with the rest of the run; 0 when not
    even one archive does."""
    import copy

    trial = copy.copy(args)
    for shards in range(emilia_shards(args.emilia_hours) - 1, 0, -1):
        trial.emilia_hours = shards * EMILIA_SHARD_HOURS
        if disk_needed_gb(trial, root) <= free_gb:
            return trial.emilia_hours
    return 0.0


def large_upload_test(api, repo: str) -> None:
    """12 MB of noise to the repo by the route a checkpoint takes (LFS, Xet), found there whole, then deleted:
    a storage quota or a broken large-file route shows at the check, not at the first checkpoint."""
    name = "markers/check.bin"
    data = os.urandom(12 << 20)
    api.upload_file(path_or_fileobj=data, path_in_repo=name, repo_id=repo,
                    commit_message="preflight check (a large file)")  # fmt: skip
    infos = list(api.get_paths_info(repo, [name]))
    arrived = remote_size(infos[0]) if infos else 0
    if arrived != len(data):
        raise OSError(f"the 12 MB test file is on the Hub with {arrived:,} bytes")
    with contextlib.suppress(Exception):
        api.delete_file(name, repo_id=repo, commit_message="preflight check done")


def card_test(device) -> None:
    """The kinds of work the stages do, once each on the card: a bf16 step with fused AdamW, the transforms, the
    batch augmentation and the pitch tracker. Seconds, against an error an hour into a stage."""
    import torch

    from helix_lm.audio.singing import estimate_f0
    from helix_lm.music.regularize import align_frames, augment_batch, shift_timbre

    net = torch.nn.Sequential(
        torch.nn.Conv1d(1, 8, 9, padding=4), torch.nn.GELU(), torch.nn.Conv1d(8, 1, 9, padding=4)
    ).to(device)
    optimizer = adamw(net.parameters(), 1e-3, device)
    wave = 0.1 * torch.randn(8, 1, 24000, device=device)
    with torch.autocast(device.type, dtype=torch.bfloat16):
        loss = (net(wave) - wave).pow(2).mean()
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    optimizer.step()
    heard, chosen = augment_batch(wave[:, 0], 24000, prob=1.0, return_chosen=True)
    faster = shift_timbre(heard, 1.15)
    pitch = estimate_f0(heard, 24000, frame_rate=100)
    lined = align_frames(pitch[:, :, None], 100, 1.15)
    for name, value in (("the loss", loss), ("the gradient", norm), ("the augmentation", heard), ("the shift", faster),
                        ("the pitch track", pitch), ("the alignment", lined)):  # fmt: skip
        if not bool(torch.isfinite(value).all()):
            raise RuntimeError(f"{name} is not a number")
    if heard.shape != wave[:, 0].shape or chosen.shape[0] != 8:
        raise RuntimeError("the augmentation changed the shape of the batch")
    card_test_2_9(device, heard)


def card_test_2_9(device, heard) -> None:
    """What 2.9 added, once on the card: the trunk's attention in bf16 (2.9.1 sent the kernel rows with every key
    masked, and the card's kernel answers NaN there), the production lessons, the pitch-corrected voice and the
    glitch repair (it made its counts on the CPU until 2.9.2)."""
    import torch

    from helix_lm.audio.data import synthetic_voice
    from helix_lm.music.effects import detect_glitches, repair_glitches
    from helix_lm.music.tristream import TriStreamConfig, TriStreamForSinging
    from helix_lm.music.vocal_fx import production_batch, tuned_batch

    with torch.random.fork_rng(devices=[torch.cuda.current_device()] if device.type == "cuda" else []):
        torch.manual_seed(0)
        config = TriStreamConfig.named("ts-tiny", trunk_streams=2, trunk_block=8, lookahead_frames=8, dropout=0.0,
                                       cfg_dropout=0.0, formant_invariance_weight=0.0)  # fmt: skip
        model = TriStreamForSinging(config).to(device).train()
        b, t = 2, 48
        batch = {"source": torch.randn(b, t, config.source_dim, device=device) * 0.3,
                 "noise": torch.randn(b, t, 34, device=device) * 0.3,
                 "frames": torch.randn(b, t, config.frame_dim, device=device),
                 "phonemes": torch.full((b, 1), -1, device=device),
                 "speaker": torch.randn(b, config.speaker_dim, device=device), "mask_all": True}  # fmt: skip
        with torch.autocast(device.type, dtype=torch.bfloat16):
            trunk = model(dict(batch))["total"]
        trunk.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        with torch.no_grad():  # and in full precision, as the evaluation and conversion run it
            trunk = torch.stack([trunk.float(), model(dict(batch))["total"].float()])
        produced, chosen = production_batch(heard, 24000, 1.0, frame_rate=93.75, return_chosen=True)
        tuned = tuned_batch(heard, 24000, 1.0, frame_rate=93.75)
        voice = 0.5 * synthetic_voice(1.0, 24000, f0=220.0, seed=3).to(device)
        voice[12000:12360] = 0.0  # a dropout
        voice[6000] += 0.8  # and a click
        mended = repair_glitches(voice, 24000, detect_glitches(voice, 24000))
    gradient = torch.stack([g.float().norm() for g in grads])
    checks = (("the trunk's loss in bf16", trunk), ("the trunk's gradient", gradient),
              ("the production lesson", produced), ("the pitch-corrected voice", tuned), ("the glitch repair", mended))
    for name, value in checks:  # fmt: skip
        if not bool(torch.isfinite(value).all()):
            raise RuntimeError(f"{name} is not a number on this card")
    if produced.shape != heard.shape or tuned.shape != heard.shape or mended.shape != voice.shape:
        raise RuntimeError("the production lessons or the glitch repair changed the length of a clip")
    if mended.device.type != device.type:
        raise RuntimeError("the glitch repair handed its clip back on another device")


def mp3_problem(sample_rate: int) -> str | None:
    """None when this install reads MP3 (the speech clips are MP3), else what to do about it."""
    import tempfile

    import torch

    from helix_lm.audio.data import read_wave

    try:
        import soundfile
    except ImportError:
        return "soundfile is not installed (pip install soundfile)"
    if "MP3" not in soundfile.available_formats():
        return "this soundfile cannot read MP3 (pip install -U soundfile brings a libsndfile that can)"
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "check.mp3"
        tone = (0.3 * torch.sin(torch.arange(sample_rate) * 2 * math.pi * 220 / sample_rate)).numpy()
        try:
            soundfile.write(str(path), tone, sample_rate, format="MP3")
            back = read_wave(path, sample_rate)
        except Exception as error:
            return f"an MP3 written here could not be read back ({type(error).__name__}: {str(error)[:60]})"
        if abs(back.shape[-1] - sample_rate) > sample_rate // 5 or float(back.abs().max()) < 0.05:
            return "an MP3 written here came back wrong"
    return None


def first_bytes(url: str, count: int = 1 << 20) -> tuple[int, float]:
    """``(bytes read, seconds)`` of a ranged read of the start of ``url``: the route works and how fast it is."""
    import urllib.request

    began = time.time()
    request = urllib.request.Request(
        url, headers={"Range": f"bytes=0-{count - 1}", "User-Agent": "helix-lm tristream_molab"}
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        got = len(response.read(count))  # a server that ignores the range would send the whole 3 GB file
    return got, max(1e-3, time.time() - began)


def rehearse(args) -> None:
    """Every training stage for a few seconds on made-up voices in a scratch folder: the model at its real size,
    the discriminators on from the first step, a save, and a resume from that save; then a conversion and the
    evaluation with what was trained. An error that only this card or this install shows (a tensor on the wrong
    device, a type under bf16, an optimizer state that will not load) shows now, in about three minutes, not
    after the downloads and the prepare stage, and not in the evaluation after the last hour of training."""
    import copy

    import torch

    from helix_lm.audio.data import synthetic_voice, write_wave

    scratch = Path(args.root) / "rehearsal"
    shutil.rmtree(scratch, ignore_errors=True)
    rate = args.sample_rate
    pretrained = backend_of(args) == "pretrained"  # settled before the copy below, so the rehearsal uses it too

    def voice(seconds: float, f0: float, seed: int) -> torch.Tensor:
        wave = synthetic_voice(seconds, rate, f0=f0, seed=seed)
        edge = int(0.05 * rate)
        wave[:edge] *= torch.linspace(0, 1, edge)
        wave[-edge:] *= torch.linspace(1, 0, edge)
        return 0.5 * torch.cat([wave, torch.zeros(int(0.3 * rate))])  # the voice stops: the room can be measured

    for singer in range(8):
        for take in range(3):
            path = scratch / "raw" / "vocalset" / "FULL" / f"s{singer}" / "belt" / f"s{singer}_take_{take}.wav"
            path.parent.mkdir(parents=True, exist_ok=True)
            write_wave(path, voice(3.0 + take, 110.0 * 1.28**singer, 10 * singer + take), rate)
        said = scratch / "raw" / "vocalset" / "FULL" / f"s{singer}" / "excerpts" / "spoken"
        said.mkdir(parents=True, exist_ok=True)
        said = said / f"s{singer}_row_spoken.wav"
        write_wave(said, voice(3.0, 80.0 * 1.2**singer, 200 + singer), rate)  # the same singer, reading the words
    spoken = scratch / "raw" / "emilia-yodas" / "extracted" / "EN-B000000"
    spoken.mkdir(parents=True)
    for speaker in range(6):
        for take in range(2):
            write_wave(spoken / f"EN_B00000_S0000{speaker}_W00000{take}.wav",
                       voice(3.5, 105.0 + 22 * speaker, 100 + 2 * speaker + take), rate)  # fmt: skip
    (spoken / ".extracted").write_text("rehearsal")
    if noncommercial(args) and source_taken(args, "ace-opencpop"):
        # three voices of an ACE set that sing two takes alike: the lesson on takes sung alike is run too
        for singer in range(3):
            for take in range(2):
                name = ace_take_name("aceo", f"s{singer + 1:02d}", "2001", [3 * take + 3, 3 * take + 5])
                path = (scratch / "raw" / "ace-opencpop" / name).with_suffix(".wav")  # (write_wave writes WAV)
                path.parent.mkdir(parents=True, exist_ok=True)
                write_wave(path, voice(3.0 + take, 130.0 * 1.3**singer, 300 + 10 * singer + take), rate)
    for name, takes in (("m4singer", ("Tenor-1_0a1b2c3d_0000", "Tenor-1_0a1b2c3d_0001")),
                        ("opensinger", ("Woman-3_0a1b2c3d_0", "Woman-3_0a1b2c3d_1"))):  # fmt: skip
        if noncommercial(args) and source_taken(args, name):  # two takes of a singer, named as the fetch names them
            for take, stem in enumerate(takes):
                path = scratch / "raw" / name / f"{stem}.wav"
                path.parent.mkdir(parents=True, exist_ok=True)
                write_wave(path, voice(3.0 + take, 150.0 if name == "m4singer" else 260.0, 400 + take), rate)
    quick = copy.copy(args)
    quick.root, quick.hf_repo, quick.force = str(scratch), "", False
    quick.pretrained_file = str(Path(args.root) / "codec" / "codec.pt")  # the run's own weights: nothing to fetch
    quick.emilia_hours, quick.air_hours, quick.skip = 0.0, 0.0, list(args.skip)
    seconds = float(os.environ.get("HELIX_REHEARSAL_SECONDS", "25"))
    quick.codec_hours = quick.refiner_hours = 0.0 if pretrained else seconds / 3600
    quick.train_hours = 1.5 * seconds / 3600
    # the parts that a few seconds would not reach: the lesson in another voice from the first step, a score
    quick.cycle_after, quick.cycle_share, quick.cycle_rows, quick.val_clips = 0.0, 0.5, 2, 4
    quick.every_lesson = True  # the first steps are one of each kind of lesson, not whatever is drawn
    quick.spoken_prompt = 0.5  # and half of the voices shown for a sung clip are that singer speaking
    if teacher_on(args):  # a few pairs from the teacher, kept whatever made-up voices sound like to its judges
        quick.teacher_hours, quick.teacher_pairs, quick.teacher_steps = seconds / 3600, 4, 2
        quick.teacher_batch, quick.teacher_keep_all, quick.teacher_prompt_seconds = 2, True, 2.0
    names = "CODEC_DISC_AFTER CODEC_TIME_WEIGHT_AFTER REFINER_DISC_AFTER CODEC_AUDIT_EVERY CODEC_SAVE_EVERY"
    kept = {name: globals()[name] for name in names.split()}
    began, stage = time.time(), "prepare"
    try:
        globals().update(CODEC_DISC_AFTER=0, CODEC_TIME_WEIGHT_AFTER=64, REFINER_DISC_AFTER=0, CODEC_AUDIT_EVERY=5,
                         CODEC_SAVE_EVERY=10)  # fmt: skip
        stages = [("prepare", stage_prepare), ("codec", stage_codec), ("refiner", stage_refiner),
                  ("teacher", stage_teacher), ("train", stage_train)]  # fmt: skip
        for stage, run in stages:
            log(f"rehearsal: {stage}")
            run(quick)
            if STOP.is_set():
                raise KeyboardInterrupt("stopped during the rehearsal")
            if not (scratch / "markers" / stage).exists():
                raise RuntimeError("the stage ended without finishing (see the lines above)")
        stage = "train, going on from its checkpoint"
        log(f"rehearsal: {stage}")
        quick.train_hours *= 1.5
        before = checkpoint_meta(scratch / "runs" / args.size / "latest.pt").get("step", 0)
        stage_train(quick)
        if checkpoint_meta(scratch / "runs" / args.size / "latest.pt").get("step", 0) <= before:
            raise RuntimeError(f"training did not go on from its checkpoint at step {before}")
        files = ["codec/codec.pt", f"runs/{args.size}/latest.pt"] + ([] if pretrained else ["refiner/refiner.pt"])
        for made in files:
            state = load_checkpoint(scratch / made, torch.device("cpu"), "rehearsal")
            if state is None:
                raise RuntimeError(f"{made} was not written or does not load")
            if int(state.get("step", 0)) < 1:
                raise RuntimeError(f"{made} holds no training step: the stage did not train")
        del state
        stage = "use (a conversion with what was just trained)"
        log(f"rehearsal: {stage}")
        rehearse_use(scratch, args.size, rate, voice)
        # the stage that runs last, after every hour of training: an error in it must show now
        stage = "evaluation (two clips, the benchmark left out)"
        log(f"rehearsal: {stage}")
        quick.eval_clips = 2
        stage_eval(quick)
        numbers = json.loads((scratch / "eval" / "summary.json").read_text())
        if not numbers.get("by_kind") or not (scratch / "markers" / "eval").exists():
            raise RuntimeError("the evaluation ended without its numbers")
    except (KeyboardInterrupt, CheckFailed):
        raise
    except Exception as error:
        traceback.print_exc()
        raise CheckFailed(
            f"the rehearsal failed in {stage} ({type(error).__name__}: {str(error)[:200]}). Nothing was "
            "downloaded or trained. Send the lines above; --no-rehearsal skips this test"
        ) from error
    finally:
        globals().update(kept)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        shutil.rmtree(scratch, ignore_errors=True)  # its checkpoints are GBs, also when it failed
    log(f"rehearsal: every training stage ran, saved and resumed in {time.time() - began:.0f} s")


def rehearse_use(scratch: Path, size: str, rate: int, voice) -> None:
    """What happens after training, once, on the card: the checkpoint is loaded as the converter loads it, a
    made-up clip is converted into another made-up voice in two flow steps, and the frames are turned into
    sound. The sound of a model a few steps old is noise; that it is the right length and every sample is a
    number is the test."""
    import torch

    from helix_lm.music.conversion import load_converter

    converter = load_converter(scratch, size)
    if converter.model is None:
        raise RuntimeError("the checkpoint just written does not load as a converter")
    converter.candidates = 2  # the judge of the tries runs too
    device = converter.device()
    hop = int(round(rate / converter.codec.config.frame_rate))
    song, reference = voice(2.0, 180.0, 901).to(device), voice(3.0, 240.0, 902).to(device)
    song = song[: song.shape[-1] // hop * hop]
    from helix_lm.music.inputs import pitch_track

    f0 = pitch_track(song[None], rate, converter.codec.config.frame_rate)[0][0]
    out, how = converter.convert(song, f0, converter.embed(reference, rate), rate, steps=2, reference=reference)
    if out.shape[-1] != song.shape[-1] or not bool(torch.isfinite(out).all()):
        raise RuntimeError(f"the conversion gave {tuple(out.shape)} samples for {song.shape[-1]}, or not numbers")
    log(f"rehearsal: {how}")
    del converter
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def judge_test(device) -> None:
    """The voice judge (:meth:`helix_lm.music.listen.Judge.speaker_verification`) loaded on this machine and run
    once: a sound against itself is heard as one voice."""
    import torch

    from helix_lm.audio.data import synthetic_voice
    from helix_lm.music.listen import Judge

    judge = Judge.speaker_verification(device)
    voice = synthetic_voice(2.0, 24000, 180.0, seed=5)
    same = judge.similarity(voice, voice, 24000)
    if not (math.isfinite(same) and same > 0.99):
        raise RuntimeError(f"the voice judge heard a sound against itself as {same:.3f}, not 1")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def pretrained_test(device, fallback: Path | None = None) -> None:
    """The pretrained parts once on the card: frames from a waveform, the content model in bf16, the units, the
    reader, and frames turned back into sound."""
    import torch

    codec = new_pretrained(device, 64, fallback)
    wave = 0.3 * torch.sin(torch.arange(24000, device=device) * 2 * math.pi * 220 / 24000)[None]
    wave = wave + 0.01 * torch.randn_like(wave)
    frames = codec.listen(wave[:, : 24000 // codec.config.hop * codec.config.hop])
    features = codec.features(wave)
    codec.set_units(features[0, :: max(1, features.shape[1] // 16)][:16].clone())
    codes = codec.content(wave, frames)
    with torch.autocast(device.type, dtype=torch.bfloat16):
        read, pitch = codec.read(frames)
    sound = codec.decode_frames(frames)
    for name, value in (("the frames", frames), ("the content features", features), ("the reading", read.float()),
                        ("the pitch reading", pitch.float()), ("the sound", sound)):  # fmt: skip
        if not bool(torch.isfinite(value).all()):
            raise RuntimeError(f"{name} of the pretrained backend is not a number")
    if codes.shape != frames.shape[:2] or sound.shape[-1] != frames.shape[1] * codec.config.hop:
        raise RuntimeError("the pretrained backend gave frames, codes and sound that do not line up")
    del codec
    if device.type == "cuda":
        torch.cuda.empty_cache()


def stage_check(args) -> None:
    """Before anything long or paid for: is there room on the disk, is there a card and does it do the work, does
    the token read the speech data and write to the repo, do the download routes answer, does every training
    stage run. A problem stops the run here with what to do about it. --no-check skips all of it. Every test
    that goes over the network is asked again when the network failed it (a 502, a timeout), and says so: a
    single blip stopped the paid run here until 2.9.2, and blamed the token for it."""
    import torch

    root = Path(args.root)
    if getattr(args, "no_check", False):
        log("check: skipped (--no-check)")
        mark(root, "check")
        return
    problems: list[str] = []
    cpu_allowed = getattr(args, "allow_cpu", False) or os.environ.get("HELIX_ALLOW_CPU") == "1"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def failed(what: str, error: BaseException, refused: str, length: int = 100) -> str:
        """What went wrong, told apart: the network did not answer (try later), or the answer was no."""
        said = f"{type(error).__name__}: {error_text(error)[:length]}"
        if transient(error):
            return f"{what} did not answer ({said}), also when asked again; run the cell again in a while"
        return f"{what}: {refused} ({said})"

    # the disk first: a small disk is said as a small disk, not as a download that failed on the way
    shutil.rmtree(root / "rehearsal", ignore_errors=True)  # what a rehearsal killed before left behind
    here = machine()
    free_gb, need_gb = shutil.disk_usage(root).free / 1e9, disk_needed_gb(args, root)
    log(f"check: {here['cores']} CPU cores, {here['ram_gb']:.0f} GB RAM, {here['shm_gb']:.0f} GB shared memory, "
        f"{free_gb:.0f} GB free on the disk (the run fills about {need_gb:.0f} GB more)")  # fmt: skip
    if free_gb < need_gb and os.environ.get("HELIX_SKIP_DISK_CHECK") != "1":
        fits = speech_that_fits(args, root, free_gb)
        if fits > 0:  # fewer hours of speech rather than a run that does not start
            log(f"!! check: {free_gb:.0f} GB free and the run fills about {need_gb:.0f} GB: the speech is cut from "
                f"{args.emilia_hours:g} h to {fits:g} h so that it fits (markers/emilia-hours; a bigger disk "
                "takes it back)")  # fmt: skip
            (root / "markers").mkdir(parents=True, exist_ok=True)
            (root / "markers" / "emilia-hours").write_text(f"{fits:g}\n")
            args.emilia_hours = fits
        else:
            problems.append(f"{free_gb:.0f} GB free under {root} and the run fills about {need_gb:.0f} GB: point "
                            "ROOT at a bigger disk, or set HELIX_SKIP_DISK_CHECK=1 to try anyway")  # fmt: skip
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        free, total = torch.cuda.mem_get_info()
        major, minor = torch.cuda.get_device_capability(0)
        arch = [a for a in torch.cuda.get_arch_list() if a.startswith("sm_")]
        log(f"check: {props.name}, {total / 1e9:.0f} GB ({free / 1e9:.0f} GB free), compute capability "
            f"{major}.{minor}, PyTorch {torch.__version__}, CUDA {torch.version.cuda}, kernels for "
            f"{' '.join(arch) or 'no listed card'}")  # fmt: skip
        if not any(a.startswith(f"sm_{major}") and a[3 + len(str(major)):].isdigit()
                   and int(a[3 + len(str(major)):]) <= minor for a in arch):  # fmt: skip
            log(f"!! check: this PyTorch carries no kernels made for compute capability {major}.{minor}; the card "
                "may run it slower, or not at all (the test below says which)")  # fmt: skip
        if torch.cuda.device_count() > 1:
            log(f"check: {torch.cuda.device_count()} GPUs are visible; this program trains on the first")
        if free < 0.8 * total:
            log(f"!! check: {(total - free) / 1e9:.0f} GB of the card are in use by something else")
        try:
            card_test(device)
            log("check: a bf16 step, fused AdamW, the trunk's attention, the transforms, the batch augmentation, "
                "the pitch tracker, the production lessons and the glitch repair run on the card")  # fmt: skip
        except Exception as error:
            if out_of_memory(error):
                problems.append(f"the test on the GPU ran out of memory ({error_text(error)[:120]}): is another "
                                "process using the card? (nvidia-smi)")  # fmt: skip
            else:
                problems.append(f"the test on the GPU failed ({type(error).__name__}: {error_text(error)[:160]}). A "
                                "PyTorch older than the card gives this: pip install -U torch, then run again")
    elif cpu_allowed:
        log("check: no GPU; the stages will train on the CPU as asked (a test, not a real run)")
        try:
            card_test(device)
        except Exception as error:
            problems.append(f"the test on the CPU failed ({type(error).__name__}: {error_text(error)[:160]})")
    else:
        problems.append(
            "no GPU is visible to PyTorch (torch.cuda.is_available() is False). Check nvidia-smi, and that "
            f"PyTorch {torch.__version__} is a CUDA build; --allow-cpu runs on the CPU for a test"
        )
    if backend_of(args) == "pretrained":
        try:
            # the run's own codec file holds both parts when it was pulled: nothing to fetch then
            patiently(lambda: pretrained_test(device, root / "codec" / "codec.pt"), "check: the pretrained parts")
            log(f"check: the pretrained parts are fetched and run here: frames, units, the reader and sound "
                f"({PRETRAINED_REPOS})")  # fmt: skip
        except Exception as error:
            problems.append(failed("the pretrained backend (its weights come from huggingface.co)", error,
                                   "cannot be used here; --backend own trains this package's codec instead (about "
                                   "half of the hours then go to it)", 140))  # fmt: skip
    # the judge the end of training and the evaluation hear voices by (2.9.7): fetched and run now. In the second
    # B300 run it could not be loaded, which was found out after the last hour of training, in a number on the
    # wrong scale
    if os.environ.get("HELIX_LISTEN_JUDGE") != "encoder":
        try:
            patiently(lambda: judge_test(device), "check: the voice judge")
            log("check: the voice judge is fetched and hears here (microsoft/wavlm-base-plus-sv)")
        except Exception as error:
            refused = ("cannot be used here: the pick at the end of training and the comparison with a published "
                       "converter hear voices by it")
            problems.append(failed("the voice judge (microsoft/wavlm-base-plus-sv from huggingface.co, run by the "
                                   "transformers package)", error, refused, 200))  # fmt: skip
    # the teacher is tested only while it has work left; its "no" is written down only once everything else
    # passed. Until 2.9.2 a check that failed for another reason (a token, a disk) wrote it at once, the marker
    # went to the Hub with the next push, and every later start on every machine ran without the teacher
    no_teacher = None
    trained = (root / "runs" / getattr(args, "size", "ts-765m") / "latest.pt").exists()
    if teacher_on(args) and not complete(root, "teacher", args) and not trained:
        began = time.time()
        try:
            patiently(lambda: teacher_test(device), "check: the teacher", tries=3, wait=60.0)
            log(f"check: the teacher is fetched and converts here ({TEACHER_REPOS}; {time.time() - began:.0f} s)")
        except Exception as error:  # a help: without it the run is the run of 2.7
            if transient(error):
                problems.append(failed("the teacher's weights (huggingface.co)", error, "", 140))
            else:
                log(f"!! check: the teacher cannot be used ({type(error).__name__}: {error_text(error)[:140]}). "
                    "This run goes on without pairs, and the teacher's hours go to the singing model")  # fmt: skip
                no_teacher = args.teacher_hours
                args.train_hours += args.teacher_hours
                args.teacher_hours = 0.0
    if here["shm_gb"] < 4.0 and torch.cuda.is_available():
        log("check: shared memory is small, so the batch workers run as threads; they only read files, so that "
            "is no longer slow")  # fmt: skip
    if args.emilia_hours > 0 and token():
        wrong = mp3_problem(args.sample_rate)
        if wrong:
            problems.append(f"the speech clips are MP3 and {wrong}")
        else:
            log("check: MP3 is read")
    # the account
    if not token():
        if args.hf_repo or args.emilia_hours > 0:
            problems.append('no Hugging Face token (HF_TOKEN): the speech data and the push need one; '
                            '--hf-repo "" --emilia-hours 0 runs without')  # fmt: skip
    else:
        api = hub_api()
        try:
            patiently(api.whoami, "check: the token")
            log("check: the token is valid")
        except Exception as error:
            problems.append(failed("huggingface.co", error, "the Hugging Face token is refused", 80))
            api = None
        if api is not None and args.hf_repo:
            try:
                with contextlib.suppress(Exception):  # may write but not create: the upload below decides
                    api.create_repo(args.hf_repo, exist_ok=True, private=not args.public)
                stamp = f"checked {time.strftime('%Y-%m-%d %H:%M:%S')}\n".encode()
                patiently(lambda: api.upload_file(path_or_fileobj=stamp, path_in_repo="markers/check",
                                                  repo_id=args.hf_repo, commit_message="preflight check"),
                          "check: the write to the repo")  # fmt: skip
                log(f"check: the token writes to {args.hf_repo}")
                # a checkpoint goes up the way a large file does (LFS, Xet): a quota or a broken large-file route
                # shows now, not at the first checkpoint hours in
                patiently(lambda: large_upload_test(api, args.hf_repo), "check: a large file to the repo")
                log("check: a 12 MB file went up the large-file route, was found whole and was deleted")
            except Exception as error:
                problems.append(failed(f"the repo {args.hf_repo}", error, "the token cannot write to it: give it "
                                       "write access to that repo", 100))  # fmt: skip
        if api is not None and args.emilia_hours > 0 and "emilia-yodas" not in args.skip:
            try:
                from huggingface_hub import snapshot_download

                emilia = root / "raw" / "emilia-yodas"
                if archive_extracted(emilia, "EN-B000000.tar") or any(emilia.rglob("EN-B000000.tar")):
                    log("check: the first speech archive is already on disk")
                else:
                    began = time.time()
                    patiently(lambda: snapshot_download("amphion/Emilia-Dataset", repo_type="dataset",
                                                        local_dir=str(emilia), token=token(),
                                                        allow_patterns=["Emilia-YODAS/EN/EN-B000000.tar"]),
                              "check: the speech data")  # fmt: skip
                    took = max(1e-3, time.time() - began)
                    got = sum(p.stat().st_size for p in emilia.rglob("EN-B000000.tar"))
                    if got < 1 << 20:
                        raise OSError("the first archive did not arrive")
                    log(f"check: the speech data is open to this token; the first archive ({got / 1e9:.2f} GB) "
                        f"came at {got / 1e6 / took:.0f} MB/s and is kept for the data stage")  # fmt: skip
            except Exception as error:
                problems.append(failed(
                    "the speech data (huggingface.co)", error,
                    "this token cannot read it. Open https://huggingface.co/datasets/amphion/Emilia-Dataset "
                    "signed in as the token's account and accept the terms (a fine-grained token also needs "
                    "'read access to contents of all public gated repos'), or pass --emilia-hours 0 to train "
                    "without speech", 100))  # fmt: skip
    # the download routes of the singing sets
    sources = {**CLEAN_SOURCES, **(NONCOMMERCIAL_SOURCES if noncommercial(args) else {})}
    for name, info in sources.items():
        if not source_taken(args, name) or name == "slakh2100" or source_on_disk(root / "raw" / name):
            continue
        if "drive" in info:  # one archive on its authors' Google Drive, or the run's own copy of it on the Hub
            repo = getattr(args, "sets_repo", "") or ""
            try:
                if repo and patiently(lambda info=info, repo=repo: sets_repo_has(repo, info["file"]),
                                      f"check: {name}"):  # fmt: skip
                    log(f"check: {name} answers ({info['file']}, {info['gb']:.0f} GB, the copy in {repo})")
                    continue
            except Exception as error:
                log(f"check: {repo} did not say whether it holds {info['file']} ({type(error).__name__}: "
                    f"{str(error)[:80]}); asking Google Drive")  # fmt: skip
            try:
                size = patiently(lambda info=info: drive_answers(info["drive"]), f"check: {name}", tries=2,
                                 wait=20.0)  # fmt: skip
                if size != info["bytes"]:
                    raise OSError(f"the file there is {size:,} bytes, not the {info['bytes']:,} of the archive "
                                  "this program knows")  # fmt: skip
                where = f"a copy goes to {repo} once it is here" if repo else "no --sets-repo to keep a copy in"
                log(f"check: {name} answers ({info['file']}, {info['gb']:.0f} GB on its authors' Google Drive; "
                    f"{where})")  # fmt: skip
            except Exception as error:
                problems.append(failed(
                    f"{name} (its authors' Google Drive, https://{info['page']})", error,
                    "Google Drive stops handing a file out for up to a day once many have fetched it. Run the "
                    f"cell again later, or put {info['file']} into the dataset repo named with --sets-repo as "
                    f"sets/{info['file']}, or pass --skip {name} to train without it", 100))  # fmt: skip
            continue
        if "hub" in info:  # a set kept on the Hub (GTSinger, the ACE sets): it is listed there, with sound in it
            # (until 2.9.8 this asked Zenodo for a record the set does not have, and the KeyError that came of it
            # stopped every run that was told to train on the licensed sets, at its check)
            try:
                listed = patiently(lambda info=info: hub_set_files(info["hub"]), f"check: {name}")
                if info.get("parquet"):  # its sound is inside parquet shards, which need pyarrow to be read
                    listed = [f for f in listed if re.fullmatch(r"data/train-\d+-of-\d+\.parquet", f)]
                    import pyarrow.parquet  # noqa: F401
                if not listed:
                    raise OSError("no sound file is listed in it")
                log(f"check: {name} answers ({len(listed):,} files listed in {info['hub']} on the Hub, "
                    f"{info['gb']:.0f} GB)")  # fmt: skip
            except ImportError:
                problems.append(f"{name} is kept on the Hub as parquet files, and pyarrow, which reads them, is not "
                                "installed: pip install pyarrow, or pass --ace-hours 0 to train without the "
                                "ACE sets")  # fmt: skip
            except Exception as error:
                problems.append(failed(f"{name} (huggingface.co/datasets/{info['hub']})", error,
                                       "the Hub does not hand it out to this machine; pass --skip "
                                       f"{name} to train without it", 100))  # fmt: skip
            continue
        try:
            files = patiently(lambda info=info: zenodo_files(info["zenodo"]), f"check: {name}")
            files = [f for f in files if f["name"].lower().endswith((".zip", ".tar.gz", ".tgz"))]
            refused = licence_problem(files, noncommercial(args))
            if refused:
                log(f"!! check: {name}: {refused}; the data stage will leave it out")
                continue
            got, took = patiently(lambda files=files: first_bytes(files[0]["url"]), f"check: {name}") if files \
                else (0, 1.0)  # fmt: skip
            if got < 1024:
                raise OSError("the download route gave no data")
            licence = files[0].get("licence") or "licence not stated"
            log(f"check: {name} answers ({sum(f['size'] for f in files) / 1e9:.1f} GB, {licence}, "
                f"{got / 1e6 / took:.1f} MB/s on one connection; the download uses sixteen)")  # fmt: skip
        except Exception as error:
            problems.append(f"{name} (zenodo.org record {info['zenodo']}) does not answer "
                            f"({type(error).__name__}: {error_text(error)[:80]}), also when asked again; run the "
                            "cell again in a while")  # fmt: skip
    if problems:
        for problem in problems:
            log(f"!! check: {problem}")
        raise CheckFailed(f"{len(problems)} problem(s) found before the run: " + " | ".join(problems))
    if getattr(args, "no_rehearsal", False):
        log("check: the rehearsal is skipped (--no-rehearsal)")
    else:
        rehearse(args)
    if no_teacher is not None:  # everything else passed: it is the teacher itself, on this machine
        (root / "markers").mkdir(parents=True, exist_ok=True)
        (root / "markers" / "no-teacher").write_text(f"{no_teacher}\n")
    else:
        (root / "markers" / "no-teacher").unlink(missing_ok=True)  # a teacher that works here is used
    log("check: passed")
    mark(root, "check")


# ------------------------------------------------------------------------------------------ setup --
def stage_setup(args) -> None:
    import torch

    root = Path(args.root)
    for sub in ("raw", "uploads", "prepared", "codec", "runs", "eval", "markers", "hf"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        log("!! no GPU visible; the data stages run, training will not")
    else:
        props = torch.cuda.get_device_properties(0)
        log(f"GPU: {props.name}, {props.total_memory / 1e9:.0f} GB")
    import importlib.util

    for package in ("soundfile", "huggingface_hub", "demucs"):
        if importlib.util.find_spec(package) is not None:
            continue
        if package == "demucs" and not getattr(args, "uploads_are_mixtures", False):
            continue  # only uploads that are full songs need the separator
        if package == "demucs" and subprocess.run([sys.executable, "-c", "import torchaudio"],
                                                  capture_output=True).returncode != 0:  # fmt: skip
            # demucs would bring a torchaudio, and with it a torch, other than the one built for this machine (and
            # one that is installed but does not import, made for another torch, stopped the check)
            log("no song separator (demucs needs a torchaudio made for this torch): full songs cannot be separated, "
                "which only uploads that are full songs need")  # fmt: skip
            continue
        log(f"installing {package}")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", package], check=False)
    log(
        "token:",
        "present"
        if token()
        else "NOT SET (set HF_TOKEN or write /root/hf_token; downloads of gated sets and the push need it)",
    )
    mark(root, "setup")


# ------------------------------------------------------------------------------------------- data --
CLEAN_SOURCES = {
    "vocalset": {"zenodo": "1193957", "note": "20 pro singers, techniques, CC BY 4.0"},
    "slakh2100": {"zenodo": "4599666", "note": "synthesized instrumentals for augmentation, CC BY 4.0"},
}
#: Zenodo lists these two as CC BY-NC-SA 4.0 and CC BY-NC 4.0 (read on 2026-11-29). Until 2.6.0 this program
#: called them CC BY 4.0 and trained on them. They are fetched and trained on only with --train-on-noncommercial,
#: and a model trained with them is not for commercial use.
NONCOMMERCIAL_SOURCES = {
    "dagstuhl-choirset": {"zenodo": "4607766", "note": "choir close mics with F0, CC BY-NC-SA 4.0"},
    "esmuc": {"zenodo": "5848990", "note": "12 singers, F0 + notes, CC BY-NC 4.0"},
    # 2.9.7: 20 more voices that sing songs (9 of them men), each with a plain take beside the technique and the
    # words spoken. On the Hub, open, about 35 GB of sound (read on 2026-12-06). A model trained with it is
    # shared under CC BY-NC-SA 4.0
    "gtsinger": {"hub": "AaronZ345/GTSinger", "gb": 36.0,
                 "note": "20 singers of 9 languages, 80 h of songs with techniques, CC BY-NC-SA 4.0"},
    # 2.9.9: two sets of people singing Mandarin songs, each one archive on its authors' Google Drive, linked from
    # their own pages (github.com/M4Singer/M4Singer and github.com/Multi-Singer/Multi-Singer.github.io, read on
    # 2026-12-07: no form to fill in; "anyone who downloads this dataset will be deemed to agree to the dataset
    # sharing license"). Google Drive stops handing a file out for up to a day once many have fetched it, and did
    # on the day these were added: a copy kept in --sets-repo is asked first (fetch_archive_set).
    # Sizes, counts and sha256 are the archives' own, read whole from Drive on 2026-12-07
    "m4singer": {"drive": "1xC37E59EWRRFFLdG3aJkVqwtLDgtFNqW", "file": "m4singer.zip", "bytes": 8786016380,
                 "sha256": "9c9920767315f9e7cf3c00bdc56cf9ce6edb5715bdccfb5cce2f9192020c460a",
                 "gb": 8.8, "unpacked_gb": 11.2, "hours": 29.8, "singers": 20, "takes": 20896,
                 "page": "github.com/M4Singer/M4Singer",
                 "note": "20 singers of four voice types on 700 Mandarin songs, 30 h, CC BY-NC-SA 4.0"},
    "opensinger": {"drive": "1EofoZxvalgMjZqzUEuEdleHIZ6SHtNuK", "file": "OpenSinger.tar.gz",
                   "bytes": 14046666684, "gb": 14.0, "unpacked_gb": 16.5, "hours": 50.0,
                   "sha256": "a94d9d87f756423cbfd3a5d92a5ee14e0d984a1c8b5385be1bc4c005adad4679",
                   "singers": 76, "takes": 43075,
                   "page": "github.com/Multi-Singer/Multi-Singer.github.io",
                   "note": "28 men and 48 women singing Mandarin pop songs, 50 h, CC BY-NC-SA"},
    # 2.9.8: the scores of Opencpop and of KiSing sung again by a singing synthesizer (ACE Studio) in 30 and in 34
    # voices: every voice sings the same phrases with the same timing. On the Hub as parquet shards, open (read on
    # 2026-12-06: the train splits hold 100,510 phrases of 30 singers in 89 shards, 125 h, and 24,362 phrases of
    # 34 singers in 19 shards, 24 h; a phrase is 4 s). --ace-hours of the 149 h are kept, the same phrases for
    # every voice
    "ace-opencpop": {"hub": "espnet/ace-opencpop-segments", "gb": 43.6, "parquet": True, "short": "aceo",
                     "hours": 125.0, "singers": 30,
                     "note": "30 voices of a singing synthesizer on one set of Mandarin songs, CC BY-NC 4.0"},
    "ace-kising": {"hub": "espnet/ace-kising-segments", "gb": 10.8, "parquet": True, "short": "acek",
                   "hours": 24.0, "singers": 34,
                   "note": "33 voices of a singing synthesizer and the singer they follow, CC BY-NC 4.0"},
}
#: what each set licensed for non-commercial use is called on the model's page
NONCOMMERCIAL_NAMES = {"raw/dagstuhl-choirset": "Dagstuhl ChoirSet (CC BY-NC-SA 4.0)",
                       "raw/esmuc": "ESMUC (CC BY-NC 4.0)", "raw/gtsinger": "GTSinger (CC BY-NC-SA 4.0)",
                       "raw/m4singer": "M4Singer (CC BY-NC-SA 4.0)",
                       "raw/opensinger": "OpenSinger (CC BY-NC-SA)",
                       "raw/ace-opencpop": "ACE-Opencpop (CC BY-NC 4.0)",
                       "raw/ace-kising": "ACE-KiSing (CC BY-NC 4.0)"}  # fmt: skip
#: the two ACE sets together, in hours, and the phrases of a song that are joined into one take: a phrase is 4 s
#: and a lesson is 12 s, so three phrases fill a lesson that one would leave two thirds silent
ACE_HOURS = 149.0
ACE_JOIN = 3
ACE_LEAST_HOURS = 10.0  # fewer hours asked for are taken as this many
#: one Emilia-YODAS EN archive: 68.1 h in 25,482 clips of 820 speakers (EN-B000000.tar, measured), 1.09 GB each
EMILIA_SHARD_HOURS = 68.0
#: minutes between the data stage's tries: an outage of an hour or two is waited out, not counted out in ten
#: minutes (tests set zeros)
DATA_RETRY_MINUTES = (2, 4, 8, 16, 30)


def emilia_shards(hours: float) -> int:
    """Archives to fetch for at least ``hours`` of speech."""
    return max(1, math.ceil(hours / EMILIA_SHARD_HOURS)) if hours > 0 else 0
#: sets fetched for evaluation only, with --include-research. None now: GTSinger was here until 2.9.7, fetched
#: whole into the folder its takes are now trained from (NONCOMMERCIAL_SOURCES), and nothing ever read it
RESEARCH_SOURCES: dict = {}


def hub_set_files(repo: str) -> list[str]:
    """The sound files (and the parquet shards that hold sound) a dataset on the Hub lists."""
    from huggingface_hub import list_repo_files

    return [f for f in list_repo_files(repo, repo_type="dataset", token=token())
            if f.lower().endswith((".wav", ".flac", ".parquet"))]  # fmt: skip


def zenodo_files(record: str) -> list[dict]:
    import urllib.request

    for attempt in range(4):  # the API answers 429/502/504 now and then: tried again 15, 30 and 60 s later
        try:
            with urllib.request.urlopen(f"https://zenodo.org/api/records/{record}", timeout=60) as response:
                payload = json.load(response)
            break
        except (OSError, ValueError) as error:  # ValueError: a maintenance page where the JSON should be
            if attempt == 3:
                raise
            time.sleep(retry_after(error) or 15 * 2**attempt)
    licence = str(((payload.get("metadata") or {}).get("license") or {}).get("id", "")).lower()
    return [
        {
            "name": f["key"],
            "url": f["links"]["self"],
            "size": int(f.get("size", 0) or 0),
            "checksum": f.get("checksum", ""),
            "record": record,
            "licence": licence,
        }
        for f in payload.get("files", [])
    ]


def licence_problem(files: list[dict], allow_noncommercial: bool) -> str | None:
    """Why a source may not be trained on, from the licence its publisher states today (None: it may). A set
    that turns out to be non-commercial ("nc") or no-derivatives ("nd") is refused unless that was asked for."""
    licence = next((f.get("licence", "") for f in files if f.get("licence")), "")
    parts = set(licence.replace("_", "-").split("-"))
    if "nd" in parts:
        return f"its licence is {licence}: no derivatives, so nothing may be trained on it"
    if "nc" in parts and not allow_noncommercial:
        return f"its licence is {licence}: not for commercial use (--train-on-noncommercial trains on it anyway)"
    return None


def alternate_url(info: dict) -> str | None:
    """Zenodo's second download route for the same file (the web one); used when the API route is cut short."""
    if info.get("record") and info.get("name"):
        return f"https://zenodo.org/records/{info['record']}/files/{info['name']}?download=1"
    return None


def file_md5(path: Path) -> str:
    # integrity against the publisher's own md5, not security: a FIPS machine refuses md5 unless told so
    try:
        digest = hashlib.md5(usedforsecurity=False)
    except TypeError:  # an older Python without the argument
        digest = hashlib.md5()  # noqa: S324
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


ARCHIVE_SUFFIX = r"\.(zip|tar|tar\.gz|tgz)$"


def archive_extracted(folder: Path, name: str) -> bool:
    """True when the archive ``name`` was already unpacked whole under ``folder/extracted`` (its marker exists),
    whether or not the archive itself is still on disk."""
    if not re.search(ARCHIVE_SUFFIX, name.lower()):
        return False
    return (folder / "extracted" / re.sub(ARCHIVE_SUFFIX, "", name) / ".extracted").exists()


def _stamp(path: Path) -> Path:
    return path.with_name(path.name + ".ok")


def verified_before(path: Path, size: int, checksum: str) -> bool:
    """True when ``path`` passed its check on an earlier run and has not changed since (same size and time)."""
    try:
        seen = json.loads(_stamp(path).read_text())
        stat = path.stat()
    except Exception:
        return False
    return seen == {"size": stat.st_size, "mtime": int(stat.st_mtime), "checksum": checksum} and (
        not size or stat.st_size == size
    )


def mark_verified(path: Path, checksum: str) -> None:
    stat = path.stat()
    _stamp(path).write_text(json.dumps({"size": stat.st_size, "mtime": int(stat.st_mtime), "checksum": checksum}))


def bytes_on_disk(tmp: Path) -> int:
    """What an interrupted download left: the single-connection file and the pieces of a parallel one."""
    total = tmp.stat().st_size if tmp.exists() else 0
    return total + sum(p.stat().st_size for p in tmp.parent.glob(tmp.name + ".[0-9][0-9]"))


def verify_file(path: Path, size: int = 0, checksum: str = "") -> str | None:
    """``None`` when the file matches what the publisher lists, else the reason it does not."""
    if not path.exists():
        return "missing"
    actual = path.stat().st_size
    if size and actual != size:
        return f"size {actual} of {size} bytes"
    if actual < 1024:
        return f"only {actual} bytes"
    if checksum and ":" in checksum:
        algo, _, want = checksum.partition(":")
        if algo.lower() == "md5" and file_md5(path) != want.lower():
            return "md5 mismatch"
        if algo.lower() == "sha256" and file_sha256(path) != want.lower():
            return "sha256 mismatch"
    return None


def file_sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def _fetch(url: str, tmp: Path, size: int, log=log) -> int:
    """One pass of a download into ``tmp``, resumed from its current length with a Range request. Returns the
    bytes on disk afterwards. ``urllib`` returns a body cut short by the server or a proxy as if it were complete
    (it never raises IncompleteRead), so the caller compares the length with the published size."""
    import urllib.request

    have = tmp.stat().st_size if tmp.exists() else 0
    if size and have >= size:
        return have
    headers = {"User-Agent": "helix-lm tristream_molab"}
    if have:
        headers["Range"] = f"bytes={have}-"
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=120) as response:
        status = getattr(response, "status", 200)
        if have and status != 206:
            have = 0  # the server ignored the range: start over
        kind = (response.headers.get("Content-Type") or "").lower()
        if "text/html" in kind or "application/json" in kind:
            raise OSError(f"the server answered with {kind.split(';')[0]} instead of the file")
        with open(tmp, "ab" if have else "wb") as handle:
            written, last = have, time.time()
            while True:
                block = response.read(1 << 20)
                if not block:
                    break
                handle.write(block)
                written += len(block)
                if size and time.time() - last > 30:
                    log(f"  {tmp.stem}: {written / 1e6:,.0f} of {size / 1e6:,.0f} MB")
                    last = time.time()
    return tmp.stat().st_size if tmp.exists() else 0


def _fetch_parallel(url: str, tmp: Path, size: int, log=log, connections: int = 16, attempts: int = 30) -> int:
    """Fetch ``size`` bytes with ``connections`` ranged requests at once. Zenodo (and many proxies) throttle each
    connection; sixteen of them fill the link. Each piece lives in its own file and resumes from its own length,
    so a dropped connection costs only its unfinished piece; the pieces are joined into ``tmp`` at the end.
    Progress (MB, MB/s, minutes left) is logged every 30 s. Raises when the server refuses ranges."""
    import urllib.request

    step = -(-size // connections)
    spans = [(a, min(size, a + step) - 1) for a in range(0, size, step)]
    pieces = [tmp.with_name(f"{tmp.name}.{i:02d}") for i in range(len(spans))]
    errors: list[str] = []
    reasons: dict[int, str] = {}  # the last error of each piece: said when a pass ends unfinished
    halt = threading.Event()  # ranges refused or the disk full: every connection stops at once
    if tmp.exists() and not any(piece.exists() for piece in pieces):
        # a one-connection download was interrupted: cut what it got into the pieces instead of starting over
        have = tmp.stat().st_size
        if have >= size:
            return have  # already whole: the caller checks it
        with open(tmp, "rb") as source:
            for (start, end), piece in zip(spans, pieces, strict=True):
                if have <= start:
                    break
                source.seek(start)
                with open(piece, "wb") as out:
                    out.write(source.read(min(have, end + 1) - start))
        tmp.unlink()

    def piece_size(i: int) -> int:
        return pieces[i].stat().st_size if pieces[i].exists() else 0

    def worker(i: int) -> None:
        start, end = spans[i]
        want, stalls = end - start + 1, 0
        while stalls < attempts and not halt.is_set():
            have = piece_size(i)
            if have >= want:
                return
            request = urllib.request.Request(
                url, headers={"User-Agent": "helix-lm tristream_molab", "Range": f"bytes={start + have}-{end}"}
            )
            wait = 0.0
            try:
                with urllib.request.urlopen(request, timeout=60) as response:
                    kind = (response.headers.get("Content-Type") or "").lower()
                    if "text/html" in kind or "application/json" in kind:  # an error page: tried again
                        raise OSError(f"the server answered with {kind.split(';')[0]}")
                    if getattr(response, "status", 200) != 206:
                        raise OSError("ranges refused")
                    got = have
                    with open(pieces[i], "ab") as handle:
                        while got < want:
                            block = response.read(min(1 << 18, want - got))  # never past its own span
                            if not block:
                                break
                            handle.write(block)
                            got += len(block)
            except OSError as error:
                if "ranges refused" in str(error) or error.errno == errno.ENOSPC:
                    errors.append("disk full" if error.errno == errno.ENOSPC else "ranges refused")
                    halt.set()
                    return
                reasons[i] = f"{type(error).__name__}: {str(error)[:80]}"
                wait = retry_after(error)  # 429/503: the pause the server asks for
            stalls = 0 if piece_size(i) > have else stalls + 1
            if piece_size(i) < want:
                time.sleep(max(wait, min(30, 2 * stalls)))

    threads = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(len(spans))]
    for thread in threads:
        thread.start()
    begin = time.time()
    first = sum(piece_size(i) for i in range(len(spans)))
    last_log = begin
    while any(thread.is_alive() for thread in threads):
        time.sleep(1)
        if time.time() - last_log >= 30:
            got = sum(piece_size(i) for i in range(len(spans)))
            rate = (got - first) / max(1e-6, time.time() - begin)
            left = (size - got) / rate / 60 if rate > 0 else float("inf")
            log(
                f"  {tmp.stem}: {got / 1e6:,.0f} of {size / 1e6:,.0f} MB, "
                f"{rate / 1e6:.1f} MB/s, about {left:.0f} min left"
            )
            last_log = time.time()
    if "disk full" in errors:
        raise OSError(errno.ENOSPC, f"no space left on the disk for {tmp.name}")
    if "ranges refused" in errors:
        for piece in pieces:
            piece.unlink(missing_ok=True)
        raise OSError("ranges refused")
    if any(piece_size(i) < spans[i][1] - spans[i][0] + 1 for i in range(len(spans))):
        if reasons:
            log(f"  {tmp.stem}: pieces not finished; last errors: {'; '.join(sorted(set(reasons.values())))[:300]}")
        return sum(piece_size(i) for i in range(len(spans)))  # the caller tries again; the pieces stay
    if shutil.disk_usage(tmp.parent).free < size + (1 << 28):  # the join writes a second copy of the file
        raise OSError(errno.ENOSPC, f"{size / 1e9:.1f} GB more are needed on the disk to join {tmp.name}")
    with open(tmp, "wb") as out:
        for piece in pieces:
            with open(piece, "rb") as handle:
                shutil.copyfileobj(handle, out, length=1 << 22)
    for piece in pieces:
        piece.unlink(missing_ok=True)
    return tmp.stat().st_size


def retry_after(error: Exception) -> float:
    """Seconds a server asks to wait (HTTP 429 or 503 with Retry-After), capped at five minutes; 0 otherwise."""
    if getattr(error, "code", None) not in (429, 503):
        return 0.0
    try:
        return min(300.0, max(1.0, float((getattr(error, "headers", None) or {}).get("Retry-After", 60))))
    except (TypeError, ValueError):
        return 60.0


def download(
    url: str,
    target: Path,
    log=log,
    size: int = 0,
    checksum: str = "",
    alternate: str | None = None,
    attempts: int = 6,
    parallel_from: int = 64 << 20,
) -> Path:
    """Fetch ``url`` into ``target`` and keep only a file that is whole: the size (and md5 when the publisher
    lists one) is checked before the file gets its final name; a short body is resumed with a Range request,
    a bad one is deleted and fetched again, alternating between the two routes; a file already on disk that
    does not match is thrown away. Only passes that gain nothing count against ``attempts``: a link that keeps
    cutting out but moves forward is followed until the file is whole."""
    if target.exists():
        if verified_before(target, size, checksum):
            log(f"  {target.name}: already on disk and checked, not downloaded again")
            return target
        log(f"  {target.name}: already on disk; checking it is whole ({target.stat().st_size / 1e9:.2f} GB)")
        problem = verify_file(target, size, checksum)
        if problem is None:
            mark_verified(target, checksum)
            log(f"  {target.name}: whole, not downloaded again")
            return target
        log(f"  {target.name} on disk is bad ({problem}); downloading it again")
        target.unlink()
        _stamp(target).unlink(missing_ok=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".part")
    routes = [url] + ([alternate] if alternate else [])
    partial = bytes_on_disk(tmp)
    if partial:
        log(f"  {target.name}: resuming, {partial / 1e6:,.0f} of {size / 1e6:,.0f} MB already on disk")
    else:
        log(f"downloading {url} -> {target.name}" + (f" ({size / 1e9:.2f} GB)" if size else ""))
    problem, stalls, attempt, ranges_refused, limited = "not started", 0, 0, False, 0
    while stalls < attempts:
        route = routes[attempt % len(routes)]
        before = bytes_on_disk(tmp)  # the pieces of a parallel download too: tmp does not exist meanwhile
        attempt += 1
        try:
            if size >= parallel_from and not ranges_refused:
                try:
                    have = _fetch_parallel(route, tmp, size, log, attempts=8)  # a dead pass ends in minutes
                except OSError as error:
                    if "ranges refused" not in str(error):
                        raise
                    ranges_refused = True
                    log("  the server refuses ranged requests; one connection instead")
                    have = _fetch(route, tmp, size, log)
            else:
                have = _fetch(route, tmp, size, log)
        except Exception as error:
            if getattr(error, "errno", None) == errno.ENOSPC:
                raise  # a full disk does not empty itself: said now, and what is on disk is kept
            have = bytes_on_disk(tmp)
            log(f"  pass {attempt}: {type(error).__name__}: {str(error)[:100]} ({have / 1e6:.0f} MB on disk)")
            wait = retry_after(error)
            if wait and limited < 10:  # the server's rate limit: wait as long as it says, then go on
                limited += 1
                log(f"  the server asks for a pause of {wait:.0f} s (rate limit)")
                time.sleep(wait)
                continue
            stalls = 0 if have > before else stalls + 1
            time.sleep(min(60, 5 * stalls))
            continue
        problem = verify_file(tmp, size, checksum)
        if problem is None:
            tmp.rename(target)
            mark_verified(target, checksum)
            return target
        if size and have < size:
            problem = f"cut short at {have / 1e6:.0f} of {size / 1e6:.0f} MB"
            log(f"  pass {attempt}: {problem}; resuming")
            stalls = 0 if have > before else stalls + 1
            continue
        log(f"  pass {attempt}: {problem}; starting over")
        tmp.unlink(missing_ok=True)
        stalls += 1
        time.sleep(min(60, 5 * stalls))
    tmp.unlink(missing_ok=True)
    raise OSError(f"{target.name}: {problem} after {attempt} passes")


def stage_data(args) -> None:
    root = Path(args.root)
    raw = root / "raw"
    found = {}
    sources = {**CLEAN_SOURCES, **(NONCOMMERCIAL_SOURCES if noncommercial(args) else {})}
    if noncommercial(args):
        taken = [NONCOMMERCIAL_NAMES[f"raw/{n}"] for n in NONCOMMERCIAL_SOURCES if source_taken(args, n)]
        log(f"!! --train-on-noncommercial: {', '.join(taken) or 'no set (all skipped)'} trained on; the model is "
            "then not for commercial use, and is shared under CC BY-NC-SA 4.0")  # fmt: skip
    for name, info in sources.items():
        if not source_taken(args, name):
            continue
        if "hub" in info or "drive" in info:  # a set on the Hub (GTSinger, the ACE sets) or one archive on its
            # authors' Google Drive (M4Singer, OpenSinger): its takes, each under a name of its own
            try:
                if info["gb"] > args.max_gb and not (raw / name / ".fetched").exists():
                    log(f"{name}: {info['gb']:.0f} GB ({info['note']}); skipped: over --max-gb {args.max_gb}")
                    continue
                stop_if_session_ends(args, f"data ({name})")
                if "drive" in info:
                    found[name] = fetch_archive_set(raw / name, name, root / "hf" / name,
                                                    getattr(args, "sets_repo", "") or "")  # fmt: skip
                elif info.get("parquet"):
                    found[name] = fetch_ace(raw / name, name, root / "hf" / name, args.ace_hours)
                else:
                    found[name] = fetch_gtsinger(raw / name, info["hub"], root / "hf" / name)
                stop_if_session_ends(args, f"data ({name})")
            except Exception as error:  # (a session's end is not an Exception: it goes up)
                log(f"{name}: not fetched ({type(error).__name__}: {str(error)[:80]}); continue without it")
            continue
        try:
            files = zenodo_files(info["zenodo"])
            refused = licence_problem(files, noncommercial(args))
            if refused:
                log(f"!! {name}: {refused}; skipped")
                args.skip = [*args.skip, name]  # not wanted any more: the data stage is whole without it
                continue
            kept = [
                f
                for f in files
                if f["name"].lower().endswith((".zip", ".tar.gz", ".tgz", ".wav", ".flac", ".csv", ".json"))
            ]
            gb = sum(f["size"] for f in kept) / 1e9
            log(f"{name}: {len(kept)} files, {gb:.1f} GB ({info['note']})")
            if gb > args.max_gb:
                log(f"  skipped: over --max-gb {args.max_gb}")
                continue
            fetched = 0
            for f in kept:
                stop_if_session_ends(args, f"data ({name})")
                if archive_extracted(raw / name, f["name"]):
                    log(f"  {f['name']}: already unpacked on disk, not downloaded again")
                    fetched += 1
                    continue
                try:
                    download(f["url"], raw / name / f["name"], size=f["size"], checksum=f["checksum"],
                             alternate=alternate_url(f))  # fmt: skip
                    fetched += 1
                except Exception as error:
                    log(f"  {f['name']}: not fetched ({type(error).__name__}: {str(error)[:80]})")
            stop_if_session_ends(args, f"data ({name})")
            extracted = extract_archives(raw / name)
            found[name] = fetched
            if fetched < len(kept):
                log(f"  {name}: {fetched} of {len(kept)} files; the rest is retried on the next run")
            elif extracted == 0 and not any((raw / name / "extracted").rglob(".extracted")):
                log(f"  {name}: nothing extracted; the archives are retried on the next run")
        except Exception as error:
            log(f"{name}: not fetched ({type(error).__name__}: {str(error)[:80]}); continue without it")
    if args.emilia_hours > 0 and token():
        try:
            from huggingface_hub import snapshot_download

            # Emilia-YODAS is the CC BY 4.0 half (1,362 EN archives named EN-B000000.tar ...; about 68 h each):
            # fetch exactly the first N, by name, and only those whose clips are not already unpacked (the tar is
            # deleted once its clips are out, so the tar being gone means nothing)
            emilia = raw / "emilia-yodas"
            shards = [f"EN-B{i:06d}" for i in range(emilia_shards(args.emilia_hours))]
            todo = [s for s in shards if not archive_extracted(emilia, s + ".tar")]
            if todo:
                log(f"emilia-yodas: {len(shards) - len(todo)} of {len(shards)} shards already on disk; "
                    f"downloading {len(todo)} ({len(todo) * 1.09:.1f} GB), all at once")  # fmt: skip
                stop_if_session_ends(args, "data (emilia-yodas)")
                began = time.time()
                try:
                    snapshot_download(  # one call, every shard at once: a call a shard listed the whole set each time
                        "amphion/Emilia-Dataset",
                        repo_type="dataset",
                        allow_patterns=[f"Emilia-YODAS/EN/{shard}.tar" for shard in todo],
                        local_dir=str(emilia),
                        token=token(),
                        max_workers=min(16, len(todo)),
                    )
                finally:  # the shards that did arrive are unpacked even when another one failed
                    extract_archives(emilia, delete=True)
                took = max(1e-3, time.time() - began)
                log(f"emilia-yodas: {len(todo)} shards in {took:.0f} s ({len(todo) * 1090 / took:.0f} MB/s)")
            else:
                log(f"emilia-yodas: all {len(shards)} shards already on disk, not downloaded again")
            stop_if_session_ends(args, "data (emilia-yodas)")
            extract_archives(emilia, delete=True)  # the tar is gone once its clips are out
            unpacked = sum(archive_extracted(emilia, s + ".tar") for s in shards)
            # every shard asked for, or the source is not whole (an older huggingface_hub returns local_dir without a
            # word when the Hub cannot be reached, and 1 of 5 shards counted as the 300 h asked for)
            found["emilia-yodas"] = unpacked if unpacked == len(shards) else 0
            log(f"{'' if unpacked == len(shards) else '!! '}emilia-yodas: {unpacked} of {len(shards)} shards "
                "unpacked (CC BY 4.0 half only)")  # fmt: skip
        except Exception as error:
            log(f"emilia-yodas: not fetched ({type(error).__name__}: {str(error)[:80]})")
    if args.include_research and token():
        for name, repo in RESEARCH_SOURCES.items():
            stop_if_session_ends(args, f"data ({name})")
            try:
                from huggingface_hub import snapshot_download

                snapshot_download(repo, repo_type="dataset", local_dir=str(raw / name), token=token(), max_workers=4)
                found[name] = 1
                log(f"{name}: fetched for EVALUATION ONLY (non-commercial licence)")
            except Exception as error:
                log(f"{name}: not fetched ({type(error).__name__})")
    uploads = list((root / "uploads").rglob("*"))
    log(f"uploads folder: {sum(p.suffix.lower() in AUDIO_SUFFIXES for p in uploads)} audio files")
    (root / "markers").mkdir(exist_ok=True)
    (root / "data_found.json").write_text(json.dumps(found, indent=1))
    missing = missing_sources(root, args)
    if missing:
        counter = root / "markers" / "data.attempts"
        tries = (int(counter.read_text()) if counter.exists() else 0) + 1
        counter.write_text(str(tries))
        # a singing set is missing and no singing is on disk: the model would learn speech alone. Wait for it, then
        # stop; never go on without it
        sings = has_audio(root / "uploads") or any(
            source_on_disk(raw / n) for n in sources if n != "slakh2100" and n not in missing and n not in args.skip
        )
        blocked = not sings and any(n in sources and n != "slakh2100" for n in missing)
        if blocked and tries > args.data_attempts + 6:  # about 4.5 h of tries in all
            raise CheckFailed(f"no singing could be fetched ({', '.join(missing)}) in {tries} data attempts; "
                              "nothing was trained. Run the cell again when zenodo.org answers")  # fmt: skip
        if tries <= args.data_attempts or blocked:
            wait = 60 * DATA_RETRY_MINUTES[min(tries, len(DATA_RETRY_MINUTES)) - 1]
            log(f"!! data: {', '.join(missing)} not whole (try {tries}); the next try in {wait / 60:.0f} min")
            for _ in range(int(wait // 5)):  # in sleeps, not on a clock: a stop is seen within seconds
                if should_stop():
                    break
                time.sleep(5)
            stop_if_session_ends(args, "data")
            raise RuntimeError(
                f"sources not whole yet: {', '.join(missing)}; data attempt {tries} of {args.data_attempts}"
            )
        log(f"!! continuing without {', '.join(missing)} after {tries - 1} attempts; they are retried on each run")
    else:
        (root / "markers" / "data.attempts").unlink(missing_ok=True)  # a later shortfall is insisted on again
    mark(root, "data")


# ---------------------------------------------------------------------------------------- prepare --
def emilia_speaker(path: Path) -> str:
    """The speaker id of an Emilia clip: from the JSON beside it, else the ``EN_B000000_S00000`` prefix."""
    side = path.with_suffix(".json")
    if side.exists():
        try:
            data = json.loads(side.read_text())
            if isinstance(data, dict) and data.get("speaker"):
                return str(data["speaker"])
        except Exception:
            pass
    match = re.match(r"([A-Z]{2}_B\d+_S\d+)", path.stem)
    return match.group(1) if match else path.parent.name


#: VocalSet's technique folders in the model's names; a folder that is not here keeps its own name (lip_trill,
#: vocal_fry, trillo, inhaled, fast_forte ...), which training reads as plain
VOCALSET_TECHNIQUES = {"belt": "belting", "breathy": "breathy", "vibrato": "vibrato", "vibrado": "vibrato",
                       "straight": "plain", "spoken": "plain"}  # fmt: skip


#: the fewest singers and takes GTSinger must have here to count as whole (it has 20 singers; an older
#: huggingface_hub returns without a word when the Hub cannot be reached)
GTSINGER_LEAST = (18, 20000)


def gtsinger_name(relative: Path) -> str | None:
    """The file name a GTSinger take is kept under, from its place in the set
    (``English/EN-Alto-1/Breathy/<song>/Breathy_Group/0003.wav``): ``EN-Alto-1_breathy_<song>_0003.wav``, the
    plain take of the same phrase ``EN-Alto-1_plain_<song>_0003.wav`` (``Control_Group``), and the singer reading
    its words ``EN-Alto-1_<song>_0003_spoken.wav`` (``Paired_Speech_Group``; :func:`spoken_take` finds it by its
    end). ``<song>`` is eight letters of a hash of the technique's folder and the song's: the set names every
    take ``0000.wav`` on, and the prepare stage keeps a clip by its file name (two files with one name would be
    one clip). None for a file that is not a take (``processed/``, another depth)."""
    import hashlib

    parts = relative.parts
    if len(parts) != 6 or relative.suffix.lower() != ".wav" or parts[0] == "processed":
        return None
    _, singer, technique, song, group, name = parts
    kind = group.lower().removesuffix("_group").replace("_", "")
    song = hashlib.sha1(f"{technique}/{song}".encode()).hexdigest()[:8]
    singer = singer.replace("_", "-")
    if kind == "pairedspeech":
        return f"{singer}_{song}_{Path(name).stem}_spoken.wav"
    return f"{singer}_{'plain' if kind == 'control' else kind}_{song}_{Path(name).stem}.wav"


def gtsinger_singer(path: Path) -> str:
    """``EN-Alto-1_breathy_1a2b3c4d_0003.wav`` -> ``gtsinger/EN-Alto-1``."""
    return "gtsinger/" + Path(path).stem.split("_")[0]


def gtsinger_technique(path: Path) -> str:
    """The technique of a GTSinger take, from its name: ``breathy``, ``vibrato``, ``falsetto``, ``mixedvoice``,
    ``glissando``, ``pharyngeal``, or ``plain`` (the control take, and the words spoken)."""
    parts = Path(path).stem.split("_")
    return "plain" if parts[-1] == "spoken" or len(parts) < 4 else parts[1]


def voice_group(singer: str) -> str:
    """``"male"`` or ``"female"`` for a singer whose name says it (VocalSet's ``m3`` and ``f2``, GTSinger's
    tenors and basses, altos and sopranos, M4Singer's the same, OpenSinger's men and women), else ``""``: the
    listenings sum the voice up for each apart."""
    found = re.match(r"vocalset/([mf])\d+$", singer, re.IGNORECASE)
    if found:
        return "male" if found.group(1).lower() == "m" else "female"
    found = re.match(r"gtsinger/[A-Za-z]+-(tenor|bass|baritone|alto|soprano|mezzo)", singer, re.IGNORECASE)
    if found:
        return "male" if found.group(1).lower() in ("tenor", "bass", "baritone") else "female"
    found = re.match(r"m4singer/(tenor|bass|alto|soprano)-\d+$", singer, re.IGNORECASE)
    if found:
        return "male" if found.group(1).lower() in ("tenor", "bass") else "female"
    found = re.match(r"opensinger/(man|woman)-\d+$", singer, re.IGNORECASE)
    if found:
        return "male" if found.group(1).lower() == "man" else "female"
    return ""


def fetch_gtsinger(folder: Path, repo: str, cache: Path) -> int:
    """GTSinger's takes from the Hub: the set's sound files into ``cache`` as the Hub lays them out, and each take
    a second name in ``folder`` (:func:`gtsinger_name`; a link, not a copy). Returns the number of takes there, 0
    when the set is not whole (fewer singers or takes than GTSINGER_LEAST: it is fetched again at the next try,
    and what arrived is not fetched twice). Once whole it is not fetched again (``.fetched``)."""
    marker = folder / ".fetched"
    if marker.exists():
        with contextlib.suppress(OSError, ValueError):
            takes = int(marker.read_text().strip())
            log(f"gtsinger: {takes:,} takes already on disk, not downloaded again")
            return takes
    from huggingface_hub import snapshot_download

    began = time.time()
    snapshot_download(repo, repo_type="dataset", local_dir=str(cache), token=token(), max_workers=16,
                      allow_patterns=["*.wav"], ignore_patterns=["processed/*"])  # fmt: skip
    folder.mkdir(parents=True, exist_ok=True)
    takes, singers = 0, set()
    for path in sorted(cache.rglob("*.wav")):
        name = gtsinger_name(path.relative_to(cache))
        if name is None:
            continue
        keep_as(path, folder / name)
        takes += 1
        singers.add(name.split("_")[0])
    whole = len(singers) >= GTSINGER_LEAST[0] and takes >= GTSINGER_LEAST[1]
    log(f"{'' if whole else '!! '}gtsinger: {takes:,} takes of {len(singers)} singers in "
        f"{time.time() - began:.0f} s (CC BY-NC-SA 4.0)"
        + ("" if whole else f"; the set has 20 singers and over {GTSINGER_LEAST[1]:,} takes: it is not whole, and "
                            "is fetched again at the next try"))  # fmt: skip
    if not whole:
        return 0
    marker.write_text(str(takes))
    return takes


def drive_url(file_id: str) -> str:
    """Where Google Drive hands out a shared file that is too large for it to scan (``confirm=t`` answers its
    question, as the button on its page does)."""
    return f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t"


def drive_answers(file_id: str) -> int:
    """The size in bytes of a file Google Drive is handing out now, asked for by its first byte. Drive answers a
    page in place of the file once many have fetched it ("Quota exceeded", for up to a day): that page's title is
    in the OSError raised, so that the log says what Drive said."""
    import urllib.request

    request = urllib.request.Request(drive_url(file_id), headers={"User-Agent": "helix-lm tristream_molab",
                                                                  "Range": "bytes=0-0"})  # fmt: skip
    with urllib.request.urlopen(request, timeout=60) as response:
        kind = (response.headers.get("Content-Type") or "").lower()
        if "text/html" in kind:
            page = response.read(1 << 16).decode("utf-8", "replace")
            title = re.search(r"<title>([^<]*)</title>", page)
            said = title.group(1).strip() if title else "a page"
            raise OSError(f"Google Drive answers '{said}' in place of the file")
        total = (response.headers.get("Content-Range") or "").rpartition("/")[2]
        if getattr(response, "status", 200) != 206 or not total.isdigit():
            raise OSError("Google Drive does not answer a ranged request for the file")
        return int(total)


def sets_repo_has(repo: str, file: str) -> bool:
    """Whether the run's own copy of a set's archive is in ``repo`` (a dataset repo on the Hub, --sets-repo), as
    ``sets/<file>``."""
    from huggingface_hub import list_repo_files

    return f"sets/{file}" in list_repo_files(repo, repo_type="dataset", token=token())


def keep_in_sets_repo(repo: str, archive: Path, name: str) -> bool:
    """Put a set's archive, fetched whole from its authors, into ``repo`` as ``sets/<file>`` with a note of where
    it is from and its licence beside it, so that the next machine does not depend on Google Drive. The repo is
    made private when it is not there. False, with the reason in the log, when it could not be done: the run goes
    on, the set is on this disk."""
    info = NONCOMMERCIAL_SOURCES[name]
    try:
        from huggingface_hub import HfApi

        api = HfApi(token=token())
        api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
        note = (f"{archive.name}: the archive of {NONCOMMERCIAL_NAMES['raw/' + name]} as its authors hand it out "
                f"(https://{info['page']}), {info['bytes']:,} bytes, kept here unchanged for the training runs of "
                "this account. Its licence allows non-commercial use only and asks for its paper to be cited; "
                "see the authors' page.\n")  # fmt: skip
        api.upload_file(path_or_fileobj=note.encode(), path_in_repo=f"sets/{archive.name}.txt", repo_id=repo,
                        repo_type="dataset", commit_message=f"{name}: where it is from")  # fmt: skip
        began = time.time()
        api.upload_file(path_or_fileobj=str(archive), path_in_repo=f"sets/{archive.name}", repo_id=repo,
                        repo_type="dataset", commit_message=f"{name}: the authors' archive")  # fmt: skip
        log(f"{name}: a copy of {archive.name} is kept in {repo} ({time.time() - began:.0f} s); the next machine "
            "fetches it from there")  # fmt: skip
        return True
    except Exception as error:
        log(f"!! {name}: {archive.name} was not kept in {repo} ({type(error).__name__}: {str(error)[:120]}); the "
            "next machine asks Google Drive for it again")  # fmt: skip
        return False


def m4singer_name(relative: Path) -> str | None:
    """The file name an M4Singer take is kept under, from its place in the set
    (``m4singer/Alto-1#<song>/0003.wav``): ``Alto-1_<song>_0003.wav``, with ``<song>`` eight letters of a hash of
    the song's name (the set names every take ``0000.wav`` on, and the prepare stage keeps a clip by its file
    name). None for a file that is not a take."""
    import hashlib

    relative = Path(relative)
    if relative.suffix.lower() != ".wav" or len(relative.parts) < 2:
        return None
    singer, found, song = relative.parts[-2].partition("#")
    if not found or not song or not re.fullmatch(r"(Soprano|Alto|Tenor|Bass)-\d+", singer):
        return None
    return f"{singer}_{hashlib.sha1(song.encode()).hexdigest()[:8]}_{relative.stem}.wav"


def m4singer_singer(path: Path) -> str:
    """``Alto-1_1a2b3c4d_0003.wav`` -> ``m4singer/Alto-1``."""
    return "m4singer/" + Path(path).stem.split("_")[0]


def opensinger_name(relative: Path) -> str | None:
    """The file name an OpenSinger take is kept under, from its place in the set
    (``OpenSinger/ManRaw/24_<song>/24_<song>_7.wav``: the singer's number among the men or the women, the song,
    the phrase): ``Man-24_<song>_7.wav``, with ``<song>`` eight letters of a hash of the song's name. None for a
    file that is not a take."""
    import hashlib

    relative = Path(relative)
    if relative.suffix.lower() != ".wav" or len(relative.parts) < 3:
        return None
    group = {"manraw": "Man", "womanraw": "Woman"}.get(relative.parts[-3].lower())
    number, found, song = relative.parts[-2].partition("_")
    phrase = relative.stem.rpartition("_")[2]
    if group is None or not found or not song or not number.isdigit() or not phrase.isdigit():
        return None
    return f"{group}-{int(number)}_{hashlib.sha1(song.encode()).hexdigest()[:8]}_{int(phrase)}.wav"


def opensinger_singer(path: Path) -> str:
    """``Man-24_1a2b3c4d_7.wav`` -> ``opensinger/Man-24``."""
    return "opensinger/" + Path(path).stem.split("_")[0]


#: how a take of each set kept as one archive is named (None: not a take)
ARCHIVE_SET_NAMES = {"m4singer": m4singer_name, "opensinger": opensinger_name}


def fetch_archive_set(folder: Path, name: str, cache: Path, sets_repo: str = "") -> int:
    """A set its authors hand out as one archive on Google Drive (M4Singer, OpenSinger): the archive into
    ``cache``, checked (its size, its sha256 where one is known, and every file in it as it is unpacked), unpacked
    there and deleted, and each take a second name in ``folder`` (a link, not a copy).

    The archive is asked of ``sets_repo`` first when the run has one (--sets-repo, a dataset repo of the run's
    own account): Google Drive stops handing a file out for up to a day once many have fetched it. When it came
    from Drive it is put into ``sets_repo`` before it is unpacked. Returns the number of takes there, 0 when the
    set is not whole (it is gone on with at the next try, and what arrived is not fetched twice). Once whole it
    is not fetched again (``.fetched``)."""
    info = NONCOMMERCIAL_SOURCES[name]
    marker = folder / ".fetched"
    if marker.exists():
        with contextlib.suppress(OSError, ValueError):
            takes = int(marker.read_text().strip())
            log(f"{name}: {takes:,} takes already on disk, not downloaded again")
            return takes
    began = time.time()
    cache.mkdir(parents=True, exist_ok=True)
    archive = cache / info["file"]
    checksum = f"sha256:{info['sha256']}" if info.get("sha256") else ""
    if not archive_extracted(cache, info["file"]):
        route = "the disk"
        if not (archive.exists() and verify_file(archive, info["bytes"], checksum) is None):
            route = ""
            if sets_repo:
                try:
                    if sets_repo_has(sets_repo, info["file"]):
                        from huggingface_hub import hf_hub_download

                        got = Path(hf_hub_download(sets_repo, f"sets/{info['file']}", repo_type="dataset",
                                                   local_dir=str(cache / "copy"), token=token()))  # fmt: skip
                        problem = verify_file(got, info["bytes"], checksum)
                        if problem is not None:
                            got.unlink(missing_ok=True)
                            raise OSError(f"the copy there is not the authors' archive ({problem})")
                        os.replace(got, archive)
                        shutil.rmtree(cache / "copy", ignore_errors=True)
                        route = sets_repo
                    else:
                        log(f"{name}: {info['file']} is not in {sets_repo} yet; asking Google Drive")
                except Exception as error:
                    log(f"!! {name}: not fetched from {sets_repo} ({type(error).__name__}: {str(error)[:120]}); "
                        "asking Google Drive")  # fmt: skip
            if not route:
                size = drive_answers(info["drive"])  # (Drive's own words when it refuses, not a broken file)
                if size != info["bytes"]:
                    raise OSError(f"the file on Google Drive is {size:,} bytes and the archive this program knows "
                                  f"is {info['bytes']:,}: it has changed, and is not taken unread")  # fmt: skip
                download(drive_url(info["drive"]), archive, size=info["bytes"], checksum=checksum)
                route = "Google Drive"
        log(f"{name}: {info['file']} ({info['bytes'] / 1e9:.1f} GB) whole, from {route}")
        if sets_repo and route == "Google Drive":
            keep_in_sets_repo(sets_repo, archive, name)
        extract_archives(cache, delete=True)
        if not archive_extracted(cache, info["file"]):
            log(f"!! {name}: {info['file']} was not unpacked; it is gone on with at the next try")
            return 0
    folder.mkdir(parents=True, exist_ok=True)
    name_of = ARCHIVE_SET_NAMES[name]
    takes, singers = 0, set()
    for path in sorted((cache / "extracted").rglob("*.wav")):
        kept = name_of(path.relative_to(cache / "extracted"))
        if kept is None:
            continue
        keep_as(path, folder / kept)
        takes += 1
        singers.add(kept.split("_")[0])
    # whole: every singer the archive has, and all but a hundredth of its takes
    whole = len(singers) >= info["singers"] and takes >= 0.99 * info["takes"]
    log(f"{'' if whole else '!! '}{name}: {takes:,} takes of {len(singers)} singers in {time.time() - began:.0f} s "
        f"({NONCOMMERCIAL_NAMES['raw/' + name]})"
        + ("" if whole else f"; the set has {info['singers']} singers and {info['takes']:,} takes: it is not whole, "
                            "and is gone on with at the next try"))  # fmt: skip
    if not whole:
        return 0
    marker.write_text(str(takes))
    return takes


def ace_share(hours: float) -> float:
    """The share of each ACE set's takes that ``hours`` of the two together (--ace-hours) keeps: none for no
    hours, and never less than ACE_LEAST_HOURS come to (a voice with no take, or one, cannot be shown)."""
    hours = float(hours or 0.0)
    return min(1.0, max(ACE_LEAST_HOURS, hours) / ACE_HOURS) if hours > 0 else 0.0


def ace_segment(name: str, segment_id: str) -> tuple[str, str, int] | None:
    """``(singer, song, number)`` of a phrase of an ACE set, from its id: ``acesinger_7#2001000012`` ->
    ``("s07", "2001", 12)`` in ACE-Opencpop, ``kising_hiragi-yuki_421_003`` -> ``("hiragi-yuki", "421", 3)`` in
    ACE-KiSing. None for an id of another shape."""
    if name == "ace-opencpop":
        found = re.fullmatch(r"acesinger_(\d+)#(\d{4})(\d{6})", segment_id)
        return (f"s{int(found.group(1)):02d}", found.group(2), int(found.group(3))) if found else None
    found = re.fullmatch(r"kising_(.+)_(\d+)_(\d+)", segment_id)
    if not found:
        return None
    singer = re.sub(r"[^a-z0-9]+", "-", found.group(1).lower()).strip("-")
    return (singer, found.group(2), int(found.group(3))) if singer else None


def ace_kept(name: str, song: str, group: int, share: float) -> bool:
    """Whether the take ``group`` of ``song`` (its phrases' numbers over ACE_JOIN) is among the ``share`` of the
    set that is kept. The singer is not asked: a take that is kept is kept in every voice, so that each one has
    the others singing the same phrases. A larger share keeps every take a smaller one does."""
    return zlib.crc32(f"{name}:{song}:{group}".encode()) % 10000 < round(10000 * share)


def ace_take_name(short: str, singer: str, song: str, numbers: list[int]) -> str:
    """The file a take is kept under: ``aceo-s07__2001-000010-000012-3.flac`` (set and singer, then the song, the
    first and the last phrase it holds and how many). Two takes with the same end hold the same phrases."""
    return f"{short}-{singer}__{song}-{min(numbers):06d}-{max(numbers):06d}-{len(numbers)}.flac"


def ace_singer(path: Path) -> str:
    """``aceo-s07__2001-000010-000012-3.flac`` -> ``ace-opencpop/s07``."""
    short, _, singer = Path(path).stem.split("__")[0].partition("-")
    name = next((n for n, info in NONCOMMERCIAL_SOURCES.items() if info.get("short") == short), "ace")
    return f"{name}/{singer}"


def same_phrases(path: Path) -> str:
    """What a take of an ACE set sings, the same word for every voice that sings it:
    ``aceo-s07__2001-000010-000012-3.flac`` -> ``aceo:2001-000010-000012-3``. "" for any other file."""
    head, found, tail = Path(path).name.split(".")[0].partition("__")
    short = head.split("-")[0]
    known = any(info.get("short") == short for info in NONCOMMERCIAL_SOURCES.values())
    return f"{short}:{tail}" if found and tail and known else ""


def ace_takes(rows, name: str, share: float):
    """The takes of one shard of an ACE set: ``(file name, [sound of each phrase])`` for each run of phrases that
    belong to one take (same singer, same song, numbers in the same ACE_JOIN) and are kept. ``rows`` gives
    ``(segment id, sound)`` in the shard's order, which is by singer and then by phrase. A take cut in two by the
    end of a shard comes out as two shorter takes, each under its own name."""
    short = NONCOMMERCIAL_SOURCES[name]["short"]
    key, numbers, sounds = None, [], []
    for segment_id, sound in rows:
        found = ace_segment(name, str(segment_id))
        if found is None or not sound:
            continue
        singer, song, number = found
        here = (singer, song, number // ACE_JOIN)
        if here != key:
            if numbers:
                yield ace_take_name(short, key[0], key[1], numbers), sounds
            key, numbers, sounds = here, [], []
        if ace_kept(name, song, number // ACE_JOIN, share):
            numbers.append(number)
            sounds.append(sound)
    if numbers:
        yield ace_take_name(short, key[0], key[1], numbers), sounds


def write_ace_take(target: Path, sounds: list[bytes]) -> bool:
    """One take from the sound files of its phrases (each a whole WAV as the set holds it), one after the other,
    as FLAC: the same samples in half the room (measured on 18 real takes: 48 % of the WAV, read back the same).
    Written under another name first: a file that is there is whole. False when a phrase does not read, is
    empty, or is at another rate than the first: the take is then left out."""
    import io

    import numpy as np
    import soundfile

    parts, rate = [], None
    for sound in sounds:
        try:
            wave, here = soundfile.read(io.BytesIO(sound), dtype="int16", always_2d=True)
        except Exception:
            return False
        if wave.shape[0] == 0 or (rate is not None and here != rate):
            return False
        rate = here
        parts.append(wave if wave.shape[1] == 1 else wave.astype(np.int32).mean(1, keepdims=True).astype(np.int16))
    if not parts:
        return False
    # (the spare is not a sound file by its name: one left behind by a kill is never prepared as a clip)
    spare = target.with_name(f"{target.stem}.{os.getpid()}.{threading.get_ident()}.part")
    try:
        soundfile.write(str(spare), np.concatenate(parts)[:, 0], rate, subtype="PCM_16", format="FLAC")
        os.replace(spare, target)
    finally:
        spare.unlink(missing_ok=True)
    return True


def fetch_ace(folder: Path, name: str, cache: Path, hours: float) -> int:
    """The takes of an ACE set from the Hub into ``folder``: each shard of its train split is fetched, its phrases
    joined into takes (:func:`ace_takes`) and written as sound files, and the shard deleted, four shards at a
    time. Only the share of the set that ``hours`` keeps is written. A shard that was unpacked is not fetched
    again by a later try. Returns the number of takes there, 0 when the set is not whole: a shard failed, or
    fewer voices or takes are there than the set has. Once whole it is not fetched again (``.fetched``) unless
    more hours are asked for than it was fetched with."""
    from concurrent.futures import ThreadPoolExecutor

    info = NONCOMMERCIAL_SOURCES[name]
    share = ace_share(hours)
    marker, state_file = folder / ".fetched", folder / ".shards.json"
    with contextlib.suppress(OSError, ValueError, KeyError, TypeError):
        was = json.loads(marker.read_text())
        if float(was["share"]) >= share - 1e-9:
            log(f"{name}: {int(was['takes']):,} takes already on disk, not downloaded again")
            return int(was["takes"])
    try:
        import pyarrow.parquet as parquet
    except ImportError as error:
        raise RuntimeError(f"{name} is kept on the Hub as parquet files, which need pyarrow to read: "
                           "pip install pyarrow") from error  # fmt: skip
    from huggingface_hub import hf_hub_download, list_repo_files

    shards = sorted(f for f in list_repo_files(info["hub"], repo_type="dataset", token=token())
                    if re.fullmatch(r"data/train-\d+-of-\d+\.parquet", f))  # fmt: skip
    if not shards:
        raise RuntimeError(f"{name}: no train shard is listed in {info['hub']}")
    folder.mkdir(parents=True, exist_ok=True)
    done: set[str] = set()
    with contextlib.suppress(OSError, ValueError, KeyError, TypeError):
        state = json.loads(state_file.read_text())
        if abs(float(state["share"]) - share) < 1e-9:  # another share is other takes: every shard is read again
            done = set(state["done"]) & set(shards)
    todo = [s for s in shards if s not in done]
    log(f"{name}: {len(shards)} shards on the Hub ({info['gb']:.0f} GB), {len(done)} unpacked by an earlier try; "
        f"{share:.0%} of its takes are kept ({share * info['hours']:.0f} h of {info['hours']:.0f} h)")  # fmt: skip
    began, lock, failed = time.time(), threading.Lock(), []

    def one(shard: str) -> None:
        if should_stop():
            return
        try:
            path = Path(hf_hub_download(info["hub"], shard, repo_type="dataset", local_dir=str(cache),
                                        token=token()))  # fmt: skip
            file = parquet.ParquetFile(path)

            def rows():
                for batch in file.iter_batches(batch_size=64, columns=["segment_id", "audio"]):
                    ids, sounds = batch.column("segment_id").to_pylist(), batch.column("audio").to_pylist()
                    for segment_id, sound in zip(ids, sounds, strict=True):
                        yield segment_id, (sound or {}).get("bytes")

            for take, sounds in ace_takes(rows(), name, share):
                if should_stop():
                    return
                if not (folder / take).exists():
                    write_ace_take(folder / take, sounds)
            file.close()
            path.unlink(missing_ok=True)
            with lock:
                done.add(shard)
                state_file.write_text(json.dumps({"share": share, "done": sorted(done)}))
        except Exception as error:
            if getattr(error, "errno", None) == errno.ENOSPC:
                raise  # a full disk does not empty itself
            with lock:
                failed.append(f"{Path(shard).name}: {type(error).__name__}: {str(error)[:80]}")

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(one, todo))
    takes = sorted(p.name for p in folder.glob(f"{info['short']}-*__*.flac"))
    singers = {ace_singer(Path(t)) for t in takes}
    # a set that is whole has every shard unpacked and all of its voices (a shard that fails says so: it is not
    # counted as unpacked)
    whole = not failed and len(done) == len(shards) and len(singers) >= info["singers"]
    log(f"{'' if whole else '!! '}{name}: {len(takes):,} takes of {len(singers)} voices in "
        f"{time.time() - began:.0f} s (CC BY-NC 4.0)"
        + ("" if whole else f"; {len(done)} of {len(shards)} shards unpacked"
           + (f", {len(failed)} failed ({failed[0]})" if failed else "")
           + f"; the set has {info['singers']} voices: it is not whole, and is gone on with at the next "
           "try"))  # fmt: skip
    if not whole:
        return 0
    shutil.rmtree(cache, ignore_errors=True)
    marker.write_text(json.dumps({"takes": len(takes), "share": share}))
    return len(takes)


def vocalset_singer(path: Path) -> str:
    """``f1_arpeggios_belt_c_a.wav`` -> ``vocalset/f1``. When the singer's folder (``FULL/female2``) names a
    benchmark singer and the file name does not agree, the folder decides: the singers held out must stay out."""
    name = "vocalset/" + path.stem.split("_")[0].lower()
    for part in Path(path).parts:
        found = re.fullmatch(r"(fe)?male(\d+)", part.lower())
        if found:
            folder = f"vocalset/{'f' if found.group(1) else 'm'}{found.group(2)}"
            if folder != name and benchmark_singer(folder):
                return folder
    return name


def vocalset_technique(path: Path) -> str:
    """The technique of a VocalSet take, from its folder (``.../arpeggios/belt/f1_arpeggios_belt_c_a.wav``)."""
    name = path.parent.name.lower()
    return VOCALSET_TECHNIQUES.get(name, name or "plain")


def stage_prepare(args) -> None:
    import torch

    from helix_lm.audio.data import RESAMPLER
    from helix_lm.music.data import PITCH_TRACKER, find_audio, prepare_uploads, refresh_pitch
    from helix_lm.music.prepare_cache import RULE
    from helix_lm.music.separation import try_pretrained

    root = Path(args.root)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # the separator is fetched only when something is to be separated (until 2.9.2 at every start, the rehearsal's
    # too, through a download with no timeout, for nothing)
    separate = None
    if args.uploads_are_mixtures and has_audio(root / "uploads"):
        separate = try_pretrained("htdemucs")
        log("separator:", "HT-Demucs (MIT)" if separate else "none (install demucs); full songs will be rejected")
    log(f"measurements on {device}, {loader_workers(args.prepare_workers)} workers")
    manifests = {}
    # folder, full songs, accent, song analysis, singer of a file, domain, the dryness gate, technique of a file.
    # VocalSet was recorded in a studio booth: its room is measured and written down, never a reason to turn a
    # take away. Uploads and speech found in the wild go through the gate.
    sources = [
        ("uploads", args.uploads_are_mixtures, args.upload_accent, True, None, "singing", True, None),
        ("raw/vocalset", False, "unknown", True, vocalset_singer, "singing", False, vocalset_technique),
        ("raw/dagstuhl-choirset", False, "unknown", True, None, "choir", True, None),
        ("raw/esmuc", False, "unknown", True, None, "choir", True, None),
        ("raw/gtsinger", False, "unknown", True, gtsinger_singer, "singing", False, gtsinger_technique),
        # M4Singer and OpenSinger (2.9.9): phrases of songs sung in a studio
        ("raw/m4singer", False, "unknown", True, m4singer_singer, "singing", False, None),
        ("raw/opensinger", False, "unknown", True, opensinger_singer, "singing", False, None),
        # the ACE sets: renditions of a known score by a synthesizer, dry by making; no song analysis
        ("raw/ace-opencpop", False, "unknown", False, ace_singer, "singing", False, None),
        ("raw/ace-kising", False, "unknown", False, ace_singer, "singing", False, None),
        ("raw/emilia-yodas", False, "unknown", False, emilia_speaker, "speech", True, None),  # no song analysis
    ]
    for folder, is_mixture, accent, analysis, singer_of, domain, gate, technique_of in sources:
        path = root / folder
        if not path.exists() or not find_audio([path]):
            continue
        if folder in NONCOMMERCIAL_FOLDERS and not noncommercial(args):
            log(f"{folder}: on disk but licensed for non-commercial use only; left out "
                "(--train-on-noncommercial prepares and trains on it)")  # fmt: skip
            continue
        out = root / "prepared" / folder.replace("/", "_")
        known = None
        if (out / "manifest.json").exists() and not args.force:
            try:
                known = json.loads((out / "manifest.json").read_text())
                list(known["clips"])
            except (OSError, ValueError, KeyError, TypeError):  # cut short: made again from the clips' records
                log(f"{folder}: its manifest does not read; it is made again from the clips done")
                known = None
        added = files_added(path, known) if known is not None else []
        if added:  # files that came after the folder was prepared (a speech archive fetched later, uploads)
            log(f"{folder}: {len(added)} files came after it was prepared; they are prepared now")
            known = None
        if known is not None:
            manifests[folder] = known
            if manifests[folder].get("rule") != RULE:  # prepared by 2.6.0 or before: the dryness check was wrong
                log(f"{folder}: prepared under an older dryness check; its clips are measured again")
                del manifests[folder]
            elif manifests[folder].get("resampler") != RESAMPLER:
                # prepared by 2.8.0 or before: files at 44.1 or 48 kHz were brought to the run's rate with their top
                # octave folded back into the band. Those clips are measured again; clips at the run's own rate
                # were never resampled and are kept as they are
                log(f"{folder}: prepared with the resampler of 2.8.0, which folded the top octave of files at "
                    "other rates back into the band; those clips are prepared again")  # fmt: skip
                del manifests[folder]
            else:
                if manifests[folder].get("pitch_tracker") != PITCH_TRACKER:  # prepared by 2.3 or before
                    manifests[folder] = refresh_pitch(out, manifests[folder], args.sample_rate, device=device,
                                                      should_stop=should_stop, log=log)  # fmt: skip
                continue
        from helix_lm.music.prepare_cache import progress

        files = find_audio([path])
        ready, _ = progress(out, files)
        log(f"preparing {folder}: {len(files)} files" + (f", {ready} done by an earlier run" if ready else ""))
        began = time.time()

        def said(done: int, total: int, folder=folder, began=began) -> None:
            rate = done / max(1e-6, time.time() - began)
            left = (total - done) / max(rate, 1e-6) / 60
            log(f"  {folder}: {done:,} of {total:,} clips ({rate:.0f} a second, about {left:.0f} min left)")

        workers = loader_workers(args.prepare_workers)
        threads = torch.get_num_threads()
        if workers > 1:  # one compute thread for each worker: 22 workers with a full pool each fought for the cores
            torch.set_num_threads(1)
        try:
            manifests[folder] = prepare_uploads(
                [path],
                out,
                sample_rate=args.sample_rate,
                singer=folder,
                accent=accent,
                mixtures=is_mixture,
                separate=separate,
                log=log if folder == "uploads" else (lambda *_: None),
                device=device,
                analysis=analysis,
                workers=workers,
                singer_of=singer_of,
                domain=domain,
                should_stop=should_stop,
                gate=gate,
                technique_of=technique_of,
                progress=said,
            )
        finally:
            torch.set_num_threads(threads)
        if manifests[folder].get("pitch_tracker") != PITCH_TRACKER:  # clips kept from a run with an older tracker
            manifests[folder] = refresh_pitch(out, manifests[folder], args.sample_rate, device=device,
                                              should_stop=should_stop, log=log)  # fmt: skip
        made = manifests[folder]
        clips = max(1, len(made.get("clips", [])))
        log(f"  {folder}: {made['accepted']:,} of {clips:,} clips accepted, "
            f"{made.get('accepted_hours', made['hours']):.1f} h of {made['hours']:.1f} h")  # fmt: skip
        reasons: dict[str, int] = {}
        for clip in made.get("clips", []):
            if not clip.get("accepted"):
                key = re.sub(r"[0-9.]+", "N", str(clip.get("reason", "")))[:60]
                reasons[key] = reasons.get(key, 0) + 1
        worst = sorted(reasons.items(), key=lambda kv: -kv[1])[:3]
        if reasons:  # always said: a file that does not read, or that the stage died on, is not silent
            sure = made["accepted"] >= 0.5 * clips
            log(f"{'  ' if sure else '!! '}{folder}: the clips turned away, by reason: {worst}")
    hours = sum(m.get("accepted_hours", m.get("hours", 0)) for m in manifests.values())
    accepted = sum(m.get("accepted", 0) for m in manifests.values())
    all_gaps = [g for m in manifests.values() for g in m.get("gaps", [])]
    log(f"prepared: {accepted:,} clips accepted, {hours:.1f} h to train on; gaps: {all_gaps[:6]}")
    if accepted == 0:
        raise RuntimeError("no clip was accepted by the prepare stage: there is nothing to train on")
    (root / "prepared" / "summary.json").write_text(
        json.dumps({"hours": hours, "accepted": accepted, "sources": list(manifests)}, indent=1)
    )
    mark(root, "prepare")


# ------------------------------------------------------------------------------------------ codec --
class CheckFailed(RuntimeError):
    """The machine or the account cannot run the program. It stops at once and is not tried again: a stage
    started again cannot grow a GPU."""


def train_device(args):
    """The card the stage trains on. Without one, training would crawl on the CPU through the paid hours and
    get nowhere, so the stage refuses to start unless --allow-cpu is given (tests and rehearsals)."""
    import torch

    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(args, "allow_cpu", False) or os.environ.get("HELIX_ALLOW_CPU") == "1":
        return torch.device("cpu")
    raise CheckFailed(
        "no GPU is visible to PyTorch (torch.cuda.is_available() is False): training will not run on the CPU. "
        "Check nvidia-smi and that PyTorch is a CUDA build; --allow-cpu trains on the CPU anyway, for a test"
    )


def cosine_rate(step: int, progress: float, warmup: int, floor: float) -> float:
    """The share of its full learning rate a stage uses now: a linear warm-up over its first steps, then a cosine
    from 1 down to ``floor`` as the stage's hours run out (``progress`` from 0 to 1). A run of a few hours at a
    constant rate ends while the weights are still being thrown about; this lets them settle."""
    warm = min(1.0, (step + 1) / max(1, warmup))
    return warm * (floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, progress)))))


def full_rates(optimizers) -> list[list[float]]:
    """The learning rates the optimizers were built with, read before a checkpoint puts scheduled ones back."""
    from helix_lm.optim.muon import unwrap_optimizers

    return [[g["lr"] for g in o.param_groups] for optimizer in optimizers for o in unwrap_optimizers(optimizer)]


def set_rates(optimizers, full: list[list[float]], factor: float) -> None:
    from helix_lm.optim.muon import unwrap_optimizers

    real = [o for optimizer in optimizers for o in unwrap_optimizers(optimizer)]
    for optimizer, rates in zip(real, full, strict=True):
        for group, rate in zip(optimizer.param_groups, rates, strict=True):
            group["lr"] = rate * factor


class Average:
    """A slow copy of the weights (an exponential moving average over the last few thousand steps), kept beside
    the ones being trained and saved for use. Each step throws the weights about; their average sits nearer the
    middle of where they wander, and what is sampled from it is cleaner. It costs no training hours."""

    def __init__(self, modules: dict, decay: float, every: int = 4) -> None:
        import copy

        self.modules, self.decay, self.every, self.updates = modules, decay, every, 0
        self.copies = {name: copy.deepcopy(m).requires_grad_(False).eval() for name, m in modules.items()}

    def load(self, state: dict | None) -> None:
        for name, copy_ in self.copies.items():
            saved = (state or {}).get(f"ema_{name}")
            if saved:
                copy_.load_state_dict(saved)
        self.updates = int((state or {}).get("ema_updates", 0))

    def update(self, step: int) -> None:
        import torch

        if step % self.every:
            return
        self.updates += 1
        decay = min(self.decay**self.every, (1 + self.updates) / (10 + self.updates))  # short memory at first
        with torch.no_grad():
            for name, module in self.modules.items():
                for kept, now in zip(self.copies[name].parameters(), module.parameters(), strict=True):
                    kept.lerp_(now.detach(), 1 - decay)
                for kept, now in zip(self.copies[name].buffers(), module.buffers(), strict=True):
                    kept.copy_(now)

    def state(self) -> dict:
        return {**{f"ema_{name}": c.state_dict() for name, c in self.copies.items()}, "ema_updates": self.updates}


def trained_weights(state: dict) -> tuple[dict, dict]:
    """``(model weights, speaker encoder weights)`` to use from a checkpoint: the averaged ones when it has them."""
    return state.get("ema_model") or state["model"], state.get("ema_speaker") or state["speaker"]


def voice_contrast(shown, own, singers, temperature: float = 0.1):
    """The speaker encoder's own lesson: the voice read from the reference clip (``shown (B, D)``) must be nearer
    to the voice read from the clip being sung (``own``) than to any other singer's in the batch, both ways.
    Clips of the same singer in the batch all count as right answers. Without it the encoder is trained only
    through what the model does with its output, and nothing says two singers must not land on one point."""
    same = singers[:, None] == singers[None, :]
    scores = shown.float() @ own.float().T / temperature
    minus = float("-inf")
    forth = -scores.log_softmax(-1).masked_fill(~same, minus).logsumexp(-1).mean()
    back = -scores.T.log_softmax(-1).masked_fill(~same.T, minus).logsumexp(-1).mean()
    return 0.5 * (forth + back)


def load_teacher(device):
    """A frozen HuBERT (base, trained on LibriSpeech; Apache-2.0) to teach the codec's first codebook what is
    being said: ``teach(waves (B, N), rate) -> (B, T, 768)`` features at 50 a second, or None when its weights
    cannot be fetched. The codec then still trains, without this lesson. From 2.7 the model is the one written
    out in :mod:`helix_lm.audio.content`, so neither ``transformers`` nor ``torchaudio`` is needed for it. The
    teacher is used in training only: nothing of it is saved or needed afterwards."""
    from helix_lm.music.regularize import resample_to

    try:
        from helix_lm.audio.content import load_hubert

        model = load_hubert(device)
    except Exception as error:
        log(f"codec: no teacher for the content codes ({type(error).__name__}: {str(error)[:80]}). Going on "
            "without")  # fmt: skip
        return None

    def teach(waves, rate: int):
        return model.features(resample_to(waves, round(waves.shape[-1] * 16000 / rate)), chunk=64)

    return teach


#: which backend a run uses once that is settled, by root folder
PRETRAINED_REPOS = "nvidia/bigvgan_v2_24khz_100band_256x (MIT) and facebook/hubert-base-ls960 (Apache-2.0)"


def new_pretrained(device, units: int = 2048, fallback: Path | None = None):
    """The pretrained backend, its units not fitted yet: BigVGAN v2 and HuBERT base. From ``fallback`` (the run's
    codec.pt, which holds both) when it is there, so nothing is fetched; else from the Hub (once, then its
    cache), asked again when the network fails. Until 2.9.2 a resumed run on a new machine fetched them at the
    check and again at the units stage, with no second try. With HELIX_TINY_PRETRAINED=1 a stand-in of small
    random networks instead (tests: the plumbing is the same and nothing is downloaded)."""
    from helix_lm.audio.pretrained import MelCodec, MelCodecConfig

    if os.environ.get("HELIX_TINY_PRETRAINED") == "1":
        return MelCodec.tiny(min(units, 64)).to(device)
    if fallback is not None and Path(fallback).exists():
        try:
            import torch

            state = torch.load(fallback, map_location="cpu")
            if state.get("backend") == MelCodec.backend:
                codec = MelCodec(MelCodecConfig(codebook_size=units))
                codec.vocoder.load_state_dict(state["vocoder"])
                codec.content_encoder.load_state_dict(state["content"])
                return codec.to(device)
        except Exception as error:
            log(f"pretrained: {Path(fallback).name} does not give the weights ({type(error).__name__}); fetched")
    return patiently(lambda: MelCodec.pretrained(device, units), "pretrained: the weights", tries=4, wait=60.0)


#: where the teacher's weights come from, for the log
TEACHER_REPOS = "Soul-AILab/SoulX-Singer (Apache-2.0) and openai/whisper-base (MIT)"


def pretrained_problem() -> str | None:
    """None when the vocoder and the content model can be fetched and built, else why not."""
    try:
        new_pretrained("cpu")
    except Exception as error:
        return f"{type(error).__name__}: {str(error)[:120]}"
    return None


def backend_of(args, root: Path | None = None) -> str:
    """``"pretrained"`` or ``"own"``: where a run's frames, content codes and sound come from. A codec file
    already in the run decides (also one pulled from the Hub: a run goes on as it began); then --backend; and
    ``auto`` takes the pretrained parts when they can be fetched and this package's own codec when not. A
    caller that names no backend at all gets the codec of 2.6, as before."""
    settled = getattr(args, "_backend", None)
    if settled:
        return settled
    root = root if root is not None else getattr(args, "root", None)
    ckpt = Path(root) / "codec" / "codec.pt" if root is not None else None
    asked = getattr(args, "backend", "own")
    if ckpt is not None and (ckpt.exists() or backup_of(ckpt).exists()):
        choice = checkpoint_meta(ckpt).get("backend") or checkpoint_meta(backup_of(ckpt)).get("backend")
        if not choice:  # no sidecar says: look into the file once (a codec file from before 2.7 is "own")
            import torch

            try:
                choice = torch.load(ckpt if ckpt.exists() else backup_of(ckpt), map_location="cpu").get("backend")
            except Exception:
                choice = None
            choice = choice or "own"
        if asked not in ("auto", choice):
            log(f"backend: this run already has a codec file of the {choice} backend; going on with it "
                f"(--backend {asked} is for a new run)")  # fmt: skip
    elif asked != "auto":
        choice = asked
    else:
        problem = pretrained_problem()
        choice = "pretrained" if problem is None else "own"
        if problem:
            log(f"backend: the pretrained parts cannot be loaded ({problem}); this run trains the package's own "
                "codec instead")  # fmt: skip
    args._backend = choice
    return choice


def settle_backend(args) -> str:
    """Decide the backend once for the run and move the hours where they are used: with the pretrained backend
    no codec and no refiner are trained, so their hours go to the singing model."""
    backend = backend_of(args)
    if backend == "pretrained" and not getattr(args, "_hours_moved", False):
        moved = max(0.0, args.codec_hours) + max(0.0, args.refiner_hours)
        args.train_hours += moved
        args.codec_hours = args.refiner_hours = 0.0
        args._hours_moved = True
        log(f"backend: pretrained ({PRETRAINED_REPOS}). No codec and no refiner are trained; their {moved:.1f} h "
            f"go to the singing model, which now has {args.train_hours:.1f} h")  # fmt: skip
    elif backend == "own":
        log("backend: own (this run trains its codec and refiner before the singing model)")
        if teacher_on(args):
            # a rendition's words are checked by how the pretrained content model's features move; a codec that
            # only gives codes cannot check them (the codes know the singer), and unchecked pairs are not taught
            log("teacher: its pairs are checked with the pretrained backend's content model. With --backend own "
                f"none are made, and its {args.teacher_hours:.1f} h go to the singing model")  # fmt: skip
            args.train_hours += args.teacher_hours
            args.teacher_hours = 0.0
    return backend


def stage_units(args) -> None:
    """The codec stage of the pretrained backend. Nothing is trained: the vocoder (BigVGAN v2) and the content
    model (HuBERT base) are fetched; the content model's features of a sample of the prepared audio are cut
    into units by k-means; the mean and spread of that audio's log-mel are measured; and all of it is saved as
    the run's codec file, whole, so the model can be used later without fetching anything. Minutes on a GPU."""
    import torch

    from helix_lm.audio.content import fit_units
    from helix_lm.audio.data import read_wave
    from helix_lm.music.inputs import at_level

    root = Path(args.root)
    device = train_device(args)
    codec_file = root / "codec" / "codec.pt"
    size = getattr(args, "size", None)
    if size and (root / "runs" / size / "latest.pt").exists() and codec_file.exists():
        # a singing model learned what each unit number means: new units would give the numbers new meanings
        log("units: the singing model learned on the units in codec/codec.pt; they are kept (to fit new ones, move "
            f"runs/{size} away first: the model would have to learn again)")  # fmt: skip
        mark(root, "codec")
        return
    # the clips the run trains on (accepted, with their files, in a set it may use), never a benchmark singer's
    files = sorted({Path(r["dir"]) / f"{Path(r['path']).stem}.vocal.wav" for r in prepared_records(root, args)})
    files = [f for f in files if not benchmark_file(f)]
    if not files:
        raise CheckFailed("units: no prepared audio to fit the content units on: the data and prepare stages found "
                          "nothing to prepare. Nothing was trained")  # fmt: skip
    began = time.time()
    fallback = Path(getattr(args, "pretrained_file", "") or codec_file)
    codec = new_pretrained(device, args.units, fallback)
    g = torch.Generator().manual_seed(0)

    def draw(pool: list, count: int) -> list:
        return [pool[i] for i in torch.randperm(len(pool), generator=g).tolist()[: max(0, count)]]

    # a singer's spoken take (VocalSet's read their words) is speech too, as prepared_records counts it
    said = lambda f: "emilia" in str(f) or spoken_take(f.name.removesuffix(".vocal.wav"))  # noqa: E731
    spoken = [f for f in files if said(f)]
    sung = [f for f in files if not said(f)]
    count = min(len(files), args.unit_clips)
    chosen = draw(sung, max(count // 2, count - len(spoken)))  # half sung: the units must tell sung vowels apart
    chosen += draw(spoken, count - len(chosen))
    hop = codec.config.hop
    crop = int(6.0 * args.sample_rate) // hop * hop
    limit = 1_500_000 if device.type == "cuda" else 200_000  # feature vectors the k-means is fitted on
    per_clip = max(8, limit // max(1, len(chosen)))
    log(f"units: {len(chosen)} clips ({min(len(sung), len(chosen))} sung at most) through the content model on "
        f"{device}")  # fmt: skip
    kept, total, total_sq, values = [], 0.0, 0.0, 0
    for start in range(0, len(chosen), 32):
        if should_stop():
            stop_if_session_ends(args, "codec (the units are fitted at the next start)")
        waves = []
        for path in chosen[start : start + 32]:
            try:
                wave = read_wave(path, args.sample_rate)
            except Exception as error:  # a file cut short: one clip fewer
                log(f"units: {path.name} does not read ({type(error).__name__}); left out")
                continue
            if wave.shape[-1] < crop:
                wave = torch.nn.functional.pad(wave, (0, crop - wave.shape[-1]))
            at = int(torch.randint(0, wave.shape[-1] - crop + 1, (), generator=g))
            waves.append(wave[at : at + crop])
        if not waves:
            continue
        batch = torch.stack(waves).to(device)
        peaks = 0.95 * (0.3 + 0.7 * torch.rand(batch.shape[0], 1, generator=g)).to(device)
        batch = at_level(batch, peaks)[0]  # at the levels training puts clips to
        features = codec.features(batch)
        flat = features.reshape(-1, features.shape[-1])
        want = per_clip * batch.shape[0]
        if flat.shape[0] > want:
            flat = flat[torch.randperm(flat.shape[0], generator=g)[:want].to(device)]
        kept.append(flat)
        mel = (codec.listen(batch) * codec.config.mel_std + codec.config.mel_mean).double()
        total, total_sq, values = total + float(mel.sum()), total_sq + float(mel.pow(2).sum()), values + mel.numel()
        if (start // 32) % 20 == 19:
            log(f"units: {start + 32} of {len(chosen)} clips heard")
    features = torch.cat(kept)
    finite = torch.isfinite(features).all(-1)
    if not bool(finite.all()):  # one vector that is not a number pulls every centre to it: every frame unit 0
        log(f"!! units: {int((~finite).sum())} feature vectors that are not numbers left out of the fit")
        features = features[finite]
    if features.shape[0] < 16:
        raise RuntimeError("units: too few feature vectors to fit the content units on")
    mean = total / max(values, 1)
    spread = math.sqrt(max(total_sq / max(values, 1) - mean * mean, 1e-6))
    units = min(args.units, max(16, features.shape[0] // 40))
    centres, report = fit_units(features, units, iterations=50, log=log)
    if not (bool(torch.isfinite(centres).all()) and math.isfinite(mean) and math.isfinite(spread)):
        raise RuntimeError("units: the fitted units or the log-mel level are not numbers; not saved")
    if float(report.get("perplexity", 0.0)) < 2.0:  # every frame one unit: the model would hear no words at all
        raise RuntimeError(f"units: the fit collapsed (perplexity {report.get('perplexity', 0):.2f}, "
                           f"{report.get('used', 0):.0%} of the units in use); not saved")  # fmt: skip
    codec.set_units(centres, mean, spread)
    report.update(clips=len(chosen), mel_mean=mean, mel_std=spread, seconds=time.time() - began)
    (root / "codec").mkdir(parents=True, exist_ok=True)
    save_checkpoint({**codec.state(), "step": 1, "hours": 0.0, "units_report": report}, codec_file)
    (root / "codec" / "units.json").write_text(json.dumps(report, indent=1))
    log(f"units: {report['units']} units from {report['vectors']} feature vectors, {report['used']:.0%} in use, "
        f"perplexity {report['perplexity']:.0f}; log-mel mean {mean:.2f}, spread {spread:.2f}; "
        f"{time.time() - began:.0f} s. Saved with the vocoder and the content model as codec/codec.pt")  # fmt: skip
    mark(root, "codec")  # before a stop is answered: a stop now must not fit other units at the next start
    hub_push(args, force=True, reason="content units")  # a new machine takes these, not a fit of its own
    stop_if_session_ends(args, "codec")


def adamw(parameters, lr: float, device, betas=(0.8, 0.99)):
    """AdamW, with its fused kernel on a GPU (one call for all parameters instead of one a tensor)."""
    import torch

    return torch.optim.AdamW(parameters, lr=lr, betas=betas, fused=device.type == "cuda")


def restore_optimizer(optimizer, saved, what: str, device=None) -> None:
    """The optimizer's moments from a checkpoint, so a resumed stage does not start with cold ones. A state that
    does not fit (a checkpoint of 2.6.0 or before has none) is said and left out."""
    if not saved:
        return
    try:
        optimizer.load_state_dict(saved)
        if device is not None:
            for group in optimizer.param_groups:
                if "fused" in group:
                    group["fused"] = device.type == "cuda"
        # a checkpoint is loaded onto the card, and torch leaves the step counter of a plain AdamW where it was
        # loaded: every step then read each counter back from the card, two waits per tensor (1,180 a step for
        # ts-765m after every resume). It lives on the CPU, as in a fresh optimizer
        import torch

        from helix_lm.optim.muon import unwrap_optimizers

        for inner in unwrap_optimizers(optimizer):
            for group in inner.param_groups:
                if group.get("fused") or group.get("capturable"):
                    continue
                for param in group["params"]:
                    slot = inner.state.get(param, {})
                    if torch.is_tensor(slot.get("step")) and slot["step"].device.type != "cpu":
                        slot["step"] = slot["step"].cpu()
    except Exception as error:
        log(f"{what}: the optimizer starts fresh ({type(error).__name__}: {str(error)[:60]})")


def stage_codec(args) -> None:
    import torch

    from helix_lm.audio import AudioCodec, CodecConfig, codec_losses
    from helix_lm.audio.codec import MultiPeriodDiscriminator, discriminator_loss
    from helix_lm.audio.data import read_wave
    from helix_lm.music.data import find_audio

    root = Path(args.root)
    if backend_of(args) == "pretrained":
        stage_units(args)
        return
    if args.codec_hours <= 0:
        log("codec stage skipped (--codec-hours 0)")
        mark(root, "codec")
        return
    device = train_device(args)
    config = CodecConfig.at_frame_rate(args.codec_rate, sample_rate=args.sample_rate)
    ckpt = root / "codec" / "codec.pt"
    state = load_checkpoint(ckpt, device, "codec")
    teach = None
    if args.teacher != "none" and (state is None or int(state["config"].get("semantic_dim", 0)) == 768):
        teach = load_teacher(device)
    if state is not None:
        config = CodecConfig(**state["config"])  # the codec as it was started, whatever the flags say now
    elif teach is not None:
        config = CodecConfig.at_frame_rate(args.codec_rate, sample_rate=args.sample_rate, semantic_dim=768)
    log("codec: the first codebook is taught what is said by a frozen HuBERT" if teach is not None
        else "codec: no teacher; the first codebook learns its content codes alone")  # fmt: skip
    codec, disc = AudioCodec(config).to(device), MultiPeriodDiscriminator().to(device)
    files = find_audio([root / "prepared"])
    files = [f for f in files if f.name.endswith(".vocal.wav") or f.name.endswith(".instrumental.wav")]
    files = [f for f in files if not benchmark_file(f)]  # the benchmark's singers are never trained on
    if not files:
        log("!! no prepared audio; run the prepare stage")
        return
    (root / "codec").mkdir(parents=True, exist_ok=True)  # every stage makes its own folder: no order dependence
    step = 0
    opt_g = adamw(codec.parameters(), 1e-4, device)
    opt_d = adamw(disc.parameters(), 1e-4, device)
    full = full_rates((opt_g, opt_d))
    if state is not None:
        codec.load_state_dict(state["codec"])
        disc.load_state_dict(state["disc"])
        step = state["step"]
        restore_optimizer(opt_g, state.get("opt_g"), "codec", device)
        restore_optimizer(opt_d, state.get("opt_d"), "codec discriminator", device)
    budget = Budget(args.codec_hours, float(state.get("hours", 0.0)) if state else 0.0)
    crop = int(1.5 * args.sample_rate)
    g = torch.Generator().manual_seed(step)
    sizer = BatchSizer(args.batch if args.batch > 0 else (96 if device.type == "cuda" else 4), "codec", device,
                       fixed=args.batch > 0, gain=args.batch_gain)  # fmt: skip
    long_crop = int(crop * 1.2) + 64  # room to play a clip up to a fifth faster and still fill the crop
    # the schedule counts clips, not steps, so a bigger batch does not delay the discriminator
    clips_seen = int(state.get("clips", step * 96)) if state else 0
    speech_files = [f for f in files if "emilia" in str(f)]
    sung_files = [f for f in files if "emilia" not in str(f)] or files
    log(
        f"codec: {len(sung_files)} sung + {len(speech_files)} spoken files (drawn half and half), "
        f"{budget.remaining:.1f} h left of {args.codec_hours} h, resuming at step {step}"
    )

    # the high register must not starve: clips whose F0 reaches 500 Hz get a fixed share of every batch
    high_files = [
        Path(r["dir"]) / f"{Path(r['path']).stem}.vocal.wav"
        for r in prepared_records(root)
        if r["tags"].get("f0_high", 0) >= 500 and not benchmark_singer(r["tags"].get("singer", ""))
    ]
    high_files = [f for f in high_files if f.exists()]
    low_files = [f for f in sung_files if f not in set(high_files)] or sung_files
    log(f"codec: {len(high_files)} high-register files get {args.high_register_share:.0%} of each batch")
    from helix_lm.audio.codec import codebook_usage_by_register, onset_loss, semantic_logits
    from helix_lm.audio.refiner import high_band_loss
    from helix_lm.music.regularize import align_frames, augment_batch, fit_length, shift_timbre

    def pick_file(gen) -> Path:
        draw = float(torch.rand((), generator=gen))
        if high_files and draw < args.high_register_share:
            pool = high_files
        elif speech_files and draw < args.high_register_share + 0.5 * (1 - args.high_register_share):
            pool = speech_files
        else:
            pool = sung_files
        return pool[int(torch.randint(0, len(pool), (), generator=gen))]

    def crop_of(path: Path, length: int, gen) -> torch.Tensor:
        wave = read_wave(path, args.sample_rate)
        if wave.shape[-1] < length:
            wave = torch.nn.functional.pad(wave, (0, length - wave.shape[-1]))
        start = int(torch.randint(0, wave.shape[-1] - length + 1, (), generator=gen))
        return wave[start : start + length]

    def make_batch(gen, n: int) -> torch.Tensor:
        # the workers only read and cut: the rooms, EQ and noise are put on by the GPU, a whole batch at once
        return torch.stack([crop_of(pick_file(gen), long_crop, gen) for _ in range(n)])[:, None]

    def save() -> None:
        if not all_finite(codec, disc):
            raise RuntimeError("codec: a weight is not a number; not saved, going back to the last checkpoint")
        save_checkpoint(
            {
                "codec": codec.state_dict(),
                "disc": disc.state_dict(),
                "opt_g": opt_g.state_dict(),
                "opt_d": opt_d.state_dict(),
                "step": step,
                "clips": clips_seen,
                "config": config.__dict__,
                "hours": budget.elapsed,
            },
            ckpt,
        )

    audit_high = torch.stack([crop_of(f, crop, g) for f in high_files[:16]]) if high_files else None
    audit_low = torch.stack([crop_of(f, crop, g) for f in low_files[:16]]) if high_files else None
    prefetch = Prefetcher(make_batch, lambda: sizer.size, chunk=16, workers=loader_workers(args.loader_workers),
                          seed=step, device=device, mode=args.loader_mode)  # fmt: skip
    log(f"codec: {prefetch.workers} {prefetch.kind} read the clips; rooms, EQ and noise are added on {device}")
    last_save = time.time()
    watch, watch_d = Watch("codec", device), Watch("codec discriminator", device)
    budget.restart()  # the hours count training, not the set-up above
    first_step = step
    while keep_going(budget, root) or one_more(args, step - first_step, root):
        wave = prefetch.get().to(device, non_blocking=True)
        disc_on = clips_seen > CODEC_DISC_AFTER
        set_rates((opt_g, opt_d), full, cosine_rate(step, budget.elapsed / max(budget.hours, 1e-9),
                                                    args.warmup_steps, args.lr_floor))  # fmt: skip
        try:
            wave = wave[:, 0]
            if float(torch.rand(())) < args.transpose_share:  # a higher or lower singer out of a real one: the
                wave = shift_timbre(wave, math.exp(-0.1 + 0.27 * float(torch.rand(()))))  # top register gets clips
            wave = fit_length(wave, crop)
            wave = augment_batch(wave, args.sample_rate, prob=args.augment_prob)[:, None]
            with watch.cast():
                out = codec(wave)
                terms = codec_losses(
                    out,
                    wave,
                    config,
                    discriminator=disc if disc_on else None,
                    time_weight=1.0 if clips_seen < CODEC_TIME_WEIGHT_AFTER else 0.1,
                )
                terms["high_band"] = 2.0 * high_band_loss(out["recon"].float(), wave.float(), args.sample_rate)
                terms["onset"] = args.onset_weight * onset_loss(out["recon"], wave)  # consonants and breaths
                more = terms["high_band"] + terms["onset"]
                if args.invariance_weight > 0:
                    # the same words in another voice must read as the same content codes: the clip played
                    # faster or slower (pitch and formants moved) is encoded again and read against the codes
                    # of the clip itself. What is left in the first codebook is what was said, not who said it
                    amount = 0.05 + 0.13 * float(torch.rand(()))
                    factor = math.exp(amount if float(torch.rand(())) < 0.5 else -amount)
                    other = codec.encoder(shift_timbre(wave[:, 0], factor)).transpose(1, 2).float()
                    codes = out["codes"][:, 0]  # (the frames are picked in full precision: see semantic_logits)
                    read = semantic_logits(codec, align_frames(other, codes.shape[-1], factor)).float()
                    terms["invariance"] = args.invariance_weight * torch.nn.functional.cross_entropy(
                        read.transpose(1, 2), codes
                    )
                    more = more + terms["invariance"]
                if teach is not None and out.get("semantic") is not None:
                    try:
                        few = min(wave.shape[0], 256)  # the teacher hears a part of the batch: enough, and cheap
                        heard = teach(wave[:few, 0], args.sample_rate)
                        told = torch.nn.functional.interpolate(
                            heard.transpose(1, 2), size=out["semantic"].shape[1], mode="linear"
                        ).transpose(1, 2)
                        match = torch.nn.functional.cosine_similarity(out["semantic"][:few].float(), told, dim=-1)
                        terms["semantic"] = 5.0 * (1 - match).mean()
                        more = more + terms["semantic"]
                    except torch.cuda.OutOfMemoryError:
                        raise
                    except Exception as error:  # the lesson is a help, never a reason to stop the stage
                        log(f"!! codec: the teacher failed ({type(error).__name__}: {str(error)[:100]}); going "
                            "on without it")  # fmt: skip
                        teach = None
                terms["total"] = terms["total"] + more
            opt_g.zero_grad(set_to_none=True)
            terms["total"].backward()
            taken = watch.ok(torch.nn.utils.clip_grad_norm_(codec.parameters(), 10.0))
            if taken:
                opt_g.step()
            if taken and disc_on:
                d_loss = discriminator_loss(disc, out["recon"].float(), wave)
                opt_d.zero_grad(set_to_none=True)
                d_loss.backward()
                if watch_d.ok(torch.nn.utils.clip_grad_norm_(disc.parameters(), 1e9)):  # the norm; nothing clipped
                    opt_d.step()
        except torch.cuda.OutOfMemoryError:
            opt_g.zero_grad(set_to_none=True)
            opt_d.zero_grad(set_to_none=True)
            del wave
            out = terms = None
            torch.cuda.empty_cache()
            prefetch.drain()
            log(f"codec out of memory: batch now {sizer.out_of_memory()}")
            continue
        if not taken:
            opt_g.zero_grad(set_to_none=True)
            continue
        step += 1
        clips_seen += wave.shape[0]
        sizer.tick(wave.shape[0])
        if step % 100 == 0:
            log(
                f"codec step {step}: mel {terms['mel'].item():.3f} high-band {terms['high_band'].item():.3f} "
                f"commit {terms['commitment'].item():.4f} usage {codec.quantizer.semantic.usage():.0%} "
                + "".join(f"{k} {terms[k].item():.3f} " for k in ("onset", "invariance", "semantic") if k in terms)
                + f"batch {wave.shape[0]}, GPU waited for data {prefetch.wait_share():.0%}"
                + (f", {watch.skipped + watch_d.skipped} steps skipped" if watch.skipped + watch_d.skipped else "")
            )
        if step % CODEC_AUDIT_EVERY == 0 and audit_high is not None:
            codec.eval()
            audit = codebook_usage_by_register(codec, audit_high.to(device), audit_low.to(device))
            codec.train()
            (root / "codec" / "audit.json").write_text(json.dumps({"step": step, **audit}, indent=1))
            log(
                "codebook audit: high-register "
                + " ".join(f"{u:.0%}" for u in audit["high"])
                + " | low-register "
                + " ".join(f"{u:.0%}" for u in audit["low"])
                + (" !! upper tiers starved on the high register" if audit["starved"] else " (ok)")
            )
        if step % CODEC_SAVE_EVERY == 0 or time.time() - last_save > SAVE_SECONDS:
            save()
            last_save = time.time()
            hub_push(args, reason=f"codec step {step}")
    prefetch.close()
    save()
    log(f"codec saved at step {step}")
    stop_if_session_ends(args, "codec")
    mark(root, "codec")


# ------------------------------------------------------------------------------------------ train --
def load_codec(root: Path, device):
    """The run's codec, whichever backend wrote it (:func:`helix_lm.audio.pretrained.codec_from_state`)."""
    import torch

    from helix_lm.audio.pretrained import codec_from_state

    ckpt = root / "codec" / "codec.pt"
    if not ckpt.exists():
        return None
    state = load_checkpoint(ckpt, torch.device("cpu"), "codec")  # one that does not load is set aside and pulled again
    return codec_from_state(state, device) if state is not None else None


# ----------------------------------------------------------------------------------------- refiner --
def load_refiner(root: Path, device):
    import torch

    from helix_lm.audio.refiner import HarmonicNoiseRefiner, RefinerConfig

    ckpt = root / "refiner" / "refiner.pt"
    if not ckpt.exists():
        return None
    state = torch.load(ckpt, map_location=device)
    refiner = HarmonicNoiseRefiner(RefinerConfig(**state["config"])).to(device).eval()
    refiner.load_state_dict(state["refiner"])
    return refiner


def stage_refiner(args) -> None:
    """The refiner learns to put back what the codec averages away: trained on (codec reconstruction -> original)
    pairs of the prepared dry vocals, with the multi-period discriminator after the first 2,000 steps."""
    import torch

    from helix_lm.audio.codec import MultiPeriodDiscriminator, discriminator_loss
    from helix_lm.audio.data import read_wave
    from helix_lm.audio.refiner import HarmonicNoiseRefiner, RefinerConfig, refiner_losses
    from helix_lm.audio.singing import estimate_f0

    root = Path(args.root)
    if backend_of(args) == "pretrained":
        log("refiner: no work with the pretrained backend (its vocoder writes the sound; nothing to put back)")
        mark(root, "refiner")
        return
    if args.refiner_hours <= 0:
        log("refiner stage skipped (--refiner-hours 0)")
        mark(root, "refiner")
        return
    device = train_device(args)
    codec = load_codec(root, device)
    if codec is None:
        log("!! no codec (run the codec stage first)")
        return
    files = [f for f in sorted((root / "prepared").rglob("*.vocal.wav")) if not benchmark_file(f)]
    if not files:
        log("!! no prepared vocals")
        return
    (root / "refiner").mkdir(parents=True, exist_ok=True)
    ckpt = root / "refiner" / "refiner.pt"
    config = RefinerConfig(
        sample_rate=args.sample_rate, frame_dim=codec.config.dim, frame_rate=codec.config.frame_rate
    )
    refiner = HarmonicNoiseRefiner(config).to(device)
    disc = MultiPeriodDiscriminator().to(device)
    opt = adamw(refiner.parameters(), 2e-4, device)
    opt_d = adamw(disc.parameters(), 2e-4, device)
    full = full_rates((opt, opt_d))
    step = 0
    state = load_checkpoint(ckpt, device, "refiner")
    if state is not None:
        refiner.load_state_dict(state["refiner"])
        disc.load_state_dict(state["disc"])
        step = state["step"]
        restore_optimizer(opt, state.get("opt"), "refiner", device)
        restore_optimizer(opt_d, state.get("opt_d"), "refiner discriminator", device)
        log(f"refiner resumed at step {step}")
        warn_if_codec_moved(root, ckpt, "refiner")
    log(f"refiner: {refiner.num_parameters() / 1e6:.1f}M parameters, {len(files)} clips, {args.refiner_hours:.0f} h")
    budget = Budget(args.refiner_hours, float(state.get("hours", 0.0)) if state else 0.0)
    sizer = BatchSizer(max(4, args.batch if args.batch > 0 else (48 if device.type == "cuda" else 4)), "refiner",
                       device, fixed=args.batch > 0, gain=args.batch_gain)  # fmt: skip
    clips_seen = int(state.get("clips", step * 48)) if state else 0
    need = int(2.0 * args.sample_rate)
    hop_fine = config.hop
    tf = need // hop_fine
    need = tf * hop_fine
    last_save = time.time()

    def save() -> None:
        if not all_finite(refiner, disc):
            raise RuntimeError("refiner: a weight is not a number; not saved, going back to the last checkpoint")
        save_checkpoint(
            {
                "refiner": refiner.state_dict(),
                "disc": disc.state_dict(),
                "opt": opt.state_dict(),
                "opt_d": opt_d.state_dict(),
                "step": step,
                "clips": clips_seen,
                "config": config.__dict__,
                "hours": budget.elapsed,
            },
            ckpt,
        )

    from helix_lm.music.regularize import augment_batch

    def make_batch(gen, n: int):
        waves = []
        for _ in range(n):
            wave = read_wave(files[int(torch.randint(0, len(files), (), generator=gen))], args.sample_rate)
            if wave.shape[-1] < need:
                wave = torch.nn.functional.pad(wave, (0, need - wave.shape[-1]))
            start = int(torch.randint(0, wave.shape[-1] - need + 1, (), generator=gen))
            waves.append(wave[start : start + need])
        return torch.stack(waves)  # read and cut only: augmentation and the pitch track run on the GPU

    def pitch_of(waves: torch.Tensor) -> torch.Tensor:
        """The 100 Hz pitch track of a batch on its own device, 256 clips at a time. On the CPU this was most of
        what the batch workers did (18 ms a clip, more than reading and augmenting together)."""
        parts = [estimate_f0(part, args.sample_rate, frame_rate=config.fine_rate)[:, :tf] for part in waves.split(256)]
        track = torch.cat(parts)
        return torch.nn.functional.pad(track, (0, tf - track.shape[-1]))

    prefetch = Prefetcher(make_batch, lambda: sizer.size, chunk=8, workers=loader_workers(args.loader_workers),
                          seed=step, device=device, mode=args.loader_mode)  # fmt: skip
    log(f"refiner: {prefetch.workers} {prefetch.kind} read the clips; augmentation and pitch tracks on {device}")
    watch, watch_d = Watch("refiner", device), Watch("refiner discriminator", device)
    budget.restart()  # the hours count training, not the set-up above
    first_step = step
    while keep_going(budget, root) or one_more(args, step - first_step, root):
        wave = prefetch.get().to(device, non_blocking=True)
        disc_on = clips_seen > REFINER_DISC_AFTER
        set_rates((opt, opt_d), full, cosine_rate(step, budget.elapsed / max(budget.hours, 1e-9),
                                                  args.warmup_steps, args.lr_floor))  # fmt: skip
        try:
            with torch.no_grad():
                wave = augment_batch(wave, args.sample_rate, prob=args.augment_prob)
                f0_fine = pitch_of(wave)
                frames = codec.listen(wave)
                recon = codec.decode_frames(frames)[:, :, :need]
            with watch.cast():
                out = refiner(recon, frames, f0_fine)
                terms = refiner_losses(out, wave, args.sample_rate, disc if disc_on else None)
            opt.zero_grad(set_to_none=True)
            terms["total"].backward()
            taken = watch.ok(torch.nn.utils.clip_grad_norm_(refiner.parameters(), 1.0))
            if taken:
                opt.step()
            if taken and disc_on:
                opt_d.zero_grad(set_to_none=True)
                discriminator_loss(disc, out["wave"].detach(), wave[:, None]).backward()
                if watch_d.ok(torch.nn.utils.clip_grad_norm_(disc.parameters(), 1e9)):  # the norm; nothing clipped
                    opt_d.step()
        except torch.cuda.OutOfMemoryError:
            opt.zero_grad(set_to_none=True)
            opt_d.zero_grad(set_to_none=True)
            del wave
            out = terms = frames = recon = f0_fine = None
            torch.cuda.empty_cache()
            prefetch.drain()
            log(f"refiner out of memory: batch now {sizer.out_of_memory()}")
            continue
        if not taken:
            opt.zero_grad(set_to_none=True)
            continue
        step += 1
        clips_seen += wave.shape[0]
        sizer.tick(wave.shape[0])
        if step % 50 == 0:
            log(
                f"refiner step {step}: "
                + " ".join(f"{k} {float(v.detach()):.3f}" for k, v in terms.items())
                + f" batch {wave.shape[0]}, GPU waited for data {prefetch.wait_share():.0%}"
                + (f", {watch.skipped + watch_d.skipped} steps skipped" if watch.skipped + watch_d.skipped else "")
            )
        if time.time() - last_save > SAVE_SECONDS:
            save()
            last_save = time.time()
            hub_push(args, reason=f"refiner step {step}")
    prefetch.close()
    save()
    log(f"refiner saved at step {step}")
    stop_if_session_ends(args, "refiner")
    mark(root, "refiner")


# --------------------------------------------------------------------------------------------- air --
def stage_air(args) -> None:
    """The air band above the codec's Nyquist, learned from your own recordings at 44.1/48 kHz (the uploads
    folder, read at 48 kHz). Opt in with --air-hours; without 48 kHz sources there is nothing to learn from."""
    import torch

    from helix_lm.audio.data import read_wave
    from helix_lm.audio.refiner import AirBandExtension, AirConfig, air_losses
    from helix_lm.music.data import find_audio

    root = Path(args.root)
    if args.air_hours <= 0:
        log("air stage skipped (--air-hours 0)")
        mark(root, "air")
        return
    files = find_audio([root / "uploads"])
    if not files:
        log("!! no uploads to learn the air band from")
        mark(root, "air")
        return
    device = train_device(args)
    (root / "air").mkdir(parents=True, exist_ok=True)
    ckpt = root / "air" / "air.pt"
    config = AirConfig(in_rate=args.sample_rate, out_rate=48000)
    air = AirBandExtension(config).to(device)
    opt = torch.optim.AdamW(air.parameters(), lr=3e-4)
    step = 0
    state = load_checkpoint(ckpt, device, "air band")
    if state is not None:
        air.load_state_dict(state["air"])
        step = state["step"]
    budget = Budget(args.air_hours, float(state.get("hours", 0.0)) if state else 0.0)
    watch = Watch("air band", device)
    g = torch.Generator().manual_seed(step)
    need = int(2.0 * 48000)
    ratio = 48000 // args.sample_rate
    batch_size = max(2, (args.batch if args.batch > 0 else 16) // 2)
    while keep_going(budget, root):
        waves = []
        for _ in range(batch_size):
            wave = read_wave(files[int(torch.randint(0, len(files), (), generator=g))], 48000)
            if wave.shape[-1] < need:
                wave = torch.nn.functional.pad(wave, (0, need - wave.shape[-1]))
            start = int(torch.randint(0, wave.shape[-1] - need + 1, (), generator=g))
            waves.append(wave[start : start + need])
        target = torch.stack(waves).to(device)
        body = torch.nn.functional.avg_pool1d(target[:, None], ratio, stride=ratio)  # the 24 kHz body of the take
        out = air(body)
        terms = air_losses(out, target, 48000, cutoff=args.sample_rate / 2 * 0.95)
        opt.zero_grad()
        terms["total"].backward()
        if not watch.ok(torch.nn.utils.clip_grad_norm_(air.parameters(), 1e9)):  # the norm; nothing clipped
            continue
        opt.step()
        step += 1
        if step % 50 == 0:
            log(f"air step {step}: " + " ".join(f"{k} {float(v.detach()):.3f}" for k, v in terms.items()))
        if step % 500 == 0:
            save_checkpoint(
                {"air": air.state_dict(), "step": step, "config": config.__dict__, "hours": budget.elapsed}, ckpt
            )
            hub_push(args, reason=f"air step {step}")
    save_checkpoint({"air": air.state_dict(), "step": step, "config": config.__dict__, "hours": budget.elapsed}, ckpt)
    log(f"air band saved at step {step}")
    stop_if_session_ends(args, "air")
    mark(root, "air")


# ---------------------------------------------------------------------------------------- teacher --
def teacher_on(args) -> bool:
    """True when the run is to make pairs with a published converter before it trains (--teacher-hours)."""
    return getattr(args, "teacher_hours", 0.0) > 0


def write_json(path: Path, data, indent: int | None = None) -> None:
    """A small file of the run written whole or not at all: an emptied state.json read as no hours spent, and the
    teacher stage spent all its hours again."""
    path.parent.mkdir(parents=True, exist_ok=True)
    spare = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    spare.write_text(json.dumps(data, indent=indent))
    os.replace(spare, path)


def teacher_state(root: Path) -> dict:
    try:
        return json.loads((Path(root) / "teacher" / "state.json").read_text())
    except Exception:
        return {}


def new_teacher(device):
    """The converter that makes the pairs: SoulX-Singer-SVC and the Whisper encoder it listens with, fetched
    from the Hub once (3.1 GB) and then read from its cache. With HELIX_TINY_PRETRAINED=1 a stand-in with no
    network in it (tests: the plumbing is the same and nothing is downloaded)."""
    if os.environ.get("HELIX_TINY_PRETRAINED") == "1":
        from helix_lm.music.distill import StandInTeacher

        return StandInTeacher()
    from helix_lm.audio.teacher import load_teacher

    return load_teacher(device)


def teacher_test(device) -> None:
    """The teacher once on the card: a made-up take in a made-up voice, two steps. On a GPU it runs in half
    precision, and an error of that path shows here and not an hour into the run."""
    import torch

    from helix_lm.music.distill import teacher_pitch

    teacher = new_teacher(device)
    t = torch.arange(36000, device=device) / 24000
    take = 0.3 * sum(torch.sin(2 * math.pi * 220 * k * t) / k for k in range(1, 6))[None]
    voice = 0.3 * sum(torch.sin(2 * math.pi * 150 * k * t[:24000]) / k for k in range(1, 6))[None]
    # as the stage does it: half precision first, full precision when half gives a sound that is not a number
    # (until 2.9.2 the check tried half alone, and one bad draw turned the teacher off for the whole run)
    for half in ((None, False) if device.type == "cuda" else (None,)):
        made, _ = teacher.convert(take, voice, teacher_pitch(take), teacher_pitch(voice), steps=2, half=half,
                                  generator=torch.Generator().manual_seed(0))  # fmt: skip
        if made.shape == take.shape and bool(torch.isfinite(made).all()):
            break
    if made.shape != take.shape or not bool(torch.isfinite(made).all()):
        raise RuntimeError(f"the teacher gave {tuple(made.shape)} samples for {tuple(take.shape)}, or not numbers")
    del teacher
    if device.type == "cuda":
        torch.cuda.empty_cache()


def kept_pairs(root: Path) -> list[dict]:
    """The pairs of a finished teacher stage that became lessons, each with its rendition and the take it was
    made from on this machine. A pair whose other voice has no clip here still teaches in the one direction
    that needs none."""
    folder = Path(root) / "teacher"
    try:
        rows = json.loads((folder / "manifest.json").read_text())["pairs"]
    except Exception:
        return []
    kept = []
    for row in rows:
        if not (folder / row["file"]).exists() or not prepared_file(root, row["source"]).exists():
            continue
        if row.get("forward") and not prepared_file(root, row["voice"]).exists():
            row = {**row, "forward": False}
        kept.append(row)
    return kept


def pair_rows(folder: Path, mend: bool = False) -> list[dict]:
    """The pairs written down in ``teacher/pairs.jsonl`` whose rendition is on this machine, in the order they
    were made. The last line of a run that was cut off is left out; with ``mend`` the list is written again
    without it, so that the next pair is not written onto the end of half a line and lost with it."""
    try:
        lines = (Path(folder) / "pairs.jsonl").read_text().splitlines()
    except OSError:
        return []
    rows = []
    for line in lines:
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue
    rows = [row for row in rows if isinstance(row, dict) and (Path(folder) / str(row.get("file", ""))).is_file()]
    if mend:
        (Path(folder) / "pairs.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    return rows


def prepared_file(root: Path, clip: dict) -> Path:
    """The prepared vocal of a clip named in a pair (``{"dir": ..., "path": ...}``). Only the names are read: a
    pair made on one machine is used on the next, where the run may sit in another place."""
    return Path(root) / "prepared" / Path(clip["dir"]).name / f"{Path(clip['path']).stem}.vocal.wav"


def pair_number(row: dict) -> int:
    """``pairs/000123.wav`` -> 123."""
    return int(Path(row["file"]).stem)


def push_pairs(args, root: Path, finished_only: bool = False) -> bool:
    """Send the teacher's renditions to the Hub, so the next machine has them and does not spend the stage's
    hours again: ``PAIRS_PER_SHARD`` of them to a tar, a tar the Hub already has whole never sent twice, and
    then the list of pairs, the hours spent and an index of the tars in one commit (an index never names a tar
    that is not there). ``finished_only`` leaves the tar that is still filling for later.

    Only to a private repo: a rendition is a real person's voice singing what that person never sang, and it is
    for training, not for anyone to listen to. Never raises: a rendition that was not sent is made again."""
    folder = Path(root) / "teacher"
    if not args.hf_repo or not token():
        return False
    if getattr(args, "public", False):
        log("hub: the teacher's pairs are not sent to a public repo; a new machine makes them again")
        return False
    if getattr(args, "_pairs_not_pulled", False):  # never written over pairs on the Hub that are not here
        log("hub: the teacher's pairs are not sent: the Hub has pairs this machine could not pull")
        return False
    rows = pair_rows(folder)
    if not rows and not (folder / "state.json").exists():
        return False
    try:
        import tarfile

        from huggingface_hub import CommitOperationAdd

        api = hub_api()
        try:
            sent = json.loads((folder / "sent.json").read_text())
        except Exception:
            sent = {}
        # the Hub may hold more pairs than this machine (a pull that came back short): its list is never
        # written over with a shorter one
        try:
            if "teacher/index.json" in set(api.list_repo_files(args.hf_repo)):
                got = api.hf_hub_download(args.hf_repo, "teacher/index.json",
                                          local_dir=str(Path(root) / "hf" / "pull"))  # fmt: skip
                there = json.loads(Path(got).read_text())
                if int(there.get("rows", 0)) > len(rows):
                    log(f"hub: the teacher's pairs are not sent: the Hub holds {int(there['rows']):,}, this "
                        f"machine {len(rows):,}")  # fmt: skip
                    return False
        except Exception as error:
            log(f"hub: the Hub's list of pairs could not be read ({type(error).__name__}); nothing is sent now")
            return False
        groups: dict[int, list[dict]] = {}
        for row in rows:
            groups.setdefault(pair_number(row) // PAIRS_PER_SHARD, []).append(row)
        last, shards, new = max(groups, default=-1), {}, 0
        for number in sorted(groups):
            name, part = f"pairs-{number:05d}.tar", groups[number]
            if finished_only and number == last and len(part) < PAIRS_PER_SHARD:
                continue
            if sent.get(name) != len(part):
                packed = folder / name
                try:
                    with tarfile.open(packed, "w") as tar:
                        for row in part:
                            tar.add(str(folder / row["file"]), arcname=row["file"])
                    # the same call the checkpoints go by, one tar to a commit
                    api.create_commit(args.hf_repo, commit_message=f"teacher: {name}", operations=[
                        CommitOperationAdd(path_in_repo=f"teacher/{name}", path_or_fileobj=str(packed))])  # fmt: skip
                finally:
                    packed.unlink(missing_ok=True)
                sent[name] = len(part)
                write_json(folder / "sent.json", sent)
                new += 1
            shards[name] = len(part)
        if not shards and rows:  # only the tar that is still filling: nothing whole to send yet
            return False
        index = {"per_shard": PAIRS_PER_SHARD, "rows": sum(shards.values()), "shards": shards}
        ops = [CommitOperationAdd(path_in_repo="teacher/index.json", path_or_fileobj=json.dumps(index).encode())]
        for name in ("pairs.jsonl", "state.json", "manifest.json"):
            if (folder / name).exists():
                ops.append(CommitOperationAdd(path_in_repo=f"teacher/{name}", path_or_fileobj=str(folder / name)))
        if (Path(root) / "markers" / "teacher").exists():
            ops.append(CommitOperationAdd(path_in_repo="markers/teacher",
                                          path_or_fileobj=str(Path(root) / "markers" / "teacher")))  # fmt: skip
        api.create_commit(args.hf_repo, operations=ops, commit_message="teacher: the pairs made so far")
        log(f"hub: {index['rows']:,} pairs of the teacher are on the Hub in {len(shards)} files ({new} sent now)")
        return True
    except Exception as error:
        log(f"hub: the teacher's pairs were not sent ({type(error).__name__}: {str(error)[:100]}); the run "
            "continues, and a new machine would make them again")  # fmt: skip
        return False


def pull_pairs(args, root: Path, files: set[str], fetch) -> int:
    """On a machine that has fewer of them than the Hub: the teacher's renditions, their list and the hours the
    stage has spent. ``fetch(name)`` gives the path of a downloaded file of the repo. Returns how many pairs are
    here afterwards. Never raises: what could not be pulled is made again."""
    folder = Path(root) / "teacher"
    if "teacher/index.json" not in files or not teacher_on(args):
        return 0

    def tried(name: str) -> Path:  # a download cut off on the way is tried again before the stage waits
        for attempt in range(4):
            try:
                return Path(fetch(name))
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(30 * 2**attempt)
        raise AssertionError

    try:
        import tarfile

        index = json.loads(tried("teacher/index.json").read_text())
        have = len(pair_rows(folder))
        if have >= int(index.get("rows", 0)) and (have or (folder / "state.json").exists()):
            args._pairs_not_pulled = False
            return have
        (folder / "pairs").mkdir(parents=True, exist_ok=True)
        for name in index.get("shards", {}):
            if f"teacher/{name}" not in files or not re.fullmatch(r"pairs-\d{5}\.tar", name):
                continue
            got = tried(f"teacher/{name}")
            with tarfile.open(got) as tar:
                for member in tar:
                    # nothing but the renditions, by their own names: a tar is not trusted with where it writes
                    if member.isfile() and re.fullmatch(r"pairs/\d{6,9}\.wav", member.name):
                        with tar.extractfile(member) as source, open(folder / member.name, "wb") as target:
                            shutil.copyfileobj(source, target)
            got.unlink(missing_ok=True)
        for name in ("pairs.jsonl", "state.json", "manifest.json"):
            if f"teacher/{name}" in files:
                shutil.move(str(tried(f"teacher/{name}")), str(folder / name))
        write_json(folder / "sent.json", index.get("shards", {}))  # what the Hub holds already
        have = len(pair_rows(folder))
        args._pairs_not_pulled = False
        log(f"hub: {have:,} pairs of the teacher pulled; the stage goes on from there")
        return have
    except Exception as error:
        # the Hub holds pairs this machine has not got: made here again they would cost the stage's hours twice,
        # and the first push would write over the Hub's. The teacher stage waits for a pull that works
        args._pairs_not_pulled = True
        log(f"!! hub: the teacher's pairs were not pulled ({type(error).__name__}: {str(error)[:100]}); they "
            "are pulled again before the teacher stage goes on")  # fmt: skip
        return len(pair_rows(folder))


def write_pair_list(out: Path, rows: list[dict], drop: float, failed: str | None, limits) -> list[dict]:
    """The list of the pairs that became lessons (``manifest.json``): those within every limit, less the worst
    ``drop`` of them by merit. Made again from ``pairs.jsonl`` alone it is the same list."""
    from helix_lm.music import distill

    kept = distill.choose(rows, drop)
    # a voice shown by speech cannot be checked in the rendition (no judge here finds a singer by their speech),
    # so such a pair teaches in the safe direction only: it is heard, and the real take is what is asked for
    pairs = [{**row, "forward": row["voice"]["domain"] != "speech"}
             for row, keep in zip(rows, kept, strict=True) if keep]  # fmt: skip
    summary = {
        "pairs": pairs, "made": len(rows), "within_limits": sum(row["passed"] for row in rows), "kept": len(pairs),
        "drop": drop, "limits": limits.__dict__ if limits is not None else None, "failed": failed,
        "teacher": "SoulX-Singer-SVC (Soul-AILab/SoulX-Singer, Apache-2.0)",
    }  # fmt: skip
    write_json(out / "manifest.json", summary, indent=1)
    return pairs


def push_pairs_patiently(args, root: Path) -> bool:
    """:func:`push_pairs`, tried three times: the stage's last push carries the list of pairs, and a machine that
    pulls the pairs without it trains without them."""
    for attempt in range(3):
        if push_pairs(args, root):
            return True
        if (not args.hf_repo or not token() or getattr(args, "public", False)
                or getattr(args, "_pairs_not_pulled", False) or attempt == 2):  # fmt: skip
            return False
        if pause(30.0 * (attempt + 1)):
            return False
    return False


def give_spare_hours(args, hours: float) -> None:
    """The teacher's hours it did not need go to the singing model (until 2.9.2 they went nowhere)."""
    if hours >= 0.05 and not getattr(args, "_teacher_spare_given", False):
        args.train_hours = getattr(args, "train_hours", 0.0) + hours
        args._teacher_spare_given = True
        log(f"teacher: the {hours:.2f} h it did not need go to the singing model ({args.train_hours:.1f} h now)")


def describe_misses(rows: list[dict], limits) -> str:
    """Which limits turned the renditions away, and how often, for the log."""
    tests = {
        "pitch far off": lambda c: c["gross"] > limits.max_gross,
        "pitch not fine": lambda c: c["fine_cents"] > limits.max_fine_cents,
        "voicing": lambda c: c["voicing"] < limits.min_voicing,
        "words": lambda c: c["words"] < c["words_floor"],
        "voice": lambda c: c["voice"] < limits.min_voice,
        "level": lambda c: c["level"] < limits.min_level,
        "clipped": lambda c: c["clipped"] > limits.max_clipped,
        "onsets": lambda c: c["onsets"] < limits.min_onsets,
    }
    counts = {}
    for name, missed in tests.items():
        with contextlib.suppress(Exception):
            counts[name] = sum(bool(missed(row["scores"])) for row in rows)
    return ", ".join(f"{name} missed by {count}" for name, count in counts.items() if count) or "no reason found"


def finish_teacher(args, root: Path, out: Path, rows: list[dict], failed: str | None, exhausted: bool, budget,
                   limits) -> None:  # fmt: skip
    """The end of the teacher stage, however it ended: the list of pairs, the hours spent, the marker when its
    work is done, its spare hours to the singing model, and everything to the Hub (tried three times)."""
    from helix_lm.music import distill

    drop = 0.0 if getattr(args, "teacher_keep_all", False) else args.teacher_drop
    pairs = write_pair_list(out, rows, drop, failed, limits)
    release = str(getattr(args, "release", "") or "")  # the release these pairs were planned for (complete())
    write_json(out / "state.json", {"hours": budget.elapsed, "exhausted": exhausted, "starts": 0, "rows": len(rows),
                                    **({"release": release} if release else {})})  # fmt: skip
    if rows:
        hard = sum(distill.is_hard(row["source"]["technique"]) for row in pairs)
        spoken_voices = sum(row["voice"]["domain"] == "speech" for row in pairs)
        log(
            f"teacher: {len(rows)} pairs made, {sum(row['passed'] for row in rows)} within every limit, {len(pairs)} "
            f"kept after the worst {drop:.0%} by merit were dropped; of those kept, {hard} are of the hard kinds and "
            f"{spoken_voices} have a voice shown by speech (those teach in one direction only: the real take is "
            "asked for)"
        )  # fmt: skip
    if exhausted or budget.over():
        mark(root, "teacher")
        if exhausted:
            give_spare_hours(args, budget.remaining)
    push_pairs_patiently(args, root)  # with the list, the hours spent and the marker: the next machine goes on
    stop_if_session_ends(args, "teacher")


def stage_teacher(args) -> None:
    """Pairs for the lesson the singing model cannot get from recordings: the same take in two voices.

    A published converter (SoulX-Singer-SVC, Apache-2.0; :mod:`helix_lm.audio.teacher`) sings takes of the
    training singers in the voices of other training singers and of speakers. Every rendition is judged as this
    program judges its own output (:func:`helix_lm.music.distill.judge`): its pitch against the take's melody,
    its words, its voice, its consonants. Those that miss a limit are dropped, and of the rest the worst quarter
    by merit (--teacher-drop). The singers the model is scored and benchmarked on are never used, as takes or as
    voices, and neither are the ACE sets' renditions. The hard kinds of singing come first: belting, vibrato,
    trills, fast runs.

    The stage has its own hours (--teacher-hours) and goes on where it stopped, on this machine or on the next:
    the renditions go to the Hub as they are made (:func:`push_pairs`, a private repo only). It is a help and
    never a reason for the run to stop: if the converter cannot be fetched or fails, the stage says so and the
    singing model learns without pairs."""
    import hashlib

    import torch

    from helix_lm.audio.data import read_wave, write_wave
    from helix_lm.music import distill
    from helix_lm.music.inputs import at_level
    from helix_lm.music.regularize import ClipTags

    root = Path(args.root)
    out = root / "teacher"
    if not teacher_on(args):
        log("teacher stage skipped (--teacher-hours 0): the singing model learns without pairs")
        mark(root, "teacher")
        return
    if getattr(args, "_pairs_not_pulled", False) and args.hf_repo:
        # the Hub holds pairs this machine could not pull: main() waits, pulls again and starts the stage again,
        # twice. Then this session goes on without them (they are neither made again nor written over: the next
        # session pulls them). Until 2.9.2 the same error came back until the third ended the whole run
        args._teacher_waits = getattr(args, "_teacher_waits", 0) + 1
        if args._teacher_waits < SAME_FAILURE_LIMIT:
            raise RuntimeError("teacher: the pairs on the Hub could not be pulled; they are not made a second time")
        log("!! teacher: the Hub's pairs could not be pulled after several tries; this session trains with the "
            f"{len(kept_pairs(root))} pairs here, and the next one pulls them again")  # fmt: skip
        return
    if getattr(args, "size", None) and (root / "runs" / args.size / "latest.pt").exists() and not new_release(
        root, args
    ):
        # the pairs come before training: a run that has trained already (more teacher hours asked for on a later
        # run, or a stage that ended without its marker) keeps the pairs it has, and does not change what the
        # lessons draw from halfway through. A new release (2.9.7) is not halfway through: it is trained on from
        # the model handed on, and its lessons are planned for it (until then the next run of a trained model
        # could not be given one pair more, whatever hours the teacher was given)
        out.mkdir(parents=True, exist_ok=True)
        if not (out / "manifest.json").exists() and pair_rows(out):
            # the pairs are here and their list is not (a last push that failed): the list is made again from
            # them, as the stage made it. Until 2.9.2 an empty list was written, and training went on without
            # pairs that were on the disk
            write_pair_list(out, pair_rows(out), 0.0 if getattr(args, "teacher_keep_all", False) else
                            args.teacher_drop, None, None)  # fmt: skip
            push_pairs_patiently(args, root)
        elif not (out / "manifest.json").exists():
            write_json(out / "manifest.json", {"pairs": [], "made": 0})
        log(f"teacher: the singing model has trained already; no more pairs are made (the lessons keep the "
            f"{len(kept_pairs(root))} there are)")  # fmt: skip
        state = teacher_state(root)
        write_json(out / "state.json", {"hours": float(state.get("hours", 0.0)), "exhausted": True})
        mark(root, "teacher")
        return
    device = train_device(args)
    codec = load_codec(root, device)
    if codec is None:
        log("!! teacher: no codec to judge the pairs with (run the codec stage first)")
        return
    records = prepared_records(root)
    tags = [ClipTags(**r["tags"]) for r in records]
    split = singer_split(tags)
    # never a held-out or benchmark singer, and never a rendition of the ACE sets (2.9.8): the teacher sings takes
    # of people in the voices of people. Those sets have a lesson of their own (takes sung alike), and how much of
    # what the model is asked for is theirs is held there and in the sampler. With them in the plan, a fifth of
    # the pairs would have been one synthesizer singing another's takes
    renditions = sum(t.singer.startswith("ace-") for t in tags)
    taught = [i for i, t in enumerate(tags) if split[t.singer] == "train" and not t.singer.startswith("ace-")]
    if renditions:
        log(f"teacher: {renditions:,} clips of the ACE sets are left out of the pairs, as takes and as voices")
    takes = [i for i in taught if tags[i].domain != "speech"]
    if not takes or len({tags[i].singer for i in taught}) < 2:
        log("teacher: fewer than two voices to pair, or no sung takes; nothing to make")
        out.mkdir(parents=True, exist_ok=True)
        write_json(out / "manifest.json", {"pairs": [], "made": 0})
        write_json(out / "state.json", {"hours": 0.0, "exhausted": True})
        give_spare_hours(args, args.teacher_hours)
        mark(root, "teacher")
        return
    (out / "pairs").mkdir(parents=True, exist_ok=True)
    rows_file = out / "pairs.jsonl"
    rows = pair_rows(out, mend=True)
    have = {row["key"] for row in rows}
    number = 1 + max((pair_number(row) for row in rows), default=-1)  # a new rendition never takes an old name
    describe = lambda i: {"singer": tags[i].singer, "technique": tags[i].technique, "domain": tags[i].domain,  # noqa: E731
                          "centre": distill.centre_of(tags[i].f0_low, tags[i].f0_high)}  # fmt: skip
    wanted = args.teacher_pairs if args.teacher_pairs > 0 else min(40000, 6 * len(takes))
    plan = distill.plan_pairs([describe(i) for i in takes], [describe(i) for i in taught], wanted,
                              speech_share=args.teacher_speech, seed=11)  # fmt: skip
    sample_rate = args.sample_rate
    clip, prompt_length = int(args.clip_seconds * sample_rate), int(args.teacher_prompt_seconds * sample_rate)

    def vocal_of(record: dict) -> Path:
        return Path(record["dir"]) / f"{Path(record['path']).stem}.vocal.wav"

    def piece(index: int, length: int, salt: str, repeat: bool = False) -> tuple[torch.Tensor, int]:
        """``length`` samples of a clip from a place that depends only on the pair, at a peak of 0.7. A clip that
        is shorter is padded with silence, or with ``repeat`` (a voice prompt) played again from its start: the
        converter takes the voice from the whole prompt, and seconds of silence in it are no voice at all."""
        wave = read_wave(vocal_of(records[index]), sample_rate)
        spare = wave.shape[-1] - length
        start = int(hashlib.sha1(salt.encode()).hexdigest(), 16) % (spare + 1) if spare > 0 else 0
        if repeat and 0 < wave.shape[-1] < length:
            wave = wave.repeat(-(-length // wave.shape[-1]))[:length]
        wave = torch.nn.functional.pad(wave[start : start + length], (0, max(0, length - wave.shape[-1])))
        return at_level(wave, 0.7)[0], start

    todo = []
    for a, b in plan:
        source, voice = takes[a], taught[b]
        key = "|".join(f"{Path(records[i]['dir']).name}/{Path(records[i]['path']).stem}" for i in (source, voice))
        if key not in have:
            have.add(key)
            todo.append((source, voice, key))
    state = teacher_state(root)
    budget = Budget(args.teacher_hours, float(state.get("hours", 0.0)))
    # two starts in a row that made no pair (the converter crashed the process, or hung): the stage stops trying,
    # and its hours go to the singing model
    starts = int(state.get("starts", 0)) + 1 if int(state.get("rows", -1)) == len(rows) else 1
    write_json(out / "state.json", {**state, "starts": starts, "rows": len(rows)})
    if starts > 2 and todo and not getattr(args, "every_lesson", False):
        log(f"!! teacher: {starts - 1} starts in a row made no pair; the teacher is left out, with the "
            f"{len(rows)} pairs made before")  # fmt: skip
        todo = []
    if not todo:  # nothing left to make: the converter is not fetched or loaded for nothing
        finish_teacher(args, root, out, rows, None, True, budget, distill.Limits())
        return
    log(f"teacher: {len(rows)} pairs made earlier, {len(todo)} to make from {len(takes)} takes of "
        f"{len({tags[i].singer for i in takes})} singers; {budget.remaining:.2f} h left of {args.teacher_hours:.2f} h")
    limits = distill.Limits()
    if getattr(args, "teacher_keep_all", False):  # the rehearsal: made-up voices are not judged as voices
        limits = distill.Limits(1.0, 1e9, 0.0, -9.0, 0.0, 1.0, 0.0)
    failed = None
    room = 1e9 * CHECKPOINT_ROOM_GB.get(getattr(args, "size", ""), 2.0)
    # a converter that hangs (a stuck kernel, a deadlock) holds the GPU for the rest of the paid time: after half
    # an hour without a finished group the process ends with the code that has the cell start it again
    beat = [time.monotonic()]
    watching = threading.Event()

    def watchdog() -> None:
        while not watching.wait(60.0):
            if time.monotonic() - beat[0] > 1800.0:
                log(f"!! teacher: no group of renditions finished in {(time.monotonic() - beat[0]) / 60:.0f} "
                    f"minutes; the program ends with code {RESTART_CODE} and starts again")  # fmt: skip
                os._exit(RESTART_CODE)

    try:
        teacher = new_teacher(device)  # its 3.1 GB may take a while to come: the watchdog starts after it
        beat[0] = time.monotonic()
        threading.Thread(target=watchdog, daemon=True, name="teacher-watchdog").start()
        size = args.teacher_batch if args.teacher_batch > 0 else (16 if device.type == "cuda" else 2)
        began, made_now, at, bad, half_bad, gave_up = time.time(), 0, 0, 0, 0, False
        half = None
        handle = rows_file.open("a")
        budget.restart()  # the hours count conversions, not the fetching and loading of the converter
        beat[0] = time.monotonic()
        # the rehearsal makes its few pairs however long the converter took to load: without them the lessons on
        # pairs would first run hours into the paid run
        while at < len(todo) and (keep_going(budget, root) or one_more(args, at, root, least=len(todo))):
            # training comes next, and its checkpoints with their backups take tens of GB (disk_needed_gb)
            if shutil.disk_usage(out).free < room and os.environ.get("HELIX_SKIP_DISK_CHECK") != "1":
                log(f"!! teacher: under {room / 1e9:.0f} GB free on the disk, which training needs for its "
                    "checkpoints; no more pairs are made, training uses those there are")  # fmt: skip
                at = len(todo)
                break
            group, pieces = [], []
            for s, v, key in todo[at : at + size]:
                try:  # a clip that does not read: that pair is left out, the others go on
                    pieces.append((piece(s, clip, key), piece(v, prompt_length, key + "#voice", repeat=True)))
                    group.append((s, v, key))
                except Exception as error:
                    log(f"teacher: a clip of {key} does not read ({type(error).__name__}); that pair is left out")
            span = len(todo[at : at + size])
            if not group:
                at += span
                continue
            source = torch.stack([p[0][0] for p in pieces]).to(device)
            prompt = torch.stack([p[1][0] for p in pieces]).to(device)
            try:
                with torch.no_grad():
                    take_f0, voice_f0 = distill.teacher_pitch(source), distill.teacher_pitch(prompt)
                    spoken = [tags[v].domain == "speech" for _, v, _ in group]
                    whole = [(at + i) % 2 == 0 for i in range(len(group))]
                    shift = distill.shift_for(take_f0, voice_f0, spoken, whole)
                    made, used = teacher.convert(source, prompt, take_f0, voice_f0, shift=shift,
                                                 steps=args.teacher_steps, half=half,
                                                 generator=torch.Generator().manual_seed(at))  # fmt: skip
                    if not bool(torch.isfinite(made).all()) and device.type == "cuda" and half is None:
                        # half precision can do this to one group: it is made again in full precision once, and
                        # after three such groups the rest of the stage runs in full precision
                        half_bad += 1
                        if half_bad >= 3:
                            half = False
                            log("teacher: three groups in half precision gave sounds that are not numbers; full "
                                "precision from here on")  # fmt: skip
                        made, used = teacher.convert(source, prompt, take_f0, voice_f0, shift=shift,
                                                     steps=args.teacher_steps, half=False,
                                                     generator=torch.Generator().manual_seed(at))  # fmt: skip
                    shift = used
                    if not bool(torch.isfinite(made).all()):
                        bad += 1
                        if bad >= 5:
                            raise RuntimeError("the teacher gave a sound that is not a number five times in a row")
                        log(f"!! teacher: {len(group)} renditions that are not numbers; left out, the stage goes on")
                        at += span
                        beat[0] = time.monotonic()
                        continue
                    bad = 0
                    # the converter does not hold its sound under full scale (a rendition came out 1.8 times as
                    # loud as its take, and was turned away as clipped): it is brought there before it is judged
                    # and written. Training sets the level of every clip itself
                    made = made * (0.95 / made.abs().amax(-1, keepdim=True).clamp(min=1e-6)).clamp(max=1.0)
                    scores = distill.judge(codec, source, made, prompt, shift, sample_rate)
                    passed, merits = distill.passes(scores, limits), distill.merit(scores)
                    if getattr(args, "teacher_keep_all", False):  # the rehearsal: every lesson on pairs is run
                        passed = torch.ones_like(passed)
            except Exception as error:
                if not out_of_memory(error):
                    raise
                oom = True
            else:
                oom = False
            if oom:  # out of the except clause, where the failed group's tensors are let go
                made = source = prompt = None
                torch.cuda.empty_cache()
                if size == 1:
                    raise RuntimeError("teacher: out of memory with one take at a time")
                size = max(1, size // 2)
                log(f"teacher: out of memory; {size} takes at a time from here on")
                continue
            for i, (s, v, key) in enumerate(group):
                name = f"pairs/{number:06d}.wav"
                number += 1
                write_wave(out / name, made[i].float().cpu(), sample_rate)
                row = {
                    "key": key, "file": name, "length": clip, "shift": int(shift[i]),
                    # the names of the prepared folder and of the file, not where they are on this machine
                    "source": {"dir": Path(records[s]["dir"]).name, "path": Path(records[s]["path"]).name,
                               "start": pieces[i][0][1], "singer": tags[s].singer,
                               "technique": tags[s].technique},
                    "voice": {"dir": Path(records[v]["dir"]).name, "path": Path(records[v]["path"]).name,
                              "start": pieces[i][1][1], "singer": tags[v].singer, "domain": tags[v].domain},
                    "scores": {k: round(float(val[i]), 4) for k, val in scores.items()},
                    "passed": bool(passed[i]), "merit": round(float(merits[i]), 4),
                }  # fmt: skip
                rows.append(row)
                handle.write(json.dumps(row) + "\n")
            handle.flush()
            at += span
            made_now += len(group)
            beat[0] = time.monotonic()
            if number // PAIRS_PER_SHARD > (number - len(group)) // PAIRS_PER_SHARD:  # a tar's worth is whole
                write_json(out / "state.json", {"hours": budget.elapsed, "exhausted": False, "starts": 0,
                                                "rows": len(rows)})  # fmt: skip
                push_pairs(args, root, finished_only=True)
            if made_now % (8 * size) < len(group) or at >= len(todo):
                rate_ = made_now / max(1e-6, (time.time() - began) / 3600)
                write_json(out / "state.json", {"hours": budget.elapsed, "exhausted": False, "starts": 0,
                                                "rows": len(rows)})  # fmt: skip
                within_now = sum(r["passed"] for r in rows)
                log(f"teacher: {len(rows)} pairs ({within_now / len(rows):.0%} within the limits), {rate_:.0f} an "
                    f"hour, {budget.remaining:.2f} h left")  # fmt: skip
                if made_now >= 256 and within_now < 0.02 * len(rows) and not getattr(args, "teacher_keep_all", False):
                    # the limits turn nearly everything away: more of it is hours for nothing
                    log(f"!! teacher: {within_now} of {len(rows)} renditions are within the limits ("
                        + describe_misses(rows, limits) + "); the stage ends and its hours go to the singing "
                        "model")  # fmt: skip
                    gave_up = True
                    break
        handle.close()
        exhausted = at >= len(todo) or gave_up
        del teacher
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception as error:  # a help, never a reason to stop the run
        failed = f"{type(error).__name__}: {error_text(error)[:160]}"
        exhausted = True
        log(f"!! teacher: the converter failed ({failed}). The singing model learns "
            + ("with the pairs made so far" if rows else "without pairs"))
    finally:
        watching.set()
    if device.type == "cuda":
        with contextlib.suppress(Exception):  # after a CUDA error this call raises the same error again
            torch.cuda.empty_cache()
    finish_teacher(args, root, out, rows, failed, exhausted, budget, limits)


def another_clip(mates: list[int], own: int | None, gen) -> int | None:
    """A clip of ``mates`` to show the voice by, never ``own`` while there is another: shown the very clip it is
    asked for, the model learns to copy the prompt. None when there are no clips at all."""
    import torch

    mates = [m for m in mates if m != own] or list(mates)
    return mates[int(torch.randint(0, len(mates), (), generator=gen))] if mates else None


def pair_share(share: float, pairs: int) -> float:
    """The share of the conversion batches that are pairs from the teacher: ``share`` (--distill-share) from
    PAIRS_FOR_FULL_SHARE pairs on, and less with fewer. A few pairs drawn for two fifths of the batches would be
    learned by heart."""
    return share * min(1.0, pairs / PAIRS_FOR_FULL_SHARE)


def stage_train(args) -> None:
    """The singing model. Each batch is one of two lessons. **Conversion** (--convert-share of them): every frame
    is masked, and what the model is given is what :func:`helix_lm.music.conversion.Converter` gives it later:
    the pitch and the energy, the content codes of what it hears, and a voice to sing in. What it hears is the
    clip played a little faster or slower, so its pitch and formants are another singer's, and the voice comes
    from another clip of the same singer: the words must come from the input and the voice from the reference.
    **Editing** (the rest): a span is masked and filled in from the frames around it, in the clip's own voice.

    From 2.6.2 the stage makes up for little data with what it asks of each step (docs/TRISTREAM.md section 16):
    a **voice prompt**, the produced frames read back for their **content codes** and their **voice**, a
    contrast lesson for the speaker encoder, heavier consonants, **transposed** batches, a warm-up and a
    falling learning rate, and an **average** of the weights kept for use.

    From 2.7 (section 17): the inputs are made by :mod:`helix_lm.music.inputs`, the same code conversion uses;
    the pitch is tracked on the GPU on the codec's own time line; the noise stream reads **measurements** of the
    sound and no longer a projection of the input's frames; a share of the rows has the whole voice taken away
    (the prompt too), so **guidance** can sharpen it later; produced frames are also read back for their
    **pitch**; some conversion batches hear their words **in another voice**, sung by the averaged model
    itself; every twenty minutes the averaged model is scored on **singers it was not taught**, and the best
    one by that score is kept as ``best.pt`` for use.

    From 2.8 (section 18): a share of the conversion batches are **pairs from the teacher** (the same take in
    two voices: heard in one, asked for in the other, in both directions), with the breath of what is heard set
    to the voice that is shown; some batches hear a **second voice under the lead** and are still asked for the
    lead alone; frames where the pitch moves fast or sits high **count more**; the hard kinds of singing are
    **drawn more often**; and half of the technique labels are left out, since a conversion in use has none."""
    import zlib

    import torch

    from helix_lm.audio import SpeakerEncoder
    from helix_lm.audio.data import read_wave
    from helix_lm.audio.singing import TECHNIQUES
    from helix_lm.music.distill import is_hard, words_kept
    from helix_lm.music.inputs import (
        at_level,
        hop_of,
        level_of,
        measured,
        noise_input,
        pitch_track,
        prompt_inputs,
        texture_of,
        with_texture,
    )
    from helix_lm.music.key import transpose as move_pitch
    from helix_lm.music.objectives.pitch_loss import pitch_distribution_loss
    from helix_lm.music.regularize import (
        ACCENTS,
        ClipTags,
        align_frames,
        augment_batch,
        fit_length,
        mixture_weights,
        shift_timbre,
        speech_share_at,
    )
    from helix_lm.music.tristream import TriStreamConfig, TriStreamForSinging, source_features
    from helix_lm.music.vocal_fx import production_batch, tuned_batch
    from helix_lm.optim import build_optimizer

    root = Path(args.root)
    device = train_device(args)
    codec = load_codec(root, device)
    if codec is None:
        log("!! no codec (run the codec stage, or point --codec at a saved one)")
        return
    codec.requires_grad_(False)  # losses are read through it; it is not trained here
    pretrained = getattr(codec, "backend", "own") == "pretrained"
    reader = codec.reader if pretrained else None  # reads units and pitch back from frames; trained here
    if reader is not None:
        reader.requires_grad_(True)
    rate = float(codec.config.frame_rate)
    start_batch = max(4, round(64 * 25.0 / rate))  # the same seconds of audio a step, whatever the frame rate
    sizer = BatchSizer(args.batch if args.batch > 0 else start_batch, "train", device, fixed=args.batch > 0,
                       gain=args.batch_gain)  # fmt: skip
    if args.batch <= 0:
        log(f"auto batch size: starting at {start_batch} clips, then the fastest size for this card is measured")
    records = prepared_records(root)
    if not records:
        log("!! no accepted clips")
        return
    tags = [ClipTags(**r["tags"]) for r in records]
    split = singer_split(tags)
    train_idx = [i for i, t in enumerate(tags) if split[t.singer] == "train"]
    if not train_idx:
        log("!! no training clips: every accepted clip belongs to a held-out singer")
        return
    train_tags = [tags[i] for i in train_idx]
    sung = sum(t.domain != "speech" for t in train_tags)
    if not sung:
        raise CheckFailed("train: not one sung clip to learn from (was VocalSet fetched and prepared?); the hours "
                          "would make a model of speech. Nothing was trained: run the cell again")  # fmt: skip
    log(
        f"domains: {sung} sung clips, {len(train_tags) - sung} spoken clips; speech share annealed "
        f"{args.speech_share_start:.0%} -> {args.speech_share_end:.0%} of each batch, spoken loss weight "
        f"{args.speech_loss_weight}"
    )
    # belting, vibrato, trills and fast runs are a small part of the sung clips and where a conversion slips first
    boost = torch.tensor([args.hard_boost if t.domain != "speech" and is_hard(t.technique) else 1.0
                          for t in train_tags])  # fmt: skip
    if args.hard_boost != 1.0 and bool((boost != 1.0).any()):
        log(f"train: {int((boost != 1.0).sum())} clips of the hard kinds of singing are drawn "
            f"{args.hard_boost:g} times as often as the other sung clips")  # fmt: skip
    # the ACE sets' renditions (2.9.8) add voices; they do not get to outnumber the recordings of people
    renditions = torch.tensor([t.singer.startswith("ace-") for t in train_tags], dtype=torch.bool)
    ace_cap = float(getattr(args, "ace_share", 1.0))
    if bool(renditions.any()):
        free = mixture_weights(train_tags, 0.0, boost=boost)[renditions].sum()
        log(f"train: {int(renditions.sum()):,} clips are a synthesizer's renditions (the ACE sets, "
            f"{len({t.singer for t in train_tags if t.singer.startswith('ace-')})} voices); by their number they "
            f"would be {float(free):.0%} of the sung clips drawn, and are held to {min(ace_cap, float(free)):.0%} "
            f"(--ace-share {ace_cap:g})")  # fmt: skip
    # shared memory: the curriculum updates it in place and the batch workers (other processes) read it
    weights = mixture_weights(
        train_tags, speech_share_at(0.0, args.speech_share_start, args.speech_share_end), boost=boost,
        capped=renditions, cap=ace_cap,
    ).share_memory_()
    run = root / "runs" / args.size
    run.mkdir(parents=True, exist_ok=True)
    ckpt, best_file = run / "latest.pt", run / "best.pt"
    # a loss that blew up: each time the stage starts again at half the learning rate, and from the second time
    # from the backup, hours behind (until 2.9.2 it started again the same way, blew up the same way, and the
    # third time ended the run with hours left)
    calm = run / "calm.json"
    try:
        falls = int(json.loads(calm.read_text()).get("falls", 0)) if calm.exists() else 0
    except (OSError, ValueError):
        falls = 0
    supersedes = None
    if falls >= 2 and backup_of(ckpt).exists() and checkpoint_meta(backup_of(ckpt)).get("step", 0) > 0:
        supersedes = checkpoint_meta(ckpt).get("step", -1)
        if checkpoint_meta(backup_of(ckpt)).get("step", 0) < supersedes:
            log(f"!! train: the loss blew up {falls} times from step {supersedes}; going on from the backup (step "
                f"{checkpoint_meta(backup_of(ckpt)).get('step')}) at {0.5**falls:g} of the learning rate")  # fmt: skip
            keep_as(backup_of(ckpt), ckpt)
            side = dict(checkpoint_meta(backup_of(ckpt)), supersedes=supersedes)  # a pull does not bring it back
            ckpt.with_suffix(".json").write_text(json.dumps(side))
        else:
            supersedes = None
    if falls >= 8:
        raise CheckFailed(f"train: the loss blew up {falls} times, also from the backup at an eighth of the learning "
                          "rate; the run stops here. best.pt holds the best model so far")  # fmt: skip
    state = load_or_pull(args, ckpt, device, "singing model")
    if state is not None and state.get("supersedes") is not None:
        supersedes = max(int(state["supersedes"]), supersedes if supersedes is not None else -1)
    restart = best_to_go_on_from(args, state, best_file, device)
    # the release these weights are trained as: the one asked for, else the one they were trained as before
    release = str(getattr(args, "release", "") or (state or {}).get("release", "") or "")
    lr_scale = min(0.5**falls, float((state or {}).get("lr_scale", 1.0)))
    if falls:
        log(f"train: the loss blew up before; the learning rate is at {lr_scale:g} of its schedule")
    trained_on = None
    if pretrained:
        from helix_lm.audio.pretrained import units_id

        trained_on = units_id(codec.units)
        if state is not None and state.get("units_id") not in (None, trained_on):
            raise RuntimeError(f"train: latest.pt learned on the content units {state['units_id']} and codec.pt "
                               f"holds {trained_on}: the codec it learned with is pulled from the Hub before the "
                               "next try (checkpoints/codec/codec.pt there)")  # fmt: skip
    block = 8 * max(1, round(rate / 25.0))  # the trunk's block covers the same third of a second at any rate
    recipe = {
        "noise_input": "measured",
        "guide_prompt": True,
        "trunk_block": block,
        "lookahead_frames": block,
        "level_peak": 0.95 if pretrained else 0.0,  # the vocoder was taught on clips at full level
        "dropout": args.dropout,
        "prompt_seconds": args.prompt_seconds if args.prompt_share > 0 else 0.0,  # the converter reads this
        "clip_seconds": args.clip_seconds,  # and this: it never asks the model for a longer stretch at once
    }
    if state is not None:  # a run in progress keeps the recipe it was started with, whatever the flags say now
        before, plain = state.get("config", {}), TriStreamConfig()
        recipe = {name: before.get(name, getattr(plain, name)) for name in recipe}
        recipe["clip_seconds"] = max(float(recipe["clip_seconds"] or 0.0), args.clip_seconds)
    config = TriStreamConfig.named(
        args.size,
        frame_dim=codec.config.dim,
        sample_rate=args.sample_rate,
        semantic_codebook=codec.config.codebook_size,  # the content codes come from this codec
        frame_rate=rate,
        # where on the flow's path the lessons fall: training only, so a run may change it as it goes. Until
        # 2.9.4 logit-normal, which put 1.4% of them past 0.9: the model never learned the end of the path, and
        # its frames kept noise that sounded breathy and wavering, worst on low notes
        time_sampling=getattr(args, "flow_times", "logit_normal"),
        # and how the flow loss weighs a low voice's low bands (2.9.4; training only, like the above)
        low_bands=low_bands_of(codec) if getattr(args, "low_band_weight", 1.0) != 1.0 else 0,
        low_band_weight=float(getattr(args, "low_band_weight", 1.0)),
        **recipe,
    )
    model = TriStreamForSinging(config).to(device)
    speaker_encoder = SpeakerEncoder(frame_dim=codec.config.dim, embedding_dim=config.speaker_dim).to(device)
    taught = {"model": model, "speaker": speaker_encoder, **({"reader": reader} if reader is not None else {})}
    params = list(model.parameters()) + list(speaker_encoder.parameters())
    reader_params = list(reader.parameters()) if reader is not None else []
    optimizer = build_optimizer(torch.nn.ModuleList(taught.values()), "muon", lr=args.lr, weight_decay=0.05)
    full = full_rates((optimizer,))
    step = 0
    if state is not None:
        start_from = state if restart is None else restart  # (``weights`` is the sampler's: not this name)
        model.load_state_dict(start_from["model"])
        speaker_encoder.load_state_dict(start_from["speaker"])
        if reader is not None and start_from.get("reader"):
            reader.load_state_dict(start_from["reader"])
        start_from = None
        step = state["step"]
        if restart is None:
            restore_optimizer(optimizer, state.get("optimizer"), "singing model")
            log(f"resumed at step {step} (saved {checkpoint_meta(ckpt).get('saved', '?')})")
        else:  # the moments belong to the steps left behind: they would steer the weights back that way
            log(f"train: going on from best.pt, the averaged weights of step {restart['step']} that scored best, "
                f"with fresh optimizer moments; the {step - int(restart['step']):,} steps after it are left behind "
                f"(the count of steps goes on from {step:,})")  # fmt: skip
        warn_if_codec_moved(root, ckpt, "singing model")
    else:  # a new run: the best checkpoint of an older one in this folder is not this run's, nor its locked one
        for old in (best_file, best_file.with_suffix(".json"), run / "voice.pt", run / "voice.json",
                    run / "contender.pt", run / "contender.json"):
            old.unlink(missing_ok=True)
    average = Average(taught, args.ema_decay)  # going on from best.pt: its averaged weights, with a long memory
    average.load(state if restart is None else {"ema_updates": (state or {}).get("ema_updates", 0)})
    earlier = state or {}
    best = {"score": float(earlier.get("best_score", float("inf"))), "step": int(earlier.get("best_step", 0)),
            "hours": float(earlier.get("best_hours", 0.0))}  # fmt: skip
    # the scores of a run are comparable only while the loss they are read from stays the same: where the flow's
    # lessons fall and how a low voice's bands count. A run that goes on under another recipe (2.9.4 changed both)
    # has best.pt scored again on the new one before any score is held against it: an old score on the old scale
    # was never beaten (or beaten at once), and the patience then ended a paid run with the old best.pt
    scored_with = scoring_recipe(earlier.get("config", {}))
    rescore = restart is None and state is not None and scored_with != scoring_recipe(config.__dict__)
    if restart is not None:  # the score and the hours of the weights gone back to
        best.update(step=int(restart["step"]), hours=float(restart.get("hours", best["hours"])))
        if restart.get("score") is not None:
            best["score"] = float(restart["score"])
    elif earlier.get("last_score") is not None and not rescore:  # the patience goes on where it was
        best["last"] = float(earlier["last_score"])
    if earlier.get("recent_scores") and restart is None and not rescore:
        best["recent"] = [float(v) for v in earlier["recent_scores"]][-3:]
    # going back to best.pt starts the patience again, and forgets an early end decided on the steps left behind
    same_hours = (restart is None and earlier.get("horizon") is not None
                  and hours_match(float(earlier["horizon"]), args.train_hours))  # fmt: skip
    ended = earlier.get("finished_at") if restart is None else None  # an early end decided before a stop: kept
    restarted_from = int(restart["step"]) if restart is not None else earlier.get("restarted_from")
    # fresh moments on trained weights: a short warm-up of the learning rate again (a quarter of the first one)
    warm_from, warm_steps = (step, max(1, args.warmup_steps // 4)) if restart is not None else (0, args.warmup_steps)
    went_back, restart = restart is not None, None  # read: its copy of the weights on the card is let go
    # the batch size measured on this card before: a restart does not search again (nor try a size that failed)
    card = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    if earlier.get("batch") and args.batch <= 0 and earlier.get("batch_card") == card:
        sizer.size, sizer.done = int(earlier["batch"]), bool(earlier.get("batch_done", False))
        log(f"auto batch size: {sizer.size} clips, as measured before on this card")
    log(
        f"TriStream-2 {args.size}: {model.num_parameters() / 1e6:.0f}M parameters, {len(train_idx)} training clips, "
        f"{len(records) - len(train_idx)} validation clips (singer-disjoint); frames {codec.config.dim} wide at "
        f"{rate:g} a second from the {'pretrained backend' if pretrained else 'codec of this run'}"
    )
    budget = Budget(args.train_hours, float(state.get("hours", 0.0)) if state else 0.0)
    state = earlier = None  # read: the copy of every weight and moment it holds on the card is let go
    log(f"train: {budget.remaining:.1f} h left of {args.train_hours} h")
    hop = hop_of(codec, args.sample_rate)
    frames_per_clip = int(args.clip_seconds * rate)
    need = frames_per_clip * hop
    # a singer's number comes from the name, so it is the same in every run whatever order the clips are read in
    singer_ids = {t.singer: zlib.crc32(t.singer.encode()) % config.num_singers for t in tags}
    by_singer: dict[str, list[int]] = {}
    for i in train_idx:
        by_singer.setdefault(tags[i].singer, []).append(i)
    lone = sum(len(v) == 1 for v in by_singer.values())
    log(f"voices: {len(by_singer)} singers and speakers to learn from"
        + (f"; {lone} have one clip, which is then its own reference" if lone else ""))  # fmt: skip
    # a voice shown by a few seconds of speech has to hold a note it was never heard holding. The one real
    # lesson for that is a singer who also read their words: the spoken take is shown, the sung take is asked for
    said_by = {singer: [i for i in clips if tags[i].domain == "speech"] for singer, clips in by_singer.items()}
    said_by = {singer: said for singer, said in said_by.items() if 0 < len(said) < len(by_singer[singer])}
    if said_by and args.spoken_prompt > 0:
        log(f"train: {len(said_by)} singers also read their words; {args.spoken_prompt:.0%} of their sung clips "
            "are taught with the spoken take as the voice to sing in")  # fmt: skip
    reference_frames = max(1, int(min(args.prompt_seconds, args.clip_seconds) * rate))
    reference_samples = reference_frames * hop
    level = level_of(config)
    last_save = time.time()
    functional = torch.nn.functional

    def cut(wave: torch.Tensor, length: int, gen) -> torch.Tensor:
        if wave.shape[-1] < length:
            wave = functional.pad(wave, (0, length - wave.shape[-1]))
        start = int(torch.randint(0, wave.shape[-1] - length + 1, (), generator=gen))
        return wave[start : start + length]

    def vocal_of(record: dict) -> Path:
        return Path(record["dir"]) / f"{Path(record['path']).stem}.vocal.wav"

    share_said = float(args.spoken_prompt)
    # clips the batch workers could not read (a file cut short by a full disk or a kill): counted across the worker
    # processes, said in the log, and another clip is drawn in their place. Until 2.9.2 one such file stopped the
    # stage within minutes of every restart, and the third time the run
    unreadable = torch.zeros((), dtype=torch.long).share_memory_()

    def readable(path: Path) -> torch.Tensor | None:
        try:
            wave = read_wave(path, args.sample_rate)
        except Exception:
            unreadable.add_(1)
            return None
        if wave.numel() == 0 or not bool(torch.isfinite(wave).all()):
            unreadable.add_(1)
            return None
        return wave

    def make_batch(gen, n: int):
        chosen = torch.multinomial(weights, n, replacement=True, generator=gen).tolist()
        found: list[tuple[int, torch.Tensor]] = []
        for i in chosen:
            wave = readable(vocal_of(records[train_idx[i]]))
            for _ in range(8):  # another clip in the place of one that does not read
                if wave is not None:
                    break
                i = int(torch.multinomial(weights, 1, generator=gen))
                wave = readable(vocal_of(records[train_idx[i]]))
            if wave is None:
                raise OSError("9 clips in a row could not be read: is the prepared folder still on the disk?")
            found.append((i, wave))
        chosen = [i for i, _ in found]
        batch_rows = [records[train_idx[i]] for i in chosen]
        waves, accents, singers, techniques, references = [], [], [], [], []
        loss_weights = [
            1.0 if r["tags"].get("domain", "singing") != "speech" else args.speech_loss_weight for r in batch_rows
        ]
        for (i, own), r in zip(found, batch_rows, strict=True):
            waves.append(cut(own, need, gen))
            accents.append(ACCENTS.index(r["tags"]["accent"]) if r["tags"]["accent"] in ACCENTS else 0)
            singers.append(singer_ids[r["tags"]["singer"]])
            technique = r["tags"].get("technique", "plain")
            techniques.append(TECHNIQUES.index(technique) if technique in TECHNIQUES else 0)
            mates = by_singer.get(r["tags"]["singer"]) or []  # the voice to sing in: another clip of this singer
            said = said_by.get(r["tags"]["singer"])
            if said and r["tags"].get("domain") != "speech" and float(torch.rand((), generator=gen)) < share_said:
                mates = said  # this singer speaking: a sung clip in a voice that is shown by speech
            pick = another_clip(mates, train_idx[i], gen)
            shown = readable(vocal_of(records[pick])) if pick is not None else own
            references.append(cut(own if shown is None else shown, reference_samples, gen))
        # read and cut only: the pitch, the rooms, EQ and noise of what the model hears are made on the GPU
        return (torch.stack(waves), accents, singers, len(batch_rows), torch.tensor(loss_weights), techniques,
                torch.stack(references))  # fmt: skip

    pairs = kept_pairs(root) if args.distill_share > 0 else []
    index_of = {(Path(r["dir"]).name, Path(r["path"]).name): i for i, r in enumerate(records)}

    def pair_lesson(gen):
        """One lesson from a pair: ``(asked for, heard, shown, singer, technique, forward)``, or None when its files
        do not read or it cannot teach."""
        row = pairs[int(torch.randint(0, len(pairs), (), generator=gen))]
        source = row["source"]
        made, whole = readable(root / "teacher" / row["file"]), readable(prepared_file(root, source))
        if made is None or whole is None:
            return None
        made = fit_length(made, need)
        end = source["start"] + row["length"]
        take = fit_length(whole[source["start"] : end], need)
        technique = source.get("technique", "plain")
        forward = bool(row.get("forward")) and float(torch.rand((), generator=gen)) < args.distill_forward
        voice = readable(prepared_file(root, row["voice"])) if forward else None
        if forward and voice is not None:
            return made, take, voice, row["voice"]["singer"], technique, True
        # the way back: the rendition is heard and the real take asked for, in the take's own voice, shown by
        # another clip of its singer or by the rest of the take's own file. A singer with neither was shown the
        # very take asked for until 2.9.2, which teaches the model to copy its prompt: such a pair teaches
        # forward only, or not at all
        pick = another_clip(by_singer.get(source["singer"]) or [], index_of.get((source["dir"], source["path"])),
                            gen)  # fmt: skip
        shown = readable(vocal_of(records[pick])) if pick is not None else None
        if shown is None:
            rest = torch.cat([whole[: source["start"]], whole[end:]])
            shown = rest if rest.numel() >= reference_samples // 2 else None
        if shown is not None:
            return take, made, shown, source["singer"], technique, False
        if row.get("forward"):
            voice = readable(prepared_file(root, row["voice"]))
            if voice is not None:
                return made, take, voice, row["voice"]["singer"], technique, True
        return None

    # the ACE sets (2.9.8): one phrase in many voices, with the same timing. Two takes of it, by two singers the
    # model trains on, are a conversion lesson with nothing made up in it: one take is heard, the other asked for
    sung_alike: dict[str, list[int]] = {}
    for i in train_idx:
        phrases = same_phrases(Path(records[i]["path"]))
        if phrases:
            sung_alike.setdefault(phrases, []).append(i)
    alike = [group for group in sung_alike.values() if len({tags[i].singer for i in group}) >= 2]
    sung_alike.clear()
    if float(getattr(args, "parallel_share", 0.0)) <= 0:
        alike = []

    def parallel_lesson(gen):
        """One lesson from two takes of the same phrases by two singers: ``(asked for, heard, shown, singer,
        technique, False)``, the two cut at the same place. None when a file does not read, the two are not of one
        length (they would not line up), or the singer asked for has no other take to be shown by."""
        group = alike[int(torch.randint(0, len(alike), (), generator=gen))]
        heard_in = group[int(torch.randint(0, len(group), (), generator=gen))]
        others = [i for i in group if tags[i].singer != tags[heard_in].singer]
        asked_in = others[int(torch.randint(0, len(others), (), generator=gen))]
        pick = another_clip(by_singer.get(tags[asked_in].singer) or [], asked_in, gen)
        if pick is None or pick == asked_in:
            return None
        heard, asked = readable(vocal_of(records[heard_in])), readable(vocal_of(records[asked_in]))
        shown = readable(vocal_of(records[pick]))
        if heard is None or asked is None or shown is None or abs(heard.numel() - asked.numel()) > hop:
            return None
        length = min(heard.numel(), asked.numel())
        start = int(torch.randint(0, max(1, length - need + 1), (), generator=gen))
        heard, asked = (fit_length(wave[start : min(length, start + need)], need) for wave in (heard, asked))
        return asked, heard, shown, tags[asked_in].singer, tags[asked_in].technique, False

    def make_pairs(gen, n: int):
        """``n`` lessons from the teacher's pairs, in the shape of :func:`make_batch` with what is heard added.
        Forward (the pair allows it, and --distill-forward of the time): the real take is heard, the other voice
        is shown, the rendition is asked for. Otherwise the rendition is heard, another clip of the take's own
        singer is shown, and the real take is asked for."""
        return heard_lessons(gen, n, pair_lesson, "9 pairs in a row could not be read or used: are teacher/ and "
                                                  "prepared/ still on the disk?")  # fmt: skip

    def make_parallel(gen, n: int):
        """``n`` lessons from takes of the same phrases in two voices (:func:`parallel_lesson`), in the shape of
        :func:`make_pairs`."""
        return heard_lessons(gen, n, parallel_lesson, "9 takes sung alike in a row could not be read or used: is "
                                                      "the prepared folder still on the disk?")  # fmt: skip

    def heard_lessons(gen, n: int, draw, gone: str):
        waves, heards, references, singers, techniques, forwards = [], [], [], [], [], []
        while len(waves) < n:
            for _ in range(9):  # another one in the place of one whose files do not read, or that cannot teach
                made_ = draw(gen)
                if made_ is not None:
                    break
            else:
                raise OSError(gone)
            target, heard, shown, who, technique, forward = made_
            waves.append(target)
            heards.append(heard)
            references.append(cut(shown, reference_samples, gen))
            singers.append(singer_ids.get(who, zlib.crc32(who.encode()) % config.num_singers))
            techniques.append(TECHNIQUES.index(technique) if technique in TECHNIQUES else 0)
            forwards.append(forward)
        return (torch.stack(waves), [0] * n, singers, n, torch.ones(n), techniques, torch.stack(references),
                torch.stack(heards), forwards)  # fmt: skip

    def fell() -> None:
        """The loss blew up: the next start goes slower, and from the backup the second time."""
        with contextlib.suppress(OSError):
            calm.write_text(json.dumps({"falls": falls + 1, "step": step}))

    def save() -> None:
        if not all_finite(*taught.values()):
            fell()
            raise Diverged("train: a weight is not a number; not saved, going back to the last checkpoint")
        save_checkpoint(
            {
                "model": model.state_dict(),
                "speaker": speaker_encoder.state_dict(),
                **({"reader": reader.state_dict()} if reader is not None else {}),
                **average.state(),
                "optimizer": optimizer.state_dict(),
                "step": step,
                "config": config.__dict__,
                "hours": budget.elapsed,
                "best_score": best["score"],
                "best_step": best["step"],
                "best_hours": best["hours"],
                **({"last_score": best["last"]} if "last" in best else {}),
                **({"recent_scores": best["recent"]} if best.get("recent") else {}),
                "horizon": budget.hours,
                **({"finished_at": finished_at} if finished_at is not None else {}),
                "lr_scale": lr_scale,
                **({"units_id": trained_on} if trained_on else {}),
                **({"supersedes": supersedes} if supersedes is not None else {}),
                **({"restarted_from": restarted_from} if restarted_from is not None else {}),
                **({"release": release} if release else {}),
                "batch": sizer.size,
                "batch_done": sizer.done,
                "batch_card": card,
                "recipe": 4,
            },
            ckpt,
        )

    def held(module) -> dict:
        """A module's weights held still: a loss read through them can only change what the module is shown."""
        still = {k: v.detach() for k, v in module.named_parameters()}
        still.update({k: v.clone() for k, v in module.named_buffers()})
        return still

    def frozen_voice(frames_: torch.Tensor, encoder=None) -> torch.Tensor:
        """The speaker encoder's reading of ``frames_`` with its own weights held still: a loss through this
        reading can only change the frames, never teach the encoder to call everything the same voice."""
        encoder = speaker_encoder if encoder is None else encoder
        return torch.func.functional_call(encoder, held(encoder), (frames_,))

    def read_held(frames_: torch.Tensor, net=None):
        """``(content logits, pitch logits or None)`` of frames, the reading's own weights held still."""
        net = reader if net is None else net
        if net is None:
            return codec.read(frames_)  # the codec of this run: its codebook is not trained here
        return torch.func.functional_call(net, held(net), (frames_,))

    def make_checks(said, shown, f0, gain: float, encoder=None, net=None):
        def checks(estimate, flow_time, masked):
            """The frames this step would produce, read back: do they carry the content codes of the target,
            the pitch that was asked for, and does the speaker encoder hear the voice that was shown? Weighted
            by the square of the flow time, because early in the path the estimate is still mostly noise."""
            with torch.autocast(device.type, enabled=False):
                estimate = estimate.float()
                when = flow_time.float() ** 2
                per_frame = when[:, None] * masked.float()
                share = per_frame.sum().clamp(min=1e-6)
                content_logits, pitch_logits = read_held(estimate, net)
                read = functional.cross_entropy(content_logits.float().transpose(1, 2), said, reduction="none")
                out = {"content_check": gain * args.content_weight * (read * per_frame).sum() / share}
                if pitch_logits is not None and args.pitch_weight > 0:
                    off = pitch_distribution_loss(pitch_logits, f0, 1.2)
                    out["pitch_check"] = gain * args.pitch_weight * (off * per_frame).sum() / share
                nearness = (frozen_voice(estimate, encoder) * shown.detach().float()).sum(-1)
                likeness = ((1 - nearness) * when).sum() / when.sum().clamp(min=1e-6)
                out["voice_check"] = gain * args.voice_weight * likeness
            return out

        return checks

    def hear(wave, references, factor: float, heard=None) -> dict:
        """What one lesson is made of, measured on the GPU: the frames to produce and their pitch, loudness and
        content codes; what the model hears of them (``heard``, played ``factor`` times faster) as frames,
        content codes and noise measurements on the target's time line; and the reference as a voice prompt."""
        heard = wave if heard is None else heard
        shifted = shift_timbre(heard, factor)
        frames = codec.listen(wave)[:, :frames_per_clip]
        t = frames.shape[1]
        f0 = pitch_track(wave, args.sample_rate, rate, t)[0]
        heard_frames = codec.listen(shifted)
        heard_f0, rough = (pitch_track(shifted, args.sample_rate, rate, heard_frames.shape[1])
                           if measured(config) else (None, None))  # fmt: skip
        noise = noise_input(config, shifted, args.sample_rate, heard_frames, hop, rough)
        voice = codec.listen(references)
        return {
            "heard_f0": align_frames(heard_f0, t, factor) if heard_f0 is not None else None,
            "frames": frames, "f0": f0, "frames_in": align_frames(heard_frames, t, factor),
            "semantic": align_frames(codec.content(shifted, heard_frames), t, factor),
            "noise": align_frames(noise, t, factor), "said": codec.content(wave, frames), "voice": voice,
            # a model taught without a prompt (--prompt-share 0) is never shown one
            "prompt": (prompt_inputs(codec, config, references, args.sample_rate, frames=voice)
                       if config.prompt_seconds > 0 else {}),
        }  # fmt: skip

    def in_another_voice(n: int, heard_as: dict, energy, clips) -> tuple:
        """The first ``n`` clips of the batch as the averaged model sings them in the voice of the clip before
        each (another singer, mostly), and the content codes of that: ``(codes (n, T), kept (n,), floor (n,))``,
        ``kept`` being how much of the clip's words the rendition keeps and ``floor`` the least that counts.
        What the model then hears as its input is the words in a different voice altogether, where the speed
        change of the usual lesson only makes the same singer smaller or larger.

        Until 2.8 a rendition was kept when enough of its content codes were the clip's own. A rendition in
        another voice keeps few of them however well it sings the words (see ``distill.words_kept``: the codes
        know the singer), so that rule kept the renditions whose voice had not changed, and dropped the ones
        the lesson is for. With the pretrained backend the words are now compared by how the content model's
        features move; the codec of this run, which only gives codes, is judged by them as before."""
        order = torch.roll(torch.arange(n, device=device), 1)
        guide = {
            "source": source_features(heard_as["f0"][:n], energy[:n]), "noise": heard_as["noise"][:n],
            "semantic": heard_as["said"][:n], "phonemes": torch.full((n, 1), -1, dtype=torch.long, device=device),
            "speaker": average.copies["speaker"](heard_as["voice"][order]),
            "quality": torch.ones(n, device=device),
            **{name: value[order] for name, value in heard_as["prompt"].items()},
        }  # fmt: skip
        with watch.cast():
            made = average.copies["model"].sample(guide, steps=args.cycle_steps)
        if hasattr(codec, "features"):
            sound = torch.cat([codec.decode_frames(part)[:, 0] for part in made.float().split(4)])
            kept, floor = words_kept(codec.features(clips[:n]), codec.features(sound))
            return codec.content(sound, made), kept, floor
        codes = codec.content_of_frames(made.float())
        usual = (heard_as["semantic"][:n] == heard_as["said"][:n]).float().mean(-1)  # the clip at another speed
        return codes, (codes == heard_as["said"][:n]).float().mean(-1), (args.cycle_agree * usual).clamp(min=0.05)

    # the clips the averaged model is scored on: singers it is never taught when there are any
    held_out = [i for i, t in enumerate(tags) if split[t.singer] == "validation"]

    def fixed_draw(pool: list[int], count: int) -> list[int]:
        order = torch.randperm(len(pool), generator=torch.Generator().manual_seed(7)).tolist()
        return [pool[i] for i in order[: max(0, count)]]

    pool = held_out or train_idx
    scored_on = {  # sung and spoken clips are scored apart: the speech share of the batches falls as the hours
        "sung": fixed_draw([i for i in pool if tags[i].domain != "speech"], args.val_clips),  # pass, and a score
        "spoken": fixed_draw([i for i in pool if tags[i].domain == "speech"], args.val_clips // 2),  # of both mixed
    }  # would then say the model got worse when it only turned to singing
    # the model is for singing: the sung clips decide which weights are the best, unless there are next to none
    few = len(scored_on["sung"]) < min(4, len(scored_on["spoken"]))
    judge = "spoken" if few else "sung"
    by_any: dict[str, list[int]] = {}
    for i, t in enumerate(tags):
        if (split[t.singer] == "validation") == bool(held_out):
            by_any.setdefault(t.singer, []).append(i)
    score_ok = bool(scored_on[judge])
    score_failures, gave_up_scoring = 0, False

    def score_batch(indexes: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
        waves, references = [], []
        for i in indexes:
            waves.append(fit_length(read_wave(vocal_of(records[i]), args.sample_rate), need))
            mates = by_any.get(tags[i].singer) or [i]
            other = mates[(mates.index(i) + 1) % len(mates)]  # the singer's next clip; its own when it has one
            references.append(fit_length(read_wave(vocal_of(records[other]), args.sample_rate), reference_samples))
        return torch.stack(waves), torch.stack(references)

    def score() -> dict:
        """The averaged model on fixed clips, with fixed noise and flow times: a conversion lesson with a
        prompt, as in use. The same clips and the same draws every time, so two scores differ only by the
        model."""
        teacher = average.copies["model"]
        devices = [torch.cuda.current_device()] if device.type == "cuda" else []
        out = {}
        with torch.no_grad(), torch.random.fork_rng(devices=devices):
            for kind, clips in scored_on.items():
                if clips:
                    torch.manual_seed(1234)
                    out[kind] = score_clips(teacher, clips)
        return out

    def score_clips(teacher, clips: list[int]) -> dict:
        totals: dict[str, float] = {}
        seen = 0
        if clips:
            for start in range(0, len(clips), 8):
                wave, references = (x.to(device) for x in score_batch(clips[start : start + 8]))
                if level > 0:
                    wave, references = at_level(wave, 0.7 * level)[0], at_level(references, 0.7 * level)[0]
                made = hear(wave, references, 1.12)
                shown = average.copies["speaker"](made["voice"])
                n = wave.shape[0]
                batch = {
                    "source": source_features(made["f0"], codec.energy(made["frames"])), "noise": made["noise"],
                    "frames": made["frames_in"], "target_frames": made["frames"], "semantic": made["semantic"],
                    "phonemes": torch.full((n, 1), -1, dtype=torch.long, device=device), "speaker": shown,
                    "quality": torch.ones(n, device=device), "f0_hz": made["f0"], "mask_all": True,
                    "aux_losses": make_checks(made["said"], shown, made["f0"], 1.0, average.copies["speaker"],
                                              average.copies.get("reader")),
                    **made["prompt"],
                }  # fmt: skip
                with watch.cast():
                    losses = teacher(batch)
                for name in ("flow", "content_check", "pitch_check", "voice_check"):
                    if name in losses:
                        totals[name] = totals.get(name, 0.0) + float(losses[name]) * n
                seen += n
        return {name: value / max(seen, 1) for name, value in totals.items()}

    def score_best_again(kept_with: float) -> float:
        """best.pt's averaged weights scored on the clips here with this run's loss: they are put in the averaged
        copies for the score and the copies are put back. The score it was kept with when it cannot be read or
        scored; none at all (the next score is the best) when there is no best.pt."""
        if not score_ok:
            return kept_with
        kept = None
        with contextlib.suppress(Exception):
            kept = load_checkpoint(best_file, torch.device("cpu"), "best.pt") if best_file.exists() else None
        if kept is None or kept.get("model") is None:
            log("train: no best.pt to score again; the next score is the best")
            return float("inf")
        held_back = {name: {k: v.detach().to("cpu", copy=True) for k, v in copy_.state_dict().items()}
                     for name, copy_ in average.copies.items()}  # fmt: skip
        here = float("nan")
        try:
            for name, key in (("model", "model"), ("speaker", "speaker"), ("reader", "reader")):
                if name in average.copies and kept.get(key) is not None:
                    average.copies[name].load_state_dict(kept[key])
            here = score().get(judge, {}).get("flow", float("nan"))
        except Exception as error:
            log(f"!! train: best.pt could not be scored again ({type(error).__name__}: {error_text(error)[:100]})")
        finally:
            for name, weights in held_back.items():
                average.copies[name].load_state_dict(weights)
            if device.type == "cuda":
                torch.cuda.empty_cache()
        if not math.isfinite(here):
            log("train: the next score is the best (best.pt could not be scored on this run's loss)")
            return float("inf")
        log(f"train: best.pt scores {here:.4f} with this run's loss (it was kept with {kept_with:.4f}); the score to "
            f"beat is {here:.4f}")  # fmt: skip
        return here

    def keep_best() -> None:
        """Score the averaged model and keep it as best.pt when no earlier one scored better. A stage that
        runs past the point where more steps help (little singing data, many hours) then still hands on its
        best state, not its last. A failure here is said and never stops the stage; after three in a row the
        score is left out, and best.pt follows the averaged weights from then on (until 2.9.2 one failure of any
        kind deleted best.pt here, while the Hub kept the old copy and handed it back at the next pull)."""
        nonlocal score_ok, score_failures, gave_up_scoring
        if gave_up_scoring:
            save_best(None, None)
            return
        if not score_ok:
            return
        failed = None
        try:
            scores = score()
        except Exception as error:
            failed = error
        if failed is not None:  # out of the except clause: its traceback no longer holds the step's tensors
            if device.type == "cuda":
                torch.cuda.empty_cache()
            if out_of_memory(failed):
                log("!! train: no memory left to score the model this time; training goes on")
                return
            score_failures += 1
            log(f"!! train: the score on held-out clips failed ({type(failed).__name__}: "
                f"{error_text(failed)[:120]}); {score_failures} of 3")  # fmt: skip
            if score_failures >= 3:
                score_ok, gave_up_scoring = False, True
                log("!! train: the score is left out from here on; best.pt follows the averaged weights, and the "
                    "stage trains to the end of its hours")  # fmt: skip
                save_best(None, None)
            return
        score_failures = 0
        value = scores.get(judge, {}).get("flow", float("inf"))
        if not math.isfinite(value):
            return
        best["last"] = value
        best["recent"] = [*best.get("recent", []), value][-3:]
        whose = "singers never trained on" if held_out else "training clips: no singer is held out, so optimistic"
        said_ = " | ".join(
            f"{kind} " + " ".join(f"{k.removesuffix('_check')} {v:.4f}" for k, v in parts.items())
            for kind, parts in scores.items()
        )
        if value < best["score"] and all_finite(*average.copies.values()):
            best.update(score=value, step=step, hours=budget.elapsed)
            save_best(scores, value)
            log(f"score at step {step} ({whose}): {said_}; the best so far, kept as best.pt")
        else:
            log(f"score at step {step} ({whose}): {said_}; the best is still step {best['step']} "
                f"({judge} flow {best['score']:.4f})")  # fmt: skip

    def save_best(scores: dict | None, value: float | None) -> None:
        """The averaged weights as best.pt: the ones that scored best, or (``scores`` None) the latest ones once
        the score is left out."""
        if not all_finite(*average.copies.values()):
            return
        copies = average.copies
        save_checkpoint(
            {
                "model": copies["model"].state_dict(),
                "speaker": copies["speaker"].state_dict(),
                **({"reader": copies["reader"].state_dict()} if "reader" in copies else {}),
                "averaged": True,
                "step": step,
                "config": config.__dict__,
                "hours": budget.elapsed,
                **({"scores": scores, "score": value} if scores is not None else {"scored": False}),
                **({"units_id": trained_on} if trained_on else {}),
                **({"release": release} if release else {}),
                "recipe": 4,
            },
            best_file,
            backup=False,
        )

    # ---- the lock (2.9.7). best.pt is kept by the flow score, which says nothing of the voice: the voice of one
    # best.pt after another went up and down as if drawn. So the averaged weights are also listened to every few
    # hours, on the same conversions and the same noise, and kept as voice.pt only when every high heard so far is
    # held and one is raised (helix_lm.music.listen.ratchet). What voice.pt scores can only go up; the end of the
    # stage hands it on as best.pt (pick_by_listening)
    lock_file = run / "voice.pt"
    listen_hours = max(0.0, float(getattr(args, "listen_hours", 0.0) or 0.0))
    listening: dict = {}  # the conversions and the judge of this stage's listenings, made at the first one
    lock: dict = {"records": {}, "step": -1, "settings": {}}
    listen_failures, no_listening = 0, ""
    # ---- the contender (2.9.8). The lock keeps weights only when nothing falls. Weights that take on the voice
    # much better and lose a little of one other measure were turned away and gone at the next save: nobody could
    # choose them. The best of those (helix_lm.music.listen.contends) is kept as contender.pt, on the disk and on
    # the Hub, beside the locked ones. It is never handed on by itself
    contender_file = run / "contender.pt"
    contender: dict = {"step": -1, "heard": {}, "contends": False}

    def listening_ready() -> bool:
        """The conversions and the judge of this stage's listenings, made once; False, and said, without them."""
        nonlocal no_listening
        from helix_lm.music.listen import JudgeUnavailable

        if listening or no_listening:
            return bool(listening)
        made = listening_pairs(root, args.sample_rate, most_pairs=30)
        if not made:
            no_listening = "fewer than two held-out singers with two clips each"
            log(f"train: no listening ({no_listening})")
            return False
        try:
            heard_by = listening_judge(device, codec, average.copies["speaker"])
        except JudgeUnavailable as error:
            no_listening = error_text(error)
            log(f"!! train: {no_listening}. There is no listening in this stage: nothing is kept by what is heard, "
                "and the end of the stage asks for the judge again")  # fmt: skip
            return False
        listening.update(pairs=made, judge=heard_by, told=listened_with(made, heard_by))
        log(f"train: listenings are {len(made)} conversions between held-out singers, one draw each on the same "
            f"noise, the voice heard by {heard_by.name}; "
            + real_voice_said(made, args.sample_rate, heard_by)[1])  # fmt: skip
        return True

    def hear_averaged(settings: dict):
        """The averaged weights as they are, converting every pair of the listening the way ``settings`` say."""
        from helix_lm.music.conversion import converter_for, use_settings
        from helix_lm.music.listen import hear as hear_pairs

        converter = use_settings(converter_for(average.copies["model"], average.copies["speaker"], codec),
                                 **{**PLAIN_SETTINGS, **settings})  # fmt: skip
        converter.candidates = 1  # one draw each, on the same noise at every listening (hear seeds it)
        try:
            return hear_pairs(converter, listening["pairs"], args.sample_rate, listening["judge"])
        finally:
            converter = None
            if device.type == "cuda":
                torch.cuda.empty_cache()

    def hear_file(path: Path):
        """``(what is heard, how they convert)`` of the averaged weights in ``path``: they are put in the averaged
        copies for the listening and the copies are put back (as best.pt is scored again). (None, {}) when the
        file holds no weights."""
        kept = load_checkpoint(path, torch.device("cpu"), path.name)
        if kept is None or kept.get("model") is None or kept.get("speaker") is None:
            return None, {}
        settings = {k: kept[k] for k in ("sampler", "hide_voice", "strength") if kept.get(k) is not None}
        held_back = {name: {k: v.detach().to("cpu", copy=True) for k, v in copy_.state_dict().items()}
                     for name, copy_ in average.copies.items()}  # fmt: skip
        try:
            for name in ("model", "speaker", "reader"):
                if name in average.copies and kept.get(name) is not None:
                    average.copies[name].load_state_dict(kept[name])
            kept = None
            return hear_averaged(settings), settings
        finally:
            for name, weights_ in held_back.items():
                average.copies[name].load_state_dict(weights_)

    def lock_start() -> None:
        """Before the first step: the weights handed on before this stage (best.pt, when the stage goes on from it
        or ended once before) are kept as voice.pt and heard, and what is heard is the highs every listening of
        this stage is held against. Kept first, by a second name for the file: the first better flow score writes
        over best.pt. A run with nothing handed on yet locks nothing until its end: the weights of its first hours
        are not a model to hold later ones to (a buzz reads as a clear voice). Never stops the stage."""
        from helix_lm.music.listen import measures, said

        try:
            if not lock_file.exists():
                if not (best_file.exists() and (went_back or done(root, "train"))):
                    log("train: no weights were handed on before this stage, so nothing is locked yet: its "
                        "listenings are said and written to eval/listen.json, and its end sets the highs")  # fmt: skip
                    return
                keep_as(best_file, lock_file)
                side = {k: v for k, v in checkpoint_meta(best_file).items() if k not in ("records", "listened")}
                write_json(lock_file.with_suffix(".json"), side)
                log(f"train: best.pt (step {side.get('step', '?')}), the weights handed on before this stage, is "
                    "kept as voice.pt: what it scores is locked")  # fmt: skip
            meta = checkpoint_meta(lock_file)
            lock["step"] = int(meta.get("step", -1))
            lock["settings"] = {k: meta[k] for k in ("sampler", "hide_voice", "strength") if meta.get(k) is not None}
            if not listening_ready():
                return
            # (the rehearsal hears the file whatever is said beside it: the card runs this before the paid hours)
            if (meta.get("records") and meta.get("listened") == listening["told"]
                    and not getattr(args, "every_lesson", False)):  # fmt: skip
                lock["records"] = dict(meta["records"])
            else:
                heard, settings = hear_file(lock_file)
                if heard is None:
                    log("!! train: voice.pt holds no weights to hear; nothing is locked until the end of the stage")
                    return
                lock["settings"], lock["records"] = settings, measures(heard)
                write_json(lock_file.with_suffix(".json"), {**meta, **settings, "records": lock["records"],
                                                            "listened": listening["told"]})  # fmt: skip
                note_listening(root, {"step": lock["step"], "hours": round(budget.elapsed, 3), "what": "voice.pt",
                                      "heard": lock["records"], "kept": True, **shown_said(heard)}, lock)  # fmt: skip
                log(f"train: listened to voice.pt (step {lock['step']}): {heard.said()}{groups_said(heard)}")
            log(f"train: locked at step {lock['step']}: "
                + ", ".join(said(name, value) for name, value in lock["records"].items())
                + ". Weights are kept over these only when none of it falls and some of it rises")  # fmt: skip
            contender_start()
        except Exception as error:
            if getattr(args, "every_lesson", False):  # the rehearsal shows it
                raise
            if device.type == "cuda":
                torch.cuda.empty_cache()
            log(f"!! train: the weights handed on could not be heard ({type(error).__name__}: "
                f"{error_text(error)[:120]}); nothing is kept by what is heard until they are")  # fmt: skip

    def contender_start() -> None:
        """What is kept in contender.pt, held against the highs locked now: it still contends, or the locked
        weights have passed it (then the next weights that contend take its place whatever their voice)."""
        from helix_lm.music.listen import contends

        if not contender_file.exists():
            return
        meta = checkpoint_meta(contender_file)
        heard = meta.get("heard") if meta.get("listened") == listening.get("told") else None
        if not isinstance(heard, dict) or getattr(args, "every_lesson", False):
            listened_to, _ = hear_file(contender_file)  # heard another way before: its numbers are not these ones
            if listened_to is None:
                return
            heard = measures_of(listened_to)
            write_json(contender_file.with_suffix(".json"), {**meta, "heard": heard, "listened": listening["told"]})
        contender.update(step=int(meta.get("step", -1)), heard=dict(heard),
                         contends=contends(heard, lock["records"]))  # fmt: skip
        log(f"train: contender.pt is step {contender['step']} ("
            + ("it takes on the voice better than the locked weights and gives up a little elsewhere"
               if contender["contends"] else "the locked weights have passed it") + ")")  # fmt: skip

    def measures_of(heard) -> dict:
        from helix_lm.music.listen import measures

        return measures(heard)

    def save_contender(now: dict, fell: list) -> None:
        """The averaged weights as contender.pt, with what they were heard as and which highs they are under."""
        copies = average.copies
        save_checkpoint(
            {
                "model": copies["model"].state_dict(),
                "speaker": copies["speaker"].state_dict(),
                **({"reader": copies["reader"].state_dict()} if "reader" in copies else {}),
                "averaged": True,
                "step": step,
                "config": config.__dict__,
                "hours": budget.elapsed,
                **({"units_id": trained_on} if trained_on else {}),
                **({"release": release} if release else {}),
                "recipe": 4,
                "picked": "contender",
                "heard": now,
                "fell": fell,
                "against": {"step": lock["step"], "records": lock["records"]},
                "listened": listening["told"],
                **lock["settings"],
                **superseding(contender_file, step),
            },
            contender_file,
            backup=False,
        )
        contender.update(step=step, heard=dict(now), contends=True)

    def save_lock(records: dict, now: dict) -> None:
        """The averaged weights as voice.pt, with the highs they hold and what those were measured with."""
        copies = average.copies
        save_checkpoint(
            {
                "model": copies["model"].state_dict(),
                "speaker": copies["speaker"].state_dict(),
                **({"reader": copies["reader"].state_dict()} if "reader" in copies else {}),
                "averaged": True,
                "step": step,
                "config": config.__dict__,
                "hours": budget.elapsed,
                **({"units_id": trained_on} if trained_on else {}),
                **({"release": release} if release else {}),
                "recipe": 4,
                "picked": "listening",
                "records": records,
                "heard": now,
                "listened": listening["told"],
                **lock["settings"],
                **superseding(lock_file, step),
            },
            lock_file,
            backup=False,
        )
        lock.update(records=records, step=step)

    def listen_now() -> None:
        """One listening of the averaged weights. They become voice.pt when every high locked so far is held and
        at least one is raised; else voice.pt stays, and what fell is said. Either way the listening is written to
        eval/listen.json. Never stops the stage: a listening that fails is said, and after three in a row the
        stage goes on without (the end of the stage listens again)."""
        nonlocal listen_failures, no_listening
        from helix_lm.music.listen import contends, falls_said, measures, ratchet, said

        if no_listening:
            return
        failed = None
        try:
            if lock_file.exists() and not lock["records"]:
                lock_start()  # the weights handed on, not heard yet (a listening that failed before)
            if not listening_ready():
                return
            began = time.time()
            heard = hear_averaged(lock["settings"])
            took = time.time() - began  # a listening is paid for in the stage's hours: the log says what it costs
            now = measures(heard)
            entry = {"step": step, "hours": round(budget.elapsed, 3), "what": "the averaged weights", "heard": now,
                     "seconds": round(took, 1), **shown_said(heard)}  # fmt: skip
            line = (f"listening at step {step} ({budget.elapsed:.1f} h, heard in {took:.0f} s): {heard.said()}"
                    f"{groups_said(heard)}")  # fmt: skip
            if not lock["records"]:
                log(f"{line}; nothing is locked yet")
            else:
                kept, records, fell, rose = ratchet(heard, lock["records"])
                if kept and not all_finite(*average.copies.values()):
                    kept, fell = False, []
                if kept:
                    held_at = lock["step"]
                    save_lock(records, now)
                    entry.update(kept=True, rose=rose)
                    log(f"{line}; every high is held and {', '.join(rose)} rose: kept as voice.pt (it was step "
                        f"{held_at})")  # fmt: skip
                    if contender["contends"] and not contends(contender["heard"], lock["records"]):
                        contender["contends"] = False
                        log(f"train: the locked weights have passed contender.pt (step {contender['step']})")
                else:
                    entry.update(kept=False, fell=fell, rose=rose)
                    why = falls_said(now, lock["records"], fell) if fell else "nothing rose over its high"
                    log(f"{line}; not kept ({why}): voice.pt stays at step {lock['step']}")
                    # turned away by the lock, and still the better voice by far: kept beside the locked weights
                    ahead = (not contender["contends"]
                             or now.get("margin", -math.inf) > contender["heard"].get("margin", -math.inf))
                    if contends(now, lock["records"]) and ahead and all_finite(*average.copies.values()):
                        save_contender(now, fell)
                        entry.update(contender=True)
                        log(f"train: these weights take on the voice clearly better ({said('margin', now['margin'])}"
                            f", the locked {said('margin', lock['records']['margin'])}) and give up "
                            f"{falls_said(now, lock['records'], fell) if fell else 'nothing past the lock'}: kept as "
                            "contender.pt, beside voice.pt. They are not handed on; they are there to choose")
            note_listening(root, entry, lock)
        except Exception as error:
            failed = error
        if failed is None:
            listen_failures = 0
            return
        if device.type == "cuda":  # out of the except clause: its traceback no longer holds the tensors
            torch.cuda.empty_cache()
        if getattr(args, "every_lesson", False):  # the rehearsal shows it
            raise failed
        if out_of_memory(failed):
            log("!! train: no memory left to listen this time; training goes on")
            return
        listen_failures += 1
        log(f"!! train: the listening failed ({type(failed).__name__}: {error_text(failed)[:120]}); "
            f"{listen_failures} of 3")  # fmt: skip
        if listen_failures >= 3:
            no_listening = "three listenings in a row failed"
            log("!! train: no more listenings in this stage; voice.pt stays as it is, and the end of the stage "
                "listens again")  # fmt: skip

    def past_its_best() -> bool:
        """True when the stage should end before its hours do: for --patience-hours of training no score came
        near the best one, and the last three are worse than the best by more than the margin (one unlucky
        score is not the end). With hours to spare and a few hours of singing to learn from, the model passes
        over the same clips thousands of times; from some point on it gets better at those clips and worse at
        singers it has not heard. best.pt already holds the model from before that point, so the hours after it
        only cost money."""
        if args.patience_hours <= 0 or not score_ok or not math.isfinite(best["score"]):
            return False
        since = budget.elapsed - max(best["hours"], waited_from)
        recent = best.get("recent") or [best.get("last", best["score"])]
        line = best["score"] * (1.0 + args.patience_margin)
        # the scores there was time for since the best (with a score after every step, the ones taken)
        chances = int(since * 3600 / SAVE_SECONDS) if SAVE_SECONDS > 0 else len(recent)
        worse = len(recent) >= min(3, chances) and all(v > line for v in recent)
        return worse and since >= args.patience_hours and budget.elapsed >= args.patience_after * budget.hours

    prefetch = Prefetcher(make_batch, lambda: sizer.size, chunk=8, workers=loader_workers(args.loader_workers),
                          seed=step, device=device, mode=args.loader_mode)  # fmt: skip
    log(f"train: {prefetch.workers} {prefetch.kind} read the clips; the pitch and what the model hears are made "
        f"on {device}")  # fmt: skip
    seconds = reference_frames / rate
    log(f"train: {args.convert_share:.0%} of the batches teach conversion (all frames masked, the input in a "
        f"voice shifted by up to {math.exp(args.timbre_shift) - 1:.0%}; {args.prompt_share:.0%} of them with "
        f"up to {seconds:.0f} s of the reference as a voice prompt), the rest teach editing")  # fmt: skip
    log(f"train: {args.transpose_share:.0%} of the batches are transposed into other registers; what a step "
        "would produce is read back for content, voice"
        + (" and pitch" if reader is not None else "")
        + f"; noise stream reads {config.noise_input}; guidance hides the prompt: {config.guide_prompt}; "
        f"{len(scored_on['sung'])} sung and {len(scored_on['spoken'])} spoken clips score the averaged model "
        f"(the {judge} ones decide)")  # fmt: skip
    pair_feed = None
    distill_share = pair_share(args.distill_share, len(pairs))
    if pairs:
        try:
            pair_feed = Prefetcher(make_pairs, lambda: sizer.size, chunk=8, workers=max(1, prefetch.workers // 4),
                                   seed=step + 7, device=device, mode=args.loader_mode)  # fmt: skip
        except BaseException:  # the first feeder's workers are stopped too: a retry starts its own
            prefetch.close()
            raise
        both = sum(bool(row.get("forward")) for row in pairs)
        log(f"train: {len(pairs)} pairs from the teacher; {distill_share:.1%} of the conversion batches are pairs"
            + (f" ({args.distill_share:.0%} once there are {PAIRS_FOR_FULL_SHARE:,}: fewer would be learned by heart)"
               if distill_share < args.distill_share else "")
            + f". {both} of them teach in both directions, and {args.distill_forward:.0%} of the time such a "
            "pair is asked for the teacher's rendition; in every other pair lesson, and in every other batch, "
            "what is asked for is a recording")  # fmt: skip
    elif args.distill_share > 0 and teacher_on(args):
        log("train: no pairs from the teacher on this machine; every lesson is from recordings")
    parallel_feed, parallel_share = None, 0.0
    if alike:
        # not more than the conversion batches the teacher's pairs leave
        parallel_share = min(float(args.parallel_share), 1.0 - (distill_share if pair_feed is not None else 0.0))
        try:
            parallel_feed = Prefetcher(make_parallel, lambda: sizer.size, chunk=8,
                                       workers=max(1, prefetch.workers // 4), seed=step + 11, device=device,
                                       mode=args.loader_mode)  # fmt: skip
        except BaseException:  # the other feeders' workers are stopped too: a retry starts its own
            prefetch.close()
            if pair_feed is not None:
                pair_feed.close()
            raise
        log(f"train: {len(alike):,} takes are sung alike by two or more of the "
            f"{len({tags[i].singer for group in alike for i in group})} voices of the ACE sets; "
            f"{parallel_share:.1%} of the conversion batches hear one voice sing a take and are asked for another "
            "voice's take of it, shown by another take of that voice (--parallel-share)")  # fmt: skip
    if args.fx_share > 0 or args.tuned_share > 0:
        log(f"train: in the conversion batches, {args.fx_share:.0%} of the clips are heard as a produced vocal (pitch "
            "correction, saturation, telephone EQ, compression, chorus or double, echoes and throws, a hall or a "
            f"plate) and still asked for dry; {args.tuned_share:.0%} are sung pitch-corrected, snaps and "
            "all")  # fmt: skip
    try:  # the batch workers are stopped however the loop ends: a stage tried again starts its own
        last_share = -1.0
        watch = Watch("train", device)
        counts = dict.fromkeys(("convert", "prompt", "transposed", "cycled", "heard", "pairs", "forward", "backed",
                                "produced", "tuned", "parallel"), 0)  # fmt: skip
        cycle_failures, reads, first_step, oom_in_a_row = 0, 0.0, step, 0
        # an early end decided before a stop or a session's end is kept, with these very hours asked for
        finished_at = float(ended) if ended is not None and hours_match(float(ended), budget.hours, True) else None
        budget.restart()  # the hours count training, not the set-up above
        # the patience goes on from where it was when the hours asked for are the same; with more hours it starts
        # again (until 2.9.2 every restart gave it back whole: up to six hours past the best in each session)
        waited_from = 0.0 if same_hours else budget.elapsed
        if went_back:  # the state gone back to is saved at once and kept as the backup too: a loss that blows up
            save()     # later goes back to it, never to the steps left behind
            keep_as(ckpt, backup_of(ckpt))
            keep_as(ckpt.with_suffix(".json"), backup_of(ckpt).with_suffix(".json"))
            log(f"train: saved at step {step} from best.pt's weights, and kept as the backup")
            # best.pt's weights scored on the clips here are the score to beat. A new machine prepares the clips
            # again, and one clip more or less draws other clips to score on: the score best.pt was kept with,
            # on the first machine's clips, would be beaten there too easily, or never
            if score_ok:
                try:
                    here = score().get(judge, {}).get("flow", float("inf"))
                except Exception as error:
                    here = float("nan")
                    log(f"!! train: best.pt could not be scored here ({type(error).__name__}: "
                        f"{error_text(error)[:100]}); the score it was kept with stands")  # fmt: skip
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                if math.isfinite(here):
                    log(f"train: best.pt scores {here:.4f} on the clips here (it was kept with {best['score']:.4f});"
                        f" the score to beat is {here:.4f}")  # fmt: skip
                    best["score"] = here
            budget.restart()  # the save and the score above are set-up: the hours count training
        elif rescore:
            log(f"train: the scores were read with {describe_recipe(scored_with)}; this run reads them with "
                f"{describe_recipe(scoring_recipe(config.__dict__))}: best.pt is scored again first")  # fmt: skip
            best["score"] = score_best_again(best["score"])
            budget.restart()  # the score above is set-up: the hours count training
        lock_start()  # the highs every listening of this stage is held against (2.9.7)
        budget.restart()  # the listening above is set-up: the hours count training
        last_listen = budget.elapsed
        # the lessons that are a help to the model and never a reason to stop the stage: one that fails is left
        # out for that step, and after three failures for the rest of the stage (in the rehearsal it raises)
        lesson_failures = {"tuned": 0, "backed": 0, "produced": 0}

        def lesson(name: str, fallback, make, *given, **named):
            """``make(*given, **named)``, or ``fallback`` when it fails (and after three failures, at once)."""
            if lesson_failures[name] >= 3:
                return fallback
            try:
                return make(*given, **named)
            except Exception as error:
                if getattr(args, "every_lesson", False):
                    raise
                lesson_failures[name] += 1
                if out_of_memory(error) and device.type == "cuda":
                    torch.cuda.empty_cache()
                log(f"!! train: the {name} lesson failed ({type(error).__name__}: {error_text(error)[:100]}); "
                    f"{lesson_failures[name]} of 3" + ("; left out from here on" if lesson_failures[name] >= 3
                                                        else ""))  # fmt: skip
                return fallback

        # the running statistics of normalization layers: a step that is skipped must not keep what its forward
        # pass wrote into them (a NaN there would stay for good)
        norms = [m for net in taught.values() for m in net.modules()
                 if isinstance(m, torch.nn.modules.batchnorm._BatchNorm) and m.track_running_stats]  # fmt: skip
        # the rehearsal runs one of each kind of lesson whatever its seconds are: a lesson that was never run there
        # would first run hours into the paid run
        # (four of them, and six when there are takes sung alike: the fifth step is that lesson)
        lessons_shown = 6 if parallel_feed is not None else 4
        while finished_at is None and (keep_going(budget, root)
                                       or one_more(args, step - first_step, root, least=lessons_shown)):  # fmt: skip
            progress = budget.elapsed / max(budget.hours, 1e-6)
            share = speech_share_at(progress, args.speech_share_start, args.speech_share_end)
            if abs(share - last_share) >= 0.05:  # re-derive the sampler as the curriculum moves (in place: shared)
                # the teacher's pairs are all sung: the recordings carry more speech so that the batches hold the
                # share asked for (until 2.9.2 they held about three quarters of it)
                drawn = share
                all_sung = (distill_share if pair_feed is not None else 0.0) + parallel_share
                if all_sung > 0:  # (the takes sung alike are all sung too)
                    drawn = min(1.0, share / max(1e-6, 1.0 - args.convert_share * all_sung))
                weights.copy_(mixture_weights(train_tags, drawn, boost=boost, capped=renditions, cap=ace_cap))
                last_share = share
                log(f"curriculum: speech share now {share:.0%}"
                    + (f" ({drawn:.0%} of the recordings drawn: the lessons that are heard in one voice and asked "
                       "for in another are all sung)" if drawn != share else ""))  # fmt: skip
            lr_now = cosine_rate(step - warm_from, progress, warm_steps, args.lr_floor)  # (``rate``: the frames')
            set_rates((optimizer,), full, lr_scale * lr_now)
            # in the rehearsal the first steps are one of each lesson, so that none is left to a draw: a conversion
            # with a prompt, transposed, heard in another voice; an edit; a pair from the teacher; an edit
            each = getattr(args, "every_lesson", False) and step - first_step < lessons_shown
            convert = (step - first_step) % 2 == 0 if each else float(torch.rand(())) < args.convert_share
            paired = parallel = False
            if each:
                paired = convert and pair_feed is not None and step - first_step == 2
                parallel = convert and parallel_feed is not None and step - first_step == 4
            elif convert and (pair_feed is not None or parallel_feed is not None):
                # one draw decides: the teacher's pairs take their share, the takes sung alike the share after it
                drawn_at = float(torch.rand(()))
                edge = distill_share if pair_feed is not None else 0.0
                paired = drawn_at < edge
                parallel = parallel_feed is not None and edge <= drawn_at < edge + parallel_share
            heard_as, forwards = None, []
            if paired or parallel:
                (wave, accents, singers, rows, loss_weights, techniques, references, heard_as,
                 forwards) = (parallel_feed if parallel else pair_feed).get()  # fmt: skip
                heard_as = heard_as.to(device, non_blocking=True)
                paired = True  # from here on both are one kind: heard in one voice, asked for in another
            else:
                wave, accents, singers, rows, loss_weights, techniques, references = prefetch.get()
            wave = wave.to(device, non_blocking=True)
            references = references.to(device, non_blocking=True)
            # a pair is always shown its voice: the voice is the whole point of it
            shows = each or paired or float(torch.rand(())) < args.prompt_share
            prompted = convert and config.prompt_seconds > 0 and shows
            factor = 1.0
            if convert and not paired and args.timbre_shift > 0:
                amount = args.timbre_shift * (0.25 + 0.75 * float(torch.rand(())))
                factor = math.exp(amount if float(torch.rand(())) < 0.5 else -amount)
                # what is heard takes one of a few dozen lengths, not a new one each step: each new length is a
                # new FFT plan and a new cuDNN search on the card
                factor = need / max(4096, round(need / factor / 4096) * 4096)
            transpose = 1.0
            if (each and convert) or float(torch.rand(())) < args.transpose_share:
                # from 1.4 semitones down to 2.8 up, in 25 steps (a few lengths, as above)
                transpose = math.exp(-0.08 + 0.24 * int(torch.randint(0, 25, ())) / 24)
            gain = min(1.0, step / max(1.0, 2.0 * args.warmup_steps))  # the readers learn first, then they judge
            cycled = 0
            stats = [b.detach().clone() for m in norms for b in m.buffers()]
            oom = False
            try:
                with torch.no_grad():
                    if abs(transpose - 1.0) > 0.01:
                        # a new singer in another register out of a real one: the clip and the reference move
                        # together, so the voice shown is still the voice to sing in; the pitch is tracked after
                        wave = fit_length(shift_timbre(wave, transpose), need)
                        references = fit_length(shift_timbre(references, transpose), reference_samples)
                        if heard_as is not None:  # what is heard of a pair moves with what is asked for
                            heard_as = fit_length(shift_timbre(heard_as, transpose), need)
                    tuned = 0
                    if convert and not paired and (each or args.tuned_share > 0):
                        # a voice that is itself pitch-corrected: the model has to have sung a snap before one is
                        # asked of it (vocal_fx.tuned_batch)
                        before_tune = wave
                        wave = lesson("tuned", wave, tuned_batch, wave, args.sample_rate,
                                      1.0 if each else args.tuned_share, frame_rate=rate)  # fmt: skip
                        tuned = int((wave != before_tune).flatten(1).any(-1).sum())
                    gains = torch.ones(rows, 1, device=device)
                    if level > 0:  # every clip at a level of its own, up to the vocoder's full level
                        peaks = level * (0.3 + 0.7 * torch.rand(rows, 1, device=device))
                        wave, gains = at_level(wave, peaks)
                        references = at_level(references, level * (0.3 + 0.7 * torch.rand(rows, 1, device=device)))[0]
                        if heard_as is not None:
                            heard_as = at_level(heard_as, peaks)[0]
                    heard, touched = augment_batch(wave if heard_as is None else heard_as, args.sample_rate,
                                                   prob=args.augment_prob, return_chosen=True)  # fmt: skip
                    backed = False
                    if (convert and not paired and rows > 1 and args.backing_prob > 0
                            and (each or float(torch.rand(())) < args.backing_prob)):  # fmt: skip
                        # a second voice under the lead, as a song's vocal stem has it: half of the time the clip
                        # itself a third to a fifth away (a harmony, sung with the lead), half of the time another
                        # clip of the batch (an ad-lib). The pitch, and what is asked for, stay the lead's alone
                        if float(torch.rand(())) < 0.5:
                            interval = (-5, -4, -3, 3, 4, 5, 7)[int(torch.randint(0, 7, ()))]
                            under = lesson("backed", None, move_pitch, wave, interval, args.sample_rate)
                        else:
                            under = torch.roll(wave, 1, 0)
                        if under is not None:
                            quieter = 10 ** (-(4.0 + 10.0 * torch.rand(rows, 1, device=device)) / 20)
                            heard = heard + quieter * under
                            backed = True
                    produced = 0
                    if convert and (each or args.fx_share > 0):
                        # what a produced song's lead is heard as: pitch correction, colour, a chorus or double,
                        # echoes and throws, a hall or a plate; the dry voice is still what is asked for
                        heard, chosen_fx = lesson("produced", (heard, torch.zeros_like(touched)), production_batch,
                                                  heard, args.sample_rate, 1.0 if each else args.fx_share,
                                                  frame_rate=rate, return_chosen=True)  # fmt: skip
                        touched = touched | chosen_fx
                        produced = int(chosen_fx.sum())
                    made = hear(wave, references, factor, heard)
                    frames, f0, semantic, said, voice = (made[k] for k in ("frames", "f0", "semantic", "said",
                                                                           "voice"))  # fmt: skip
                    t = frames.shape[1]
                    noise_in = made["noise"]
                    if paired and measured(config) and made["prompt"] and made["heard_f0"] is not None:
                        # the voice heard is not the voice asked for: how breathy the result is comes from the
                        # voice that is shown, as it does in a conversion (inputs.with_texture)
                        of_voice = texture_of(made["prompt"]["prompt_noise"], made["prompt"]["prompt_f0"])
                        noise_in = with_texture(noise_in, made["heard_f0"], of_voice)
                    energy = codec.energy(frames)
                    loud_db = wave[:, : t * hop].reshape(rows, t, hop).pow(2).mean(-1).clamp(min=1e-10).log10() * 10
                    # a frame is sound within 35 dB of the clip's loudest and above -60 dB of full scale as it was
                    # recorded: a cut that is all room noise, raised to a singing level, has no consonants to weigh
                    as_recorded = loud_db - 20.0 * torch.log10(gains.clamp(min=1e-6))
                    loud = (loud_db > loud_db.amax(-1, keepdim=True) - 35.0) & (as_recorded > -60.0)
                    # consonants and breaths (sound without pitch) are few frames and the first to smear: they count
                    # more
                    frame_weights = 1.0 + args.consonant_weight * (loud & (f0 <= 0)).float()
                    # so do the frames a voice is hardest to follow in: where the pitch moves fast (a run, a trill,
                    # the turns of a wide vibrato: a semitone a frame counts in full) and where it sits high
                    log_f0 = torch.log2(f0.clamp(min=1.0))
                    moving = (functional.pad(log_f0[:, 1:] - log_f0[:, :-1], (1, 0)).abs() * 12.0).clamp(max=1.0)
                    moving = moving * ((f0 > 0) & (functional.pad(f0[:, :-1], (1, 0)) > 0)).float()
                    high = (torch.log2(f0.clamp(min=1.0) / args.high_from) * (f0 > 0)).clamp(0.0, 1.0)
                    frame_weights = frame_weights + args.motion_weight * moving + args.high_weight * high
                    if (convert and not paired and rows > 1 and cycle_failures < 3 and progress >= args.cycle_after
                            and (each or float(torch.rand(())) < args.cycle_share)):  # fmt: skip
                        try:
                            few = min(rows, max(2, args.cycle_rows))
                            # a rendition that lost the words teaches nothing: each is measured against the
                            # clip it was sung from, and against the least that counts as keeping its words
                            codes, kept, floor = in_another_voice(few, made, energy, wave)
                            use = kept >= floor
                            semantic = semantic.clone()
                            semantic[:few] = torch.where(use[:, None], codes, semantic[:few])
                            cycled = int(use.sum())
                            if not counts["heard"]:
                                log(f"train: the first lesson in another voice: {cycled} of {few} renditions kept "
                                    f"their words (they measure {float(kept.mean()):.2f} on average, and "
                                    f"{float(floor.mean()):.2f} is needed)")  # fmt: skip
                            counts["heard"] += 1
                        except torch.cuda.OutOfMemoryError:
                            cycle_failures += 1
                            torch.cuda.empty_cache()
                            log(f"train: no memory for the lesson in another voice this step ({cycle_failures} of 3)")
                        except Exception as error:  # the lesson is a help, never a reason to stop the stage
                            cycle_failures += 1
                            log(f"!! train: the lesson in another voice failed ({type(error).__name__}: "
                                f"{str(error)[:100]}); {cycle_failures} of 3")  # fmt: skip
                        if cycle_failures >= 3:
                            log("!! train: the lesson in another voice is left out from here on")
                shown = speaker_encoder(voice)  # the voice of another clip of the singer: the one to sing in
                singer = torch.tensor(singers, device=device)
                technique = torch.tensor(techniques, device=device)
                if args.technique_drop > 0:  # a conversion in use is not told the technique: "plain" has to cover all
                    technique = torch.where(torch.rand(rows, device=device) < args.technique_drop, 0, technique)
                batch = {
                    "source": source_features(f0, energy), "noise": noise_in, "frames": made["frames_in"],
                    "target_frames": frames, "semantic": semantic,
                    "phonemes": torch.full((rows, 1), -1, dtype=torch.long, device=device),
                    "speaker": shown, "singer": singer,
                    "accent": torch.tensor(accents, device=device),
                    "technique": technique,
                    # what the intake says of a rough input, and of a clean one
                    "quality": torch.where(touched, 0.6, 1.0),
                    "f0_hz": f0, "weights": loss_weights.to(device), "frame_weights": frame_weights,
                }  # fmt: skip
                if args.content_weight > 0 or args.voice_weight > 0:
                    batch["aux_losses"] = make_checks(said, shown, f0, gain)
                if convert:
                    batch["mask_all"] = True
                if prompted:  # a prompt of its own length each time: a reference in use is as long as it is
                    lead = max(1, int(voice.shape[1] * (0.5 + 0.5 * int(torch.randint(0, 9, ())) / 8)))
                    batch.update({name: value[:, :lead] for name, value in made["prompt"].items()})
                with watch.cast():
                    losses = model(batch)
                    if reader is not None:  # the reader's own lesson, on real frames with a little noise on them
                        blurred = frames + 0.15 * torch.rand(rows, 1, 1, device=device) * torch.randn_like(frames)
                        content_logits, pitch_logits = reader(blurred)
                total = losses["total"]
                if reader is not None:
                    losses["reader"] = functional.cross_entropy(
                        content_logits.float().transpose(1, 2), said
                    ) + pitch_distribution_loss(pitch_logits.float(), f0, 1.2).mean()
                    total = total + losses["reader"]
                    reads = float((content_logits.argmax(-1) == said).float().mean())
                if args.contrast_weight > 0 and rows > 1:
                    own = speaker_encoder(frames)  # the clip's own voice, to tell singers apart
                    losses["voice_contrast"] = args.contrast_weight * voice_contrast(shown, own, singer)
                    total = total + losses["voice_contrast"]
                losses["total"] = total
                optimizer.zero_grad(set_to_none=True)
                total.backward()
                norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
                if reader_params:  # clipped on its own: early on its gradient would use up the model's share
                    norm = norm + torch.nn.utils.clip_grad_norm_(reader_params, 1.0)
                taken = watch.ok(norm)
                if taken:
                    optimizer.step()
            except Diverged:
                fell()
                raise
            except Exception as error:  # an out-of-memory, also one a CUDA library says as a plain RuntimeError
                if not out_of_memory(error):
                    raise
                oom = True
            if oom:
                # out of the except clause, where its traceback no longer holds the failed step's tensors (the
                # cache could not be emptied inside it): the batch goes back to the last size that fit, and on
                optimizer.zero_grad(set_to_none=True)
                wave = references = batch = losses = total = frames = heard = semantic = voice = shown = None
                made = said = frame_weights = energy = heard_as = noise_in = None
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                oom_in_a_row += 1
                if oom_in_a_row >= 6:  # nothing fits any more: the stage starts again from its checkpoint
                    raise RuntimeError(f"train: out of memory {oom_in_a_row} steps in a row (batch {sizer.size})")
                log(f"out of memory: batch now {sizer.out_of_memory()} clips of {args.clip_seconds:.0f} s")
                continue
            oom_in_a_row = 0
            if not taken:
                optimizer.zero_grad(set_to_none=True)
                with torch.no_grad():
                    for b, kept in zip((b for m in norms for b in m.buffers()), stats, strict=True):
                        b.copy_(kept)
                continue
            step += 1
            average.update(step)
            counts["convert"] += int(convert)
            counts["prompt"] += int(prompted)
            counts["transposed"] += int(abs(transpose - 1.0) > 0.01)
            counts["cycled"] += cycled
            if parallel and not counts["parallel"]:
                log(f"train: the first lesson on takes sung alike: {rows} clips heard in one voice of the ACE sets "
                    "and asked for in another")  # fmt: skip
            elif paired and not parallel and not counts["pairs"]:
                log(f"train: the first lesson on pairs from the teacher: {rows} clips, {int(sum(forwards))} of them "
                    "asked for the teacher's rendition and the others for the real take")  # fmt: skip
            if backed and not counts["backed"]:
                log("train: the first lesson with a second voice under the lead")
            if produced and not counts["produced"]:
                log(f"train: the first lesson on a produced vocal: {produced} of {rows} clips heard through pitch "
                    "correction, colour, chorus, echoes or a hall, and asked for dry")  # fmt: skip
            if tuned and not counts["tuned"]:
                log(f"train: the first lesson in a pitch-corrected voice: {tuned} of {rows} clips sung with snaps")
            counts["pairs"] += int(paired and not parallel)
            counts["parallel"] += int(parallel)
            counts["forward"] += int(sum(forwards))
            counts["backed"] += int(backed)
            counts["produced"] += produced
            counts["tuned"] += tuned
            sizer.tick(rows)
            if step % 20 == 0:
                log(
                    f"step {step}: "
                    + " ".join(f"{k} {float(v.detach()):.3f}" for k, v in losses.items() if k != "mask_fraction")
                    + (f" reads {reads:.0%}" if reader is not None else "")
                    + f" batch {rows}, GPU waited for data {prefetch.wait_share():.0%}"
                    + (f" and for pairs {pair_feed.wait_share():.0%}" if pair_feed is not None else "")
                    + (f", {watch.skipped} steps skipped" if watch.skipped else "")
                    + (f", {int(unreadable)} clips could not be read" if int(unreadable) else "")
                )
            if time.time() - last_save > SAVE_SECONDS:
                keep_best()
                save()
                last_save = time.time()
                if falls and step - first_step >= 2000:  # calm again: the next blow-up counts from one
                    calm.unlink(missing_ok=True)
                    falls = 0
                log(f"checkpoint at step {step} ({budget.elapsed:.1f} h trained; this run: {counts['convert']} "
                    f"conversion steps, {counts['prompt']} with a prompt, {counts['transposed']} transposed, "
                    f"{counts['cycled']} clips heard in another voice, {counts['pairs']} steps on the teacher's "
                    f"pairs ({counts['forward']} clips of them asked for the teacher's rendition), "
                    f"{counts['parallel']} steps on takes sung alike in two voices, "
                    f"{counts['backed']} steps with a second voice under the lead, {counts['produced']} clips heard "
                    f"as a produced vocal, {counts['tuned']} sung pitch-corrected)")  # fmt: skip
                # after the save, before the push: what it keeps goes to the Hub with this push. Not once a stop
                # was asked for: a machine that is being taken back has no minutes for it
                if listen_hours > 0 and not STOP.is_set() and budget.elapsed - last_listen >= listen_hours:
                    listen_now()
                    last_listen = budget.elapsed
                hub_push(args, reason=f"train step {step}")
                if past_its_best():
                    finished_at = budget.hours
                    log(f"train: for {budget.elapsed - max(best['hours'], waited_from):.1f} h no score on held-out "
                        f"singers came within {args.patience_margin:.0%} of the best (step {best['step']}, at "
                        f"{best['hours']:.1f} h). More steps are not helping: the stage ends "
                        f"{budget.remaining:.1f} h before its hours do, and best.pt is the model. "
                        "--patience-hours 0 trains to the end")  # fmt: skip
                    break
    finally:  # the pairs' feeders first: each gives torch back the threads it found, the first one last
        if parallel_feed is not None:
            parallel_feed.close()
        if pair_feed is not None:
            pair_feed.close()
        prefetch.close()
    if step > 0 and not STOP.is_set() and finished_at is None:
        keep_best()
    save()
    log(f"saved at step {step}")
    if getattr(args, "every_lesson", False) and listen_hours > 0 and step > 0 and not STOP.is_set():
        listen_now()  # the rehearsal: a listening of the paid run is hours in, and must not first run there
    stop_if_session_ends(args, "train")
    if step > 0 and not STOP.is_set() and not getattr(args, "no_pick", False):
        pick_by_listening(args, root, codec, device)
    mark(root, "train")
    # the last weights and best.pt go to the Hub now, not at the next push: the evaluation takes a while
    push_patiently(args, "train done")


def scoring_recipe(config: dict) -> tuple:
    """What a held-out flow score depends on besides the weights: where the flow's lessons fall and how a low
    voice's low bands count (a checkpoint from before 2.9.4 has neither field: logit-normal, no weights)."""
    bands = int(config.get("low_bands", 0) or 0)
    weight = float(config.get("low_band_weight", 1.0) or 1.0)
    if bands <= 0 or weight == 1.0:
        bands, weight = 0, 1.0
    return str(config.get("time_sampling", "logit_normal")), bands, weight


def describe_recipe(recipe: tuple) -> str:
    how, bands, weight = recipe
    return f"{how} flow times" + (f" and {bands} low bands counted x{weight:g}" if bands else "")


def low_bands_of(codec, below_hz: float = 1500.0) -> int:
    """How many of the codec's frame bands lie below ``below_hz`` (:func:`helix_lm.music.inputs.bands_below`): 0
    for the codec of this package, whose frames are not bands of a spectrum."""
    from helix_lm.music.inputs import bands_below

    return bands_below(codec, below_hz)


def listening_pairs(root: Path, sample_rate: int, most: int = 6, seconds: float = 10.0, most_pairs: int = 30) -> list:
    """Conversions to listen to: a sung clip of each singer the model is never taught, sung in the voice of each
    other such singer (shown one of that singer's clips, and heard against another), up to ``most_pairs``.
    VocalSet's five benchmark singers come first. The pairs come round by round, every singer into the next one
    and then into the one after, so a cap still asks for every voice. Each pair says whether the voice asked for is
    a man's or a woman's (from VocalSet's names), and :class:`helix_lm.music.listen.Heard` sums each up apart.
    Empty when there are fewer than two such singers with two clips each.

    Until 2.9.6 each singer was sung into the next one only: five conversions can confirm a fix and say little
    about a model."""
    from helix_lm.audio.data import read_wave
    from helix_lm.music.regularize import ClipTags

    records = prepared_records(root)
    tags = [ClipTags(**r["tags"]) for r in records]
    split = singer_split(tags)
    by_singer: dict[str, list[dict]] = {}
    for record, tag in zip(records, tags, strict=True):
        if split[tag.singer] == "validation" and tag.domain != "speech":
            by_singer.setdefault(tag.singer, []).append(record)
    singers = sorted((name for name, clips in by_singer.items() if len(clips) >= 2),
                     key=lambda name: (not benchmark_singer(name), name))[:most]  # fmt: skip
    if len(singers) < 2:
        return []
    read: dict = {}

    def clip(singer: str, which: int):
        if (singer, which) not in read:  # each clip read once, however many pairs it is in
            record = by_singer[singer][which]
            path = Path(record["dir"]) / f"{Path(record['path']).stem}.vocal.wav"
            read[(singer, which)] = read_wave(path, sample_rate).reshape(-1)[: int(seconds * sample_rate)].float()
        return read[(singer, which)].clone()  # a pair's own copy: nothing one conversion does reaches another

    return ring_pairs(singers, clip, voice_group, most_pairs)


def ring_pairs(singers: list, clip, group, most_pairs: int) -> list:
    """Each singer sung in the voice of each other, round by round (every singer into the next one, then into the
    one after), up to ``most_pairs``: ``clip(singer, 0)`` is the take, ``clip(voice, 0)`` the voice shown and
    ``clip(voice, 1)`` the take of that voice the result is heard against; ``group(voice)`` the pair's group."""
    from helix_lm.music.listen import Pair

    pairs = []
    for offset in range(1, len(singers)):
        for i, singer in enumerate(singers):
            if len(pairs) >= most_pairs:
                return pairs
            voice = singers[(i + offset) % len(singers)]
            pairs.append(Pair(clip(singer, 0), clip(voice, 0), clip(voice, 1), f"{singer} as {voice}", group(voice)))
    return pairs


#: SoulX-Singer-Eval (Soul AI Lab, 2026): two sung segments by each of 50 singers its models were never taught, 25
#: singing in Mandarin and 25 in English. CC BY-NC 4.0, so it is listened to only when asked (--soulx-eval)
SOULX_EVAL_REPO = "Soul-AILab/SoulX-Singer-Eval-Dataset"
#: a voice whose sung pitch (its median) is under this is counted with the low voices
LOW_VOICE_HZ = 200.0


def soulx_eval_pairs(root: Path, sample_rate: int, most_pairs: int = 50, seconds: float = 10.0) -> list:
    """Conversions between the 50 singers of SoulX-Singer-Eval, fetched once (about 60 MB) into
    ``eval_sets/soulx-singer-eval``: each singer's first segment sung in the voice of another singer (shown that
    singer's first segment, heard against their second), round by round as :func:`ring_pairs` makes them. The first
    50 have every singer sung once and every voice asked for once. The set does not say who is a man or a woman, so
    a pair goes with the low voices or the high ones by the median pitch of the voice asked for (under
    LOW_VOICE_HZ is low). Its licence is CC BY-NC 4.0: it is fetched only when asked for, only listened to, and
    none of its sound goes to the Hub."""
    from huggingface_hub import snapshot_download

    from helix_lm.audio.data import read_wave
    from helix_lm.audio.singing import estimate_f0

    where = root / "eval_sets" / "soulx-singer-eval"
    snapshot_download(SOULX_EVAL_REPO, repo_type="dataset", local_dir=where, token=token(),
                      allow_patterns=["README.md", "soulx-singer-eval/audio/prompt/*.wav"])  # fmt: skip
    takes: dict[str, dict[int, Path]] = {}
    for path in sorted((where / "soulx-singer-eval" / "audio" / "prompt").glob("*.wav")):
        found = re.fullmatch(r"(EN|ZH)_SPK_(\d+)_([01])", path.stem)
        if found:
            takes.setdefault(f"{found.group(1)}_SPK_{int(found.group(2)):02d}", {})[int(found.group(3))] = path
    singers = sorted(name for name, two in takes.items() if len(two) == 2)
    if len(singers) < 2:
        return []
    read: dict = {}

    def clip(singer: str, which: int):
        if (singer, which) not in read:
            wave = read_wave(takes[singer][which], sample_rate).reshape(-1)
            read[(singer, which)] = wave[: int(seconds * sample_rate)].float()
        return read[(singer, which)].clone()

    def group(singer: str) -> str:
        f0 = estimate_f0(clip(singer, 0)[None], sample_rate, 25.0)[0]
        sung = f0[f0 > 0]
        if sung.numel() < 10:
            return ""
        return "low" if float(sung.median()) < LOW_VOICE_HZ else "high"

    return ring_pairs(singers, clip, group, most_pairs)


#: the sampler settings the end of training listens to on the weights it keeps (2.9.4), the first the default
#: (``temperature`` the low bands' start, ``top`` the top band's: inputs.band_temperature). The colder start and
#: the early finish were measured on a model taught little of the end of the flow's path (logit-normal flow
#: times); one taught all of it may sing better finishing the path, and warmer
SAMPLERS = ({"temperature": 0.5, "top": 0.9, "finish_at": 0.7}, {"temperature": 0.5, "top": 0.9, "finish_at": 1.0},
            {"temperature": 0.7, "top": 0.95, "finish_at": 1.0})  # fmt: skip
#: the strengths the end of training tries on the weights it hands on, besides the one they have (2.9.7). None
#: past 2: pressed harder than that the new voice is harsh, and nothing measured it
STRENGTHS = (1.5, 2.0)
#: how weights convert when the end of their training saved nothing else with them
PLAIN_SETTINGS = {"sampler": dict(SAMPLERS[0]), "hide_voice": True, "strength": 1.0}


def pairs_id(pairs: list) -> str:
    """A short name for exactly these conversions: who sings in whose voice, and the clips themselves. Highs
    measured on one set of conversions say nothing of another set (a machine that prepared other clips, one round
    of pairs for thirty)."""
    import hashlib

    digest = hashlib.sha1()
    for pair in pairs:
        digest.update(f"{pair.name}|{pair.group}".encode())
        for wave in (pair.source, pair.reference, pair.target):
            digest.update(f"|{wave.numel()}|{float(wave.double().abs().sum()):.4g}".encode())
    return digest.hexdigest()[:12]


def listened_with(pairs: list, judge) -> dict:
    """What the numbers of a listening depend on besides the weights: the conversions, who hears the voice, and
    the version of this program (how it converts and measures). Two listenings are held against each other only
    when this is the same; highs measured another way are measured again on the weights that hold them."""
    import helix_lm

    return {"pairs": pairs_id(pairs), "judge": judge.name, "version": helix_lm.__version__}


def listening_judge(device, codec, encoder):
    """Who hears the voice in a listening: WavLM's speaker verification
    (:meth:`helix_lm.music.listen.Judge.speaker_verification`; :class:`helix_lm.music.listen.JudgeUnavailable`
    when it cannot be loaded, which the caller says). With HELIX_LISTEN_JUDGE=encoder (a test, a machine with no
    network) a copy of ``encoder`` as it is now, named with its weights: what one copy heard is never held
    against what another heard."""
    from helix_lm.music.listen import Judge

    if os.environ.get("HELIX_LISTEN_JUDGE") != "encoder":
        return Judge.speaker_verification(device)
    import copy
    import hashlib

    still = copy.deepcopy(encoder).eval()
    digest = hashlib.sha1()
    for value in still.state_dict().values():
        digest.update(value.detach().float().cpu().numpy().tobytes())
    judge = Judge.from_encoder(codec, still)
    judge.name = f"{judge.name} ({digest.hexdigest()[:8]})"
    return judge


def shown_said(heard) -> dict:
    """``{"voice_shown": ...}`` for a listening's entry: the voice against the very clip that showed it, as
    published results measure it (:class:`helix_lm.music.listen.Heard`). It is written beside the locked
    measures and is not one of them. {} when it was not measured."""
    value = getattr(heard, "voice_shown", math.nan)
    return {"voice_shown": round(float(value), 4)} if math.isfinite(value) else {}


def lock_of(run: Path) -> dict:
    """What is said beside ``voice.pt``, the averaged weights whose highs are locked
    (:func:`helix_lm.music.listen.ratchet`): their step, the highs (``records``), what those were measured with
    (``listened``) and how the weights convert (``sampler``, ``hide_voice``, ``strength``). {} when no weights are
    locked."""
    return checkpoint_meta(run / "voice.pt") if (run / "voice.pt").exists() else {}


def superseding(path: Path, step: int) -> dict:
    """``{"supersedes": N}`` for a checkpoint about to be written at ``step`` over one that is further on (N its
    step, or the step that one superseded). A listening may hand on older weights than the ones it replaces:
    without this the push is refused as writing over a state further on (:func:`hub_ahead`), and a pull brings
    the replaced file back."""
    if not path.exists():
        return {}
    meta = checkpoint_meta(path)
    before = max(int(meta.get("step", -1)), int(meta.get("supersedes", -1)))
    return {"supersedes": before} if before > int(step) else {}


def real_voice_said(pairs: list, sample_rate: int, judge) -> tuple[dict, str]:
    """``(the numbers, a line)``: what the judge gives two real takes of each voice asked for
    (:func:`helix_lm.music.listen.real_voice`), which is what a voice score is read against."""
    from helix_lm.music.listen import real_voice

    real = real_voice(pairs, sample_rate, judge)
    apart = ", ".join(f"{group} {value:.3f}" for group, value in real.items() if group != "all")
    return real, (f"two real takes of each voice asked for score {real['all']:.3f} by this judge"
                  + (f" ({apart})" if apart else "") + ": a voice score is read against that")  # fmt: skip


def groups_said(heard) -> str:
    """The voice into each group of voices apart, for a line of the log: a mean over all hides the men's."""
    parts = []
    for group in sorted({row.get("group") for row in heard.rows if row.get("group")}):
        part = heard.of(group)
        parts.append(f"into a {group} voice {part.voice:.3f} ({len(part.rows)})")
    return ("; the voice " + ", ".join(parts)) if parts else ""


def story_said(root: Path) -> str:
    """The listenings of a run in a line: how many of the averaged weights heard while training were kept, and
    which measures fell most often among the ones that were not (what the next change to training should look
    at). Empty when there were none."""
    try:
        heard = json.loads((root / "eval" / "listen.json").read_text()).get("heard") or []
    except (OSError, ValueError):
        return ""
    during = [e for e in heard if e.get("what") == "the averaged weights" and e.get("kept") is not None]
    if not during:
        return ""
    fell: dict[str, int] = {}
    for entry in during:
        for name in entry.get("fell") or []:
            fell[name] = fell.get(name, 0) + 1
    kept = sum(bool(entry.get("kept")) for entry in during)
    idle = sum(not entry.get("kept") and not entry.get("fell") for entry in during)
    parts = [f"{count} for {name}" for name, count in sorted(fell.items(), key=lambda item: -item[1])]
    if idle:
        parts.append(f"{idle} because nothing rose")
    return (f"of {len(during)} listenings while training, {kept} were kept"
            + (f"; the others were not: {', '.join(parts)}" if parts else ""))  # fmt: skip


def note_listening(root: Path, entry: dict, lock: dict | None = None) -> None:
    """One listening added to ``eval/listen.json``, the story of a run's listenings: for each its step and hours,
    what was heard, whether the weights were kept and what fell; beside them the highs locked now and the step of
    the weights that hold them. It goes to the Hub with every push. Never raises."""
    path = root / "eval" / "listen.json"
    try:
        data = json.loads(path.read_text()) if path.exists() else {}
    except (OSError, ValueError):
        data = {}
    try:
        heard = [*(data.get("heard") or []), dict(entry, when=time.strftime("%Y-%m-%d %H:%M:%S"))][-500:]
        lock = lock or {}
        write_json(path, {"records": lock.get("records") or data.get("records") or {},
                          "locked_step": lock.get("step", data.get("locked_step")), "heard": heard}, 1)
    except Exception as error:
        log(f"!! eval/listen.json not written ({type(error).__name__}: {error_text(error)[:80]})")


def hand_on_locked(run: Path) -> bool:
    """``best.pt`` made a second name for ``voice.pt``, the weights whose highs are locked, when those were heard
    (the highs are said beside them). For an end of training that could not listen: what is handed on is then
    still the weights that hold every high, not whichever scored best on the flow. True when best.pt is those
    weights afterwards. Never raises."""
    lock_file, best_file = run / "voice.pt", run / "best.pt"
    meta = lock_of(run)
    if not meta.get("records"):
        return False
    try:
        if best_file.exists() and os.path.samefile(best_file, lock_file):
            return True
        side = {k: v for k, v in meta.items() if k != "supersedes"} | superseding(best_file, int(meta.get("step", 0)))
        keep_as(lock_file, best_file)
        write_json(best_file.with_suffix(".json"), side)
        log(f"train: voice.pt (step {meta.get('step', '?')}), the weights whose highs are locked, is handed on as "
            "best.pt")  # fmt: skip
        return True
    except OSError as error:
        log(f"!! train: voice.pt could not be handed on as best.pt ({type(error).__name__}: {error_text(error)[:80]})")
        return False


def held_said(run: Path, heard, told: dict) -> str | None:
    """Whether what was just heard holds the highs locked with voice.pt, in a line. None when nothing is locked, or
    the highs were measured another way than ``told`` (other conversions, another judge, another version)."""
    from helix_lm.music.listen import falls_said, measures, moved

    lock = lock_of(run)
    if not lock.get("records") or lock.get("listened") != told:
        return None
    now = measures(heard)
    fell, _ = moved(now, lock["records"])
    return ("every locked high is held" if not fell
            else "under the locked highs: " + falls_said(now, lock["records"], fell))  # fmt: skip


def pick_by_listening(args, root: Path, codec, device) -> None:
    """The end of training: which averaged weights are handed on as best.pt, and how they convert.

    Every candidate converts singers the model was never taught into the voices of other such singers, one draw
    each on the same noise, and is heard for the voice (over all, and into a man's and a woman's voice apart), the
    words, the consonants, the sound, the notes and how alive the tone is (:mod:`helix_lm.music.listen`). The
    candidates are voice.pt (the weights whose highs are locked: the ones handed on before this stage, or the last
    ones a listening of the stage kept), best.pt (the ones that scored best on the flow) and the ones the stage
    ended with. Weights take the place of the locked ones only when they hold every high and raise at least one
    (:func:`helix_lm.music.listen.ratchet`); with nothing locked yet (a first run) the first ones heard set the
    highs. Then the weights kept are heard with each other one of :data:`SAMPLERS`, with the singer heard hidden
    the other way, and at each other strength of :data:`STRENGTHS`: a setting is saved with them only when it is
    better by its own rule and no high falls. What is kept is voice.pt and, by a second name, best.pt, with the
    highs and the settings (the converter reads them).

    The flow score measures how well a singer is sung back in their own voice, and not whether a new voice is
    taken on: until 2.9.4 a run whose later weights took on voices better than best.pt's handed on best.pt. From
    2.9.4 one listening at the end chose between two sets of weights, by the voice; a run still handed on a model
    that was better in one measure and worse in another than the one before it. Never stops the stage: a pick
    that cannot be made is said, and the weights whose highs are locked are handed on as they are (best.pt stays
    when nothing is locked)."""
    import torch

    from helix_lm.music.conversion import converter_from_state, use_settings
    from helix_lm.music.listen import (
        contends,
        falls_said,
        hear,
        highs,
        keeps_more_of_the_song,
        measures,
        moved,
        ratchet,
        said,
        sounds_better,
    )

    run = root / "runs" / args.size
    best_file, latest_file, lock_file = run / "best.pt", run / "latest.pt", run / "voice.pt"
    contender_file = run / "contender.pt"
    try:
        if not best_file.exists() and not lock_file.exists():
            return
        # every held-out singer into every other (2.9.6); one round of them when under an hour is left
        pairs = listening_pairs(root, args.sample_rate, most_pairs=30 if session().left_hours() > 1.0 else 6)
        if not pairs:
            log("train: no pick by listening (fewer than two held-out singers with two clips each)")
            hand_on_locked(run)
            return
        judge = told = None

        def listen(name: str, source, settings: dict, how: str = ""):
            """``(what was heard, the averaged weights)`` of ``source`` (a checkpoint's file, or averaged weights
            already read) converting the way ``settings`` say; (None, None) when there are no averaged weights."""
            nonlocal judge, told
            # a file is read on the CPU: latest.pt holds the optimizer's moments too, and the card still holds the
            # training's model, optimizer and averaged copies; the converter moves only the averaged weights there
            state = source if isinstance(source, dict) else load_checkpoint(source, torch.device("cpu"), name)
            if state is None or not (state.get("ema_model") or state.get("averaged")):
                log(f"train: {name} is not listened to (it holds no averaged weights)")
                return None, None
            # every setting is given: never the ones an earlier pick saved with the weights
            converter = use_settings(converter_from_state(state, codec, device), **settings)
            converter.candidates = 1  # one draw each, on the same noise for every candidate (hear seeds it)
            if judge is None:
                # WavLM hears the voice, or nothing is picked (JudgeUnavailable is said below). Until 2.9.7 the
                # model's own speaker encoder stood in without a word: the second B300 run's pick was made by it.
                # HELIX_LISTEN_JUDGE=encoder asks for that encoder by name: the first candidate's, for all of them
                judge = listening_judge(device, codec, converter.speaker_encoder)
                told = listened_with(pairs, judge)
                if os.environ.get("HELIX_LISTEN_JUDGE") == "encoder":
                    log(f"train: HELIX_LISTEN_JUDGE=encoder: the voice is heard by {judge.name}, not by WavLM")
            heard = hear(converter, pairs, args.sample_rate, judge)
            converter = None
            if device.type == "cuda":
                torch.cuda.empty_cache()
            log(f"train: listened to {name}{how} (step {state.get('step', '?')}) on {len(pairs)} conversions between "
                f"held-out singers: {heard.said()}{groups_said(heard)}")  # fmt: skip
            reader = state.get("ema_reader") or state.get("reader")
            return heard, {
                "model": state.get("ema_model") or state["model"],
                "speaker": state.get("ema_speaker") or state["speaker"],
                **({"reader": reader} if reader else {}),
                "averaged": True, "step": int(state.get("step", 0)), "config": state["config"],
                "hours": float(state.get("hours", 0.0)), "picked": "listening",
                **({"units_id": state["units_id"]} if state.get("units_id") else {}),
                **({"release": state["release"]} if state.get("release") else {}), "recipe": 4,
            }  # fmt: skip

        def whole(heard) -> dict:
            return {k: v for k, v in vars(heard).items() if k != "rows"} | {"margin": heard.margin}

        def noted(name: str, heard, **what) -> None:
            """One listening of the pick, written to eval/listen.json and kept for eval/pick.json."""
            entry = {"what": name, "heard": measures(heard), **shown_said(heard), **what}
            verdict["listenings"].append(entry)
            note_listening(root, {"hours": float(checkpoint_meta(latest_file).get("hours", 0.0)), **entry},
                           {"records": records, "step": holder["step"] if holder else None})  # fmt: skip

        verdict: dict = {"listenings": []}
        settings = {**PLAIN_SETTINGS, "sampler": dict(PLAIN_SETTINGS["sampler"])}
        records: dict = {}
        now = holder = None  # what the weights kept were heard as, and the weights
        turned = None  # the best weights turned away here: (name, measures, weights, how they converted)
        heard_steps: set = set()
        lock = lock_of(run)
        if lock:  # the weights whose highs are locked, heard here and now: the others are held against them
            settings.update({k: lock[k] for k in ("sampler", "hide_voice", "strength") if lock.get(k) is not None})
            now, holder = listen("voice.pt", lock_file, settings)
            if now is not None:
                heard_steps.add(holder["step"])
                records = measures(now)
                if lock.get("records") and lock.get("listened") == told:
                    fell, _ = moved(records, lock["records"])
                    if fell:  # the same weights, conversions, judge and version, and another number: said
                        log("!! train: voice.pt scores under the highs locked with it ("
                            + falls_said(records, lock["records"], fell) + "), on the same conversions: the highs "
                            "are what it scores here")  # fmt: skip
                        verdict["rebased"] = fell
                    else:
                        records = dict(lock["records"])
                elif lock.get("records"):
                    log("train: the highs locked with voice.pt were measured another way (other conversions, another "
                        "judge or another version of this program): they are what it scores here")  # fmt: skip
                noted("voice.pt", now, step=holder["step"], kept=True)
                verdict.update(kept="locked", locked=whole(now))
        for key, name, path in (("best", "best.pt", best_file), ("last", "the last averaged weights", latest_file)):
            if not path.exists() or int(checkpoint_meta(path).get("step", 0)) in heard_steps:
                continue
            heard, weights = listen(name, path, settings)
            if heard is None:
                continue
            heard_steps.add(weights["step"])
            verdict[key] = whole(heard)
            if not records:  # nothing was locked: a first run. The first weights heard set the highs
                records, now, holder = measures(heard), heard, weights
                noted(name, heard, step=weights["step"], kept=True)
                verdict["kept"] = key
                continue
            kept, after, fell, rose = ratchet(heard, records)
            noted(name, heard, step=weights["step"], kept=kept, fell=fell, rose=rose)
            if kept:
                log(f"train: {name} (step {weights['step']}) holds every high and raises {', '.join(rose)}: these "
                    f"are the weights handed on, not the ones of step {holder['step']}")  # fmt: skip
                records, now, holder = after, heard, weights
                verdict["kept"] = key
            else:
                why = falls_said(measures(heard), records, fell) if fell else "nothing rose over its high"
                log(f"train: {name} (step {weights['step']}) is not kept ({why}); the weights of step "
                    f"{holder['step']} stay")  # fmt: skip
                heard_as = measures(heard)
                if contends(heard_as, records) and (turned is None or heard_as["margin"] > turned[1]["margin"]):
                    turned = (name, heard_as, weights, {**settings, "sampler": dict(settings["sampler"])})
            weights = None
        if now is None:
            log("train: no pick by listening (no averaged weights could be heard); best.pt stays")
            return

        def try_setting(change: dict, how: str, rule) -> None:
            """The weights kept heard with ``change``: saved with them when ``rule`` (given what was heard, what
            the weights were heard as before, and the measures that rose) says it is better and no high falls."""
            nonlocal now, records
            heard, _ = listen("the weights kept", holder, {**settings, **change}, f" ({how})")
            if heard is None:
                return
            fell, rose = moved(measures(heard), records)
            good = bool(rule(heard, now, rose))
            taken = good and not fell
            noted(f"the weights kept, {how}", heard, kept=taken, fell=fell, rose=rose)
            if change.get("hide_voice") is False:
                verdict["not_hidden"] = whole(heard)
            if taken:
                settings.update(change)
                now, records = heard, highs(records, measures(heard))
                log(f"train: {how} is better and no high falls: the weights kept convert that way")
            elif good:
                log(f"train: {how} is better by its own rule and is not taken: "
                    + falls_said(measures(heard), records, fell))  # fmt: skip

        # the sampler for the weights kept: one that sounds clearly better (clearer, or fewer notes lost) and is
        # worse in nothing (2.9.4)
        for sampler in SAMPLERS:
            if sampler != settings["sampler"]:
                how = (f"temperature {sampler['temperature']:g}, top {sampler['top']:g}, finish "
                       f"{sampler['finish_at']:g}")  # fmt: skip
                try_setting({"sampler": dict(sampler)}, how, lambda heard, before, rose: sounds_better(heard, before))
        # the singer heard hidden or not (2.9.6). Hiding takes on the new voice better and, pushed too far, blurs
        # fast consonants and the words with them: it is left out only when the words or the consonants come
        # through clearly better without it, and put back only when the voice comes through better with it
        if settings["hide_voice"]:
            try_setting({"hide_voice": False}, "the singer heard not hidden",
                        lambda heard, before, rose: keeps_more_of_the_song(heard, before))  # fmt: skip
        else:
            try_setting({"hide_voice": True}, "the singer heard hidden",
                        lambda heard, before, rose: "voice" in rose or "margin" in rose)  # fmt: skip
        # how hard the new voice is pressed on (2.9.7): on two conversions strength 2 was heard as the voice asked
        # for a little better (0.76 against 0.74). A strength is kept only when the voice rises and no high falls
        for strength in (1.0, *STRENGTHS):
            if strength != settings["strength"]:
                try_setting({"strength": strength}, f"strength {strength:g}",
                            lambda heard, before, rose: "voice" in rose or "margin" in rose)  # fmt: skip
        # the contender (2.9.8): the best weights the lock turned away, here or while training, that still take on
        # the voice clearly better than the ones handed on. Kept beside them, never handed on by itself
        rival = None  # (name, measures, step)
        meta = checkpoint_meta(contender_file) if contender_file.exists() else {}
        if meta:
            there = meta.get("heard") if meta.get("listened") == told else None
            if not isinstance(there, dict):  # heard another way while training: heard here, as it converts
                how = {**settings, **{k: meta[k] for k in ("sampler", "hide_voice", "strength")
                                      if meta.get(k) is not None}}  # fmt: skip
                again, _ = listen("contender.pt", contender_file, how)
                there = measures(again) if again is not None else None
            if isinstance(there, dict) and contends(there, records):
                rival = ("contender.pt", there, int(meta.get("step", -1)))
        if turned is not None and contends(turned[1], records) and (rival is None
                                                                    or turned[1]["margin"] > rival[1]["margin"]):
            name, heard_as, weights, how = turned
            kept_as = {**weights, **how, "picked": "contender", "heard": heard_as,
                       "fell": moved(heard_as, records)[0], "listened": told,
                       "against": {"step": holder["step"], "records": records},
                       **superseding(contender_file, weights["step"])}  # fmt: skip
            save_checkpoint(kept_as, contender_file, backup=False)
            kept_as = None
            rival = (name, heard_as, weights["step"])
        turned = None
        if rival is not None:
            fell, _ = moved(rival[1], records)
            verdict["contender"] = {"step": rival[2], "from": rival[0], "heard": rival[1], "fell": fell}
            side = {**checkpoint_meta(contender_file), "contends": True, "fell": fell,
                    "against": {"step": holder["step"], "records": records}}  # fmt: skip
            write_json(contender_file.with_suffix(".json"), side)
            log(f"train: contender.pt is step {rival[2]}: {said('margin', rival[1]['margin'])} (the weights handed "
                f"on {said('margin', records['margin'])}), {said('voice', rival[1]['voice'])}; under the locked highs "
                f"in {falls_said(rival[1], records, fell) if fell else 'nothing'}. It is kept beside best.pt and "
                "is not handed on: it is there to choose when the voice matters more than what it gives "
                "up")  # fmt: skip
        else:
            verdict["contender"] = None
            if meta:  # weights kept as the contender before, and the ones handed on have passed them
                write_json(contender_file.with_suffix(".json"), {**meta, "contends": False})
                log(f"train: contender.pt (step {meta.get('step', '?')}) no longer takes on the voice clearly "
                    "better than the weights handed on")  # fmt: skip
        # what is kept: voice.pt and, by a second name, best.pt, with the highs and how the weights convert
        save_checkpoint({**holder, **settings, "records": records, "heard": measures(now), "listened": told,
                         **superseding(lock_file, holder["step"])}, lock_file, backup=False)  # fmt: skip
        side = {k: v for k, v in checkpoint_meta(lock_file).items() if k != "supersedes"}
        side.update(superseding(best_file, holder["step"]))
        keep_as(lock_file, best_file)
        write_json(best_file.with_suffix(".json"), side)
        sampler = settings["sampler"]
        log(f"train: best.pt is step {holder['step']}: "
            + ", ".join(said(name, value) for name, value in measures(now).items())
            + f". It sings with temperature {sampler['temperature']:g} ({sampler['top']:g} in the top band), "
            f"finishes the flow at {sampler['finish_at']:g}, "
            + ("hides" if settings["hide_voice"] else "does not hide")
            + f" the singer heard and presses the voice at strength {settings['strength']:g} (saved with it: the "
            "converter reads it). These are the highs the next weights must hold")  # fmt: skip
        story = story_said(root)
        if story:
            log(f"train: {story}")
        verdict.update(judge=judge.name, pairs=len(pairs), step=holder["step"], records=records, **settings)
        write_json(root / "eval" / "pick.json", verdict, indent=1)
    except Exception as error:
        if getattr(args, "every_lesson", False):  # the rehearsal shows it
            raise
        log(f"!! train: the pick by listening failed ({type(error).__name__}: {error_text(error)[:120]})")
        if not hand_on_locked(run):
            log("train: best.pt stays as it is (no weights with locked highs to hand on)")


class _TeacherConverter:
    """SoulX-Singer-SVC as :func:`helix_lm.music.listen.hear` calls a converter: the melody moved by the same
    whole octaves as TriStream's, and the words read by this run's codec, so the two are heard alike."""

    def __init__(self, teacher, codec) -> None:
        self.teacher, self.codec = teacher, codec

    def embed(self, reference, sample_rate):
        return None  # the teacher hears the voice from the clip itself

    def convert(self, source, f0, speaker, sample_rate, reference=None):
        import torch

        from helix_lm.audio.singing import estimate_f0
        from helix_lm.audio.teacher import sinc_resample
        from helix_lm.music.distill import teacher_pitch
        from helix_lm.music.key import plan_for_reference

        source, reference = source.reshape(-1).float().cpu(), reference.reshape(-1).float().cpu()
        plan = plan_for_reference(estimate_f0(source[None], sample_rate, 25.0)[0],
                                  estimate_f0(reference[None], sample_rate, 25.0)[0], "octave", "sung")  # fmt: skip
        rate, hop = int(self.teacher.config.sample_rate), int(self.teacher.config.hop)
        params = getattr(self.teacher, "parameters", None)
        device = next(params()).device if callable(params) else torch.device("cpu")
        take = sinc_resample(source[None], sample_rate, rate).to(device)
        voice = sinc_resample(reference[None], sample_rate, rate)[:, : int(25 * rate)].to(device)  # under 30 s
        shift = int(round(float(plan["semitones"])))
        pitch = (teacher_pitch(take, rate, hop), teacher_pitch(voice, rate, hop))
        for half in ((None, False) if device.type == "cuda" else (None,)):  # full precision when half fails
            made, _ = self.teacher.convert(take, voice, *pitch, shift=shift, half=half)
            if bool(torch.isfinite(made).all()):
                break
        made = sinc_resample(made.float().cpu(), rate, sample_rate)[0, : source.shape[-1]]
        return made, "SoulX-Singer-SVC"


def head_to_head(args, root: Path, device, most_pairs: int = 30) -> dict:
    """This run's model against a published one, SoulX-Singer-SVC (Soul AI Lab, Apache-2.0; the teacher of the
    conversion lessons), on the same conversions between singers neither was taught: VocalSet's held-out singers,
    and with ``--soulx-eval`` the 50 of SoulX-Singer-Eval too. Each converter converts each pair once, on the same
    noise, and both are heard by the same judges (:func:`helix_lm.music.listen.hear`): the voice, the sound, the
    notes, the tone, the words and the consonants, over all and for each group of voices apart (men's and women's
    in VocalSet, low and high in SoulX-Singer-Eval). The numbers go to ``eval/head_to_head.json`` (and
    ``eval/head_to_head_soulx_eval.json``). The results are also laid out for a blind listen, in ``eval/blind``
    (and ``eval/blind_soulx_eval``, which stays on this machine): for each pair the take, the voice asked for, and
    the two results as A and B in an order drawn for that pair, the key in ``key.json``.

    Numbers on a handful of singers say whether the model holds up against a published converter on voices it
    never heard; a claim past that needs more singers and people listening. Returns what was heard for each set of
    singers (empty when nothing could be run: no held-out singers, no model); an error (the teacher could not be
    fetched) is the caller's to say."""
    import torch

    from helix_lm.music.conversion import load_converter
    from helix_lm.music.listen import Judge, hear

    suites = [("held-out singers", "head_to_head", "blind", listening_pairs(root, args.sample_rate,
                                                                            most_pairs=most_pairs))]  # fmt: skip
    if getattr(args, "soulx_eval", False):
        try:
            suites.append(("SoulX-Singer-Eval", "head_to_head_soulx_eval", "blind_soulx_eval",
                           soulx_eval_pairs(root, args.sample_rate)))  # fmt: skip
        except Exception as error:
            log(f"[head-to-head] SoulX-Singer-Eval not fetched ({type(error).__name__}: {error_text(error)[:120]}); "
                "the held-out singers only")  # fmt: skip
    suites = [suite for suite in suites if suite[3]]
    if not suites:
        log("[head-to-head] not run: fewer than two held-out singers with two clips each")
        return {}
    converter = load_converter(root, args.size, device)
    if converter.model is None:
        log("[head-to-head] not run: no model to compare")
        return {}
    converter.candidates = 1  # one draw each, as the published converter makes
    # WavLM hears both, or nothing is compared (JudgeUnavailable is the caller's to say); the model's own encoder
    # only when asked for by name. Until 2.9.7 it stood in without a word, on another scale (0.36 for 0.74)
    if os.environ.get("HELIX_LISTEN_JUDGE") == "encoder":
        judge = Judge.from_encoder(converter.codec, converter.speaker_encoder)
        log(f"[head-to-head] HELIX_LISTEN_JUDGE=encoder: the voice is heard by {judge.name}, not by WavLM")
    else:
        judge = Judge.speaker_verification(device)
    codec = converter.codec
    made = {name: ([], []) for name, *_ in suites}
    ours = {name: hear(converter, pairs, args.sample_rate, judge, keep=made[name][0]) for name, _, _, pairs in suites}
    converter = None
    # the contender (2.9.8), when the end of training kept one: the same conversions, heard the same way, so that
    # whoever chooses between it and best.pt sees both against the published converter
    rival: dict = {}
    rival_file = root / "runs" / args.size / "contender.pt"
    if rival_file.exists() and checkpoint_meta(rival_file).get("contends", True):
        try:
            from helix_lm.music.conversion import converter_from_state

            state = load_checkpoint(rival_file, torch.device("cpu"), "contender.pt")
            other = converter_from_state(state, codec, device)
            other.candidates = 1
            rival = {name: hear(other, pairs, args.sample_rate, judge) for name, _, _, pairs in suites}
            state = other = None
        except Exception as error:
            rival = {}
            log(f"!! [head-to-head] contender.pt could not be heard ({type(error).__name__}: "
                f"{error_text(error)[:120]}); best.pt and the published converter are compared without "
                "it")  # fmt: skip
        if device.type == "cuda":
            torch.cuda.empty_cache()
    # what the judge gives two real takes of each voice asked for: both converters' voice scores are read
    # against it (2.9.7; the owner's bar is 0.90, and nothing said how near that two takes of one singer come)
    real = {}
    for name, _, _, pairs in suites:
        real[name], line = real_voice_said(pairs, args.sample_rate, judge)
        log(f"[head-to-head] {name}: {line}")
    # the same conversions the end of training locked, by the same judge: the highs hold here too, or it is said
    if suites[0][0] == "held-out singers":
        held = held_said(root / "runs" / args.size, ours["held-out singers"], listened_with(suites[0][3], judge))
        if held:
            log(("!! " if held.startswith("under") else "") + f"[head-to-head] {held}")
    if device.type == "cuda":
        torch.cuda.empty_cache()
    teacher = _TeacherConverter(new_teacher(device), codec)
    theirs = {name: hear(teacher, pairs, args.sample_rate, judge, keep=made[name][1]) for name, _, _, pairs in suites}
    teacher = None
    if device.type == "cuda":
        torch.cuda.empty_cache()
    results = {}
    for name, file, folder, pairs in suites:
        results[name] = heard_side_by_side(args, root, name, file, folder, pairs, ours[name], theirs[name],
                                           *made[name], judge.name, real[name], rival.get(name))  # fmt: skip
    return results


def heard_side_by_side(args, root: Path, name: str, file: str, folder: str, pairs: list, ours, theirs, ours_made: list,
                       theirs_made: list, judge: str, real_takes: dict | None = None,
                       contender=None) -> dict:  # fmt: skip
    """One set of singers of :func:`head_to_head`: the numbers to ``eval/<file>.json``, the blind listen to
    ``eval/<folder>``, and both said. ``contender``: what contender.pt was heard as on the same conversions, when
    there is one (its numbers and a line; the blind listen stays between best.pt and the published converter)."""
    import random

    from helix_lm.audio.data import write_wave

    groups = sorted({pair.group for pair in pairs if pair.group})

    def means(heard) -> dict:
        return {k: v for k, v in vars(heard).items() if k != "rows"} | {"margin": heard.margin,
                                                                          "pairs": len(heard.rows)}  # fmt: skip

    def summed(heard) -> dict:
        parts = {group: heard.of(group) for group in groups}
        return means(heard) | {group: means(part) for group, part in parts.items() if part.rows}

    from helix_lm.music.listen import against, against_said

    # each measure held to the owner's bar for a release: 1.01 times the published converter's, or better (2.9.8)
    bar = against(ours, theirs, HEAD_TO_HEAD_BAR)
    result = {"singers": name, "judge": judge, "pairs": [p.name for p in pairs], "tristream": summed(ours),
              "soulx_singer_svc": summed(theirs), "real_takes": real_takes or {}, "bar": bar,
              **({"contender": summed(contender)} if contender is not None else {}),
              "rows": {"tristream": ours.rows, "soulx_singer_svc": theirs.rows,
                       **({"contender": contender.rows} if contender is not None else {})}}  # fmt: skip
    write_json(root / "eval" / f"{file}.json", result, indent=1)
    blind = root / "eval" / folder
    shutil.rmtree(blind, ignore_errors=True)
    blind.mkdir(parents=True, exist_ok=True)
    draw, key = random.SystemRandom(), {}
    for i, (pair, a, b) in enumerate(zip(pairs, ours_made, theirs_made, strict=True), start=1):
        first = draw.random() < 0.5  # which side TriStream is on: drawn for each pair, kept only in the key
        key[f"{i:02d}"] = {"A": "tristream" if first else "soulx-singer-svc",
                           "B": "soulx-singer-svc" if first else "tristream", "pair": pair.name, "group": pair.group}
        write_wave(blind / f"{i:02d}_take.wav", pair.source, args.sample_rate)
        write_wave(blind / f"{i:02d}_voice.wav", pair.reference, args.sample_rate)
        write_wave(blind / f"{i:02d}_A.wav", a if first else b, args.sample_rate)
        write_wave(blind / f"{i:02d}_B.wav", b if first else a, args.sample_rate)
    write_json(blind / "key.json", key, indent=1)
    (blind / "README.txt").write_text(
        "Each number is one conversion: NN_take.wav was sung in the voice of NN_voice.wav by two converters, and\n"
        "NN_A.wav and NN_B.wav are their results, in an order drawn for each number. For each, say which keeps the\n"
        "take better and which sounds more like the voice, then open key.json to see which converter was which.\n")
    sides = [("TriStream", ours), ("SoulX-Singer-SVC", theirs)]
    if contender is not None:
        sides.insert(1, ("TriStream's contender.pt (not handed on)", contender))
    for side, heard in sides:
        log(f"[head-to-head] {side} on {len(pairs)} conversions between {name}: {heard.said()}")
        for group in groups:
            part = heard.of(group)
            if part.rows:
                log(f"[head-to-head]   into a {group} voice ({len(part.rows)}): {part.said()}")
    log(f"[head-to-head] TriStream against SoulX-Singer-SVC on {name}: {against_said(bar)}")
    if contender is not None:
        log("[head-to-head] the contender against SoulX-Singer-SVC: "
            + against_said(against(contender, theirs, HEAD_TO_HEAD_BAR)))  # fmt: skip
    log(f"[head-to-head] eval/{file}.json; the {len(pairs)} pairs for a blind listen in eval/{folder}")
    return result


#: what the head-to-head holds each measure to: this many times the published converter's, or better
HEAD_TO_HEAD_BAR = 1.01


# ------------------------------------------------------------------------------------------- eval --
def stage_eval(args) -> None:
    """The singing model on held-out clips, as conversion uses it (the fail-safe loop and all), then the
    benchmark suite. Within --eval-hours: the clips stop at half of them and the benchmark at the end, since a
    rented machine has no session end to stop it. One clip that fails is said and left out (until 2.9.2 it
    started the stage again from its first clip, three times, and the push stage never came)."""
    import torch

    from helix_lm.audio import SpeakerEncoder
    from helix_lm.audio.data import read_wave
    from helix_lm.audio.speaker import speaker_similarity
    from helix_lm.music.artifacts import consonant_sharpness
    from helix_lm.music.conversion import load_reader, model_file
    from helix_lm.music.distill import kind_of
    from helix_lm.music.failsafe import synthesize_with_gates
    from helix_lm.music.inputs import at_level, clip_inputs, gates_for, hop_of, level_of, prompt_inputs
    from helix_lm.music.register import register_break_report
    from helix_lm.music.regularize import ClipTags
    from helix_lm.music.seams import runs
    from helix_lm.music.tristream import TriStreamConfig, TriStreamForSinging

    root = Path(args.root)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    began = time.monotonic()
    hours = float(getattr(args, "eval_hours", 1.0) or 1.0)
    codec = load_codec(root, device)
    ckpt = model_file(root, args.size)  # best.pt when training kept one, else latest.pt
    if codec is None or ckpt is None:
        log("!! nothing to evaluate yet")
        return
    refiner = load_refiner(root, device) if getattr(codec, "backend", "own") == "own" else None
    try:
        state = torch.load(ckpt, map_location=device)
    except Exception as error:  # best.pt has no backup: the averaged weights in latest.pt are evaluated instead
        if ckpt.name == "latest.pt":
            raise
        log(f"!! eval: {ckpt.name} does not load ({type(error).__name__}); the averaged weights of latest.pt instead")
        ckpt = root / "runs" / args.size / "latest.pt"
        state = load_checkpoint(ckpt, device, "singing model")
        if state is None:
            raise
    if getattr(codec, "backend", "own") == "pretrained" and state.get("units_id"):
        from helix_lm.audio.pretrained import units_id

        if state["units_id"] != units_id(codec.units):
            raise RuntimeError(f"eval: {ckpt.name} learned on the content units {state['units_id']} and codec.pt "
                               "holds others: the codec it learned with is pulled from the Hub before the next "
                               "try")  # fmt: skip
    config = TriStreamConfig.saved(state["config"])
    model = TriStreamForSinging(config).to(device).eval()
    model_weights, speaker_weights = trained_weights(state)
    model.load_state_dict(model_weights)
    speaker_encoder = SpeakerEncoder(frame_dim=codec.config.dim, embedding_dim=config.speaker_dim).to(device).eval()
    speaker_encoder.load_state_dict(speaker_weights)
    load_reader(codec, state)
    averaged = state.get("ema_model") or state.get("averaged")
    log(f"eval: {ckpt.name} (step {state.get('step', '?')}), "
        + ("the averaged weights" if averaged else "the weights of the last step"))  # fmt: skip
    state = None
    records = prepared_records(root)
    tags = [ClipTags(**r["tags"]) for r in records]
    split = singer_split(tags)
    paired = list(zip(records, tags, strict=True))
    sung = [(r, t) for r, t in paired if t.domain != "speech"] or paired
    pool = [(r, t) for r, t in sung if split[t.singer] == "validation"]
    if not pool and sung:
        log("no validation singers yet (too few singers for the split): evaluating on training clips, optimistic")
        pool = sung
    # the clips in turn from every kind of singing and every singer: the first fifty in the order of the files
    # were one singer's arpeggios, and a slip on belting or on a fast run never reached the numbers
    held_tagged = spread_over(pool, lambda rt: (kind_of(rt[1].technique), rt[1].singer), args.eval_clips)
    held = [r for r, _ in held_tagged]
    kinds = [kind_of(t.technique) for _, t in held_tagged]
    results = {
        "f0_rmse_cents": [], "f0_gross": [], "speaker_similarity": [], "glitch_rate": [], "buzz_db": [],
        "hnr_db": [], "sync_lag_ms": [], "robotic": [], "register_pops_per_minute": [], "rounds": [], "fallbacks": [],
        "onsets": [], "passed": [],
        # the model's own singing, before the loop mended it or put something else in its place
        "own_passed": [], "own_f0_rmse_cents": [], "own_f0_gross": [], "own_f0_missing": [], "own_onsets": [],
        "handed_back": [], "stood_in": [],
    }  # fmt: skip
    gates = gates_for(config, min_similarity=None)
    prompt_seconds = float(getattr(config, "prompt_seconds", 0.0) or 0.0)
    hop, level = hop_of(codec, args.sample_rate), level_of(config)
    by_singer: dict[str, list[dict]] = {}
    for record, tag in sung:
        by_singer.setdefault(tag.singer, []).append(record)

    def one_clip(r: dict) -> dict:
        """Everything measured on one clip: ``{metric: value}``; None for what could not be measured on it."""
        stem = Path(r["path"]).stem
        wave = read_wave(Path(r["dir"]) / f"{stem}.vocal.wav", args.sample_rate)[: int(10 * args.sample_rate)]
        wave = wave.to(device)
        wave = wave[: max(hop, wave.shape[-1] // hop * hop)]
        if level > 0:  # at the level the model was taught at
            wave = at_level(wave, 0.7 * level)[0]
        with torch.no_grad():
            made = clip_inputs(codec, config, wave[None], args.sample_rate)  # the same code conversion uses
            frames, f0 = made["frames"], made["f0"]
            batch = {
                "source": made["source"],
                "noise": made["noise"],
                "frames": frames,
                "phonemes": torch.full((1, 1), -1, dtype=torch.long, device=device),
                "speaker": speaker_encoder(frames),
                "semantic": made["semantic"],
                "quality": torch.ones(1, device=device),
            }
            mates = [m for m in by_singer.get(r["tags"].get("singer", ""), []) if m is not r]
            if mates and prompt_seconds > 0:  # the voice shown from another take of the singer, as in use
                other = mates[len(results["passed"]) % len(mates)]
                shown = read_wave(Path(other["dir"]) / f"{Path(other['path']).stem}.vocal.wav", args.sample_rate)
                shown = shown[: int(prompt_seconds * args.sample_rate) // hop * hop].to(device)
                if shown.numel() >= args.sample_rate // 2:
                    if level > 0:
                        shown = at_level(shown, 0.7 * level)[0]
                    lead = prompt_inputs(codec, config, shown[None], args.sample_rate)
                    batch.update(speaker=speaker_encoder(lead["prompt_frames"]), **lead)
            audio, report = synthesize_with_gates(
                model, codec, batch, args.sample_rate, f0[0], refiner=refiner, source_wave=wave, gates=gates
            )
            audio = audio.cpu()
        final = report.final
        row = {
            "f0_rmse_cents": final["f0_rmse_cents"],  # over the frames within 300 cents of the pitch
            "f0_gross": final.get("f0_gross", 0.0),  # and the share of frames further off than that
        }
        with torch.no_grad():
            sim = speaker_similarity(speaker_encoder(codec.listen(audio[None].to(device))), speaker_encoder(frames))
        row["speaker_similarity"] = float(sim)
        # events, not samples: the detectors name every sample of a dropout, and one 15 ms hole read as 40 a second
        glitches, seconds = final["glitches"], max(audio.shape[-1] / args.sample_rate, 1e-6)
        events = (len(runs(glitches["clicks"], max(1, int(0.002 * args.sample_rate))))
                  + len(runs(glitches["dropouts"], max(1, int(0.005 * args.sample_rate)))))  # fmt: skip
        row["glitch_rate"] = events / seconds
        # what could not be measured on a clip (no held note, too few onsets) is left out of the means, not 0
        buzz, coherence, sync = final.get("buzz", {}), final.get("coherence", {}), final.get("sync", {})
        row["buzz_db"] = buzz.get("buzz_db") if buzz.get("measured", True) else None
        row["hnr_db"] = coherence.get("hnr_db") if coherence.get("voiced_frames", 4) >= 4 else None
        row["sync_lag_ms"] = abs(sync["lag_ms"]) if sync.get("reliable") and "lag_ms" in sync else None
        row["robotic"] = final.get("robotic", {}).get("score")
        top = float(r["tags"].get("f0_high", 0.0)) * 0.85  # the clip's own upper register
        if top > 0:
            pops = register_break_report(audio, f0[0].cpu(), args.sample_rate, top, config.frame_rate)
            row["register_pops_per_minute"] = pops["pops_per_minute"]
        row["rounds"] = len(report.rounds)
        row["fallbacks"] = float(any("sketch" in a or "transplant" in a for a in report.applied))
        try:  # how much of the take's onsets (consonants, re-articulated notes) the output keeps: 1 is all
            kept = float(consonant_sharpness(audio.float(), wave.float().cpu(), args.sample_rate)["ratio"])
        except Exception:  # a take with no onsets to compare
            kept = 1.0
        row["onsets"] = kept
        row["passed"] = float(report.ok)
        # What the loop hands over always passes: when the model's singing fails its gates, the take itself is
        # handed back, and the numbers above are then the take's own (pitch 0 cents, voice 1.0). So the model
        # is also scored on what it sang in its last try, and on how often it passed by itself
        own = report.rounds[-1] if report.rounds else {}
        row["own_passed"] = float(any(r.get("ok") for r in report.rounds))
        row["own_f0_rmse_cents"] = float(own.get("f0_rmse_cents", 0.0))
        row["own_f0_gross"] = float(own.get("f0_gross", 0.0))
        row["own_f0_missing"] = float(own.get("f0_missing", 0.0))
        row["own_onsets"] = float(own["onsets"]) if own.get("onsets") is not None else kept
        row["handed_back"] = float(final.get("fallback") == "source")
        # the sketch rung passes by construction (its harmonics are the melody asked for): not the model's either
        row["stood_in"] = float(final.get("fallback") == "source" or any("sketch" in step for step in report.applied))
        return row

    scored_kinds, failed_clips, cut_short = [], 0, False
    for r, kind in zip(held, kinds, strict=True):
        if STOP.is_set():  # answered between two clips, not after the last of them and the benchmark
            raise KeyboardInterrupt("eval: stopped as asked; it runs again at the next start")
        if time.monotonic() - began > 0.5 * hours * 3600 and results["passed"]:
            log(f"eval: half of the {hours:g} h for the evaluation is gone; {len(results['passed'])} clips scored")
            cut_short = True
            break
        try:
            row = one_clip(r)
        except Exception as error:  # one clip that cannot be read or converted is said, and the others go on
            if device.type == "cuda":
                with contextlib.suppress(Exception):
                    torch.cuda.empty_cache()
            failed_clips += 1
            log(f"!! eval: {Path(r['path']).name} failed ({type(error).__name__}: {error_text(error)[:120]}); "
                "left out")  # fmt: skip
            if failed_clips >= max(5, len(held) // 2):
                raise RuntimeError(f"eval: {failed_clips} of {len(held)} clips failed; the evaluation is not "
                                   "trusted") from error  # fmt: skip
            continue
        for name, value in row.items():
            results[name].append(value)
        scored_kinds.append(kind)
    kinds = scored_kinds
    if not results["passed"]:
        raise RuntimeError("eval: not one clip could be scored")

    def mean(values: list):
        measured = [float(v) for v in values if v is not None and math.isfinite(float(v))]
        return sum(measured) / len(measured) if measured else None

    summary = {"clips": len(results["passed"]), "failed_clips": failed_clips, "cut_short": cut_short}
    summary.update({k: mean(v) for k, v in results.items()})
    # the hard kinds apart: a mean over all clips hides the few that are belted, trilled or fast
    by_kind = {}
    for kind in dict.fromkeys(kinds):
        rows = [i for i, name in enumerate(kinds) if name == kind]
        by_kind[kind] = {"clips": len(rows)}
        for name in ("own_passed", "own_f0_rmse_cents", "own_f0_gross", "own_f0_missing", "own_onsets",
                     "handed_back", "stood_in"):  # fmt: skip
            by_kind[kind][name] = sum(results[name][i] for i in rows) / len(rows)
    summary["by_kind"] = by_kind
    for where, picked in ((summary, range(len(kinds))), *((by_kind[k], [i for i, n in enumerate(kinds) if n == k])
                                                         for k in by_kind)):  # fmt: skip
        share = [(1 - results["own_f0_gross"][i]) * (1 - results["own_f0_missing"][i]) for i in picked]
        where["own_f0_rmse_cents"] = (sum(w * results["own_f0_rmse_cents"][i]
                                          for w, i in zip(share, picked, strict=True))
                                      / sum(share)) if sum(share) > 0 else float("nan")  # fmt: skip
    (root / "eval").mkdir(parents=True, exist_ok=True)
    write_json(root / "eval" / "summary.json", summary, indent=1)
    log("eval:", {name: value for name, value in summary.items() if name != "by_kind"})
    if summary.get("stood_in"):
        log(f"eval: for {summary['stood_in']:.0%} of the clips the model's singing failed its gates and what passed "
            f"was not its own (the take handed back unchanged on {summary['handed_back']:.0%}, the source-filter "
            "sketch on the melody asked for on the rest); the pitch, voice and glitch numbers above are then not "
            "the model's. What the model sang itself:")  # fmt: skip
    for kind, row in by_kind.items():
        # no frame of the model's own singing near the melody: there is no pitch error to give, not 0 cents
        cents = row["own_f0_rmse_cents"]
        pitch = f"pitch {cents:.0f} cents" if math.isfinite(cents) else "no pitch near the melody to measure"
        log(f"eval, {kind}: {row['clips']} clips; the model's own singing passed the gates on "
            f"{row['own_passed']:.0%}, {pitch} with {row['own_f0_gross']:.1%} of frames far off and "
            f"{row['own_f0_missing']:.0%} without the pitch asked for, onsets kept {row['own_onsets']:.2f}; the "
            f"take handed back on {row['handed_back']:.0%}")  # fmt: skip
    # this model against a published converter on singers neither was taught (2.9.6); never stops the run
    model = speaker_encoder = None  # what comes next loads its own
    if device.type == "cuda":
        torch.cuda.empty_cache()
    if getattr(args, "every_lesson", False) or getattr(args, "no_head_to_head", False):
        pass  # the rehearsal: made-up voices against a real converter say nothing, and its 3 GB stay unfetched
    elif session().left_hours() < 1.0:
        log("[head-to-head] not run: under an hour of this session is left; it runs at the next start")
    elif time.monotonic() - began > hours * 3600 - 900:
        log(f"[head-to-head] not run: under a quarter of an hour of the {hours:g} h for the evaluation is left")
    else:
        try:
            head_to_head(args, root, device)
        except Exception as error:
            log(f"!! [head-to-head] not run to its end ({type(error).__name__}: {error_text(error)[:200]})")
        if device.type == "cuda":
            with contextlib.suppress(Exception):
                torch.cuda.empty_cache()
    # the benchmark suite against the baselines, the change from the last run, results to the Hub; never stops
    # the run (a benchmark that cannot run is said, and the model is still pushed)
    whole = True
    try:
        if getattr(args, "every_lesson", False) or getattr(args, "no_bench", False):
            pass  # the rehearsal: the benchmark has its own tests, and minutes of made-up voices say nothing
        elif session().left_hours() < 1.0:
            log("[bench] not run: under an hour of this session is left; it runs at the next start")
            whole = False  # the stage is not done: the next session runs the benchmark
        elif time.monotonic() - began > hours * 3600:
            log(f"[bench] not run: the {hours:g} h for the evaluation are gone")
        else:
            from helix_lm.scripts.tristream_bench import run as bench

            deadline = began + hours * 3600

            def said(*parts) -> None:  # the benchmark's own log: a stop, or the end of the hours, ends it
                stops(log)(*parts)
                if time.monotonic() > deadline:
                    raise TimeoutError(f"the {hours:g} h for the evaluation are gone")

            bench(root, args.size, "standard" if (root / "raw" / "vocalset").exists() else "quick",
                  args.hf_repo or None, token(), log=said)  # fmt: skip
    except Exception as error:
        log(f"[bench] not run to its end ({type(error).__name__}: {error_text(error)[:160]})")
    if whole:
        mark(root, "eval")


# ------------------------------------------------------------------------------------------- push --
def stage_push(args, quiet: bool = False) -> None:
    """The run's last push: the model, its backups, the markers and the scores. One that does not go through is an
    error, which the run waits out and tries again when the network failed it. Until 2.9.2 the run ended with
    code 0 and the cell said the model was on the Hub while it was only on this disk."""
    root = Path(args.root)
    if not args.hf_repo or not token():
        log(f"push skipped: --hf-repo and a token are needed; the model is only in {root}")
        return
    if hub_push(args, force=True, reason="push stage"):
        if not quiet:
            mark(root, "push")
        return
    if PUSH_REFUSED:
        raise RuntimeError(f"the push to {args.hf_repo} was refused: {PUSH_REFUSED[-1]}. The newest model is only in "
                           f"{root}")  # fmt: skip
    raise ConnectionError(f"the push to {args.hf_repo} did not go through: the newest model is only in {root}")


# -------------------------------------------------------------------------------------------- eta --
def stage_eta(args) -> None:
    """What the budgets add up to on one GPU, and where the time goes."""
    shards = emilia_shards(args.emilia_hours)
    download_gb = 3 + shards * 1.1 + (104 if "slakh2100" not in args.skip and args.max_gb >= 105 else 0)
    download_h = download_gb / (50 * 3.6)  # 50 MB/s
    prepare_h = (
        args.emilia_hours * 360 / 20 + 15 * 360 / 10
    ) / 3600  # ~20 speech clips/s on a GPU, 10 singing clips/s
    rows = [
        ("data (download + extract)", download_h, f"about {download_gb:.0f} GB at 50 MB/s"),
        ("prepare (measurements on the GPU)", prepare_h, f"{args.emilia_hours:.0f} h speech + the singing sets"),
    ]
    if args.backend == "own":
        rows += [
            ("codec", args.codec_hours, "the heaviest stage: the waveform codec at 24 kHz with its discriminator"),
            ("refiner", args.refiner_hours, "phase-true harmonics, 10 ms noise, residual"),
            ("train TriStream-2", args.train_hours, f"{args.size}, auto batch, Muon"),
        ]
    else:  # pretrained (auto takes it when its weights can be fetched): the codec's and refiner's hours go here
        hours = args.train_hours + args.codec_hours + args.refiner_hours
        rows += [
            ("content units (no codec is trained)", 0.1, "k-means over HuBERT features; BigVGAN v2 writes the sound"),
            ("train TriStream-2", hours, f"{args.size}, auto batch, Muon; ends early if the score stops improving"),
        ]
    if teacher_on(args):
        rows.insert(-1, ("teacher (pairs in two voices)", args.teacher_hours,
                         "SoulX-Singer-SVC sings takes in other voices; each pair is checked"))  # fmt: skip
    rows += [
        ("air", args.air_hours, "only with 48 kHz uploads"),
        ("eval + push", 1.0, "held-out singers through the fail-safe loop"),
    ]
    total = sum(h for _, h, _ in rows)
    log("ETA on one GPU, by stage (hours):")
    for name, hours, note in rows:
        log(f"  {name:34} {hours:8.1f}   {note}")
    log(f"  {'total':34} {total:8.1f}   = {total / 24:.1f} days")
    log(f"  pushes every {args.push_every_hours:g} h to {args.hf_repo or '(no repo)'}")
    if getattr(args, "from_best", False):
        log("  the singing model goes on from best.pt (the weights that scored best), once")
    if total > 24 * 7.5:                       # only worth saying when the plan is longer than the shorter one
        log("shorter plan: --codec-hours 72 --refiner-hours 24 --train-hours 72 is about 7.5 days")


# ------------------------------------------------------------------------------------------- swap --
def stage_swap(args) -> None:
    import torch

    from helix_lm.audio.data import read_channels, read_wave, write_wave
    from helix_lm.music.conversion import load_converter, model_file, swap_voice
    from helix_lm.music.inputs import gates_for

    if not args.song or not args.reference:
        log("swap needs --song and --reference")
        return
    for name, given in (("--song", args.song), ("--reference", args.reference)):
        if not Path(given).is_file():
            log(f"!! swap: {name} {given} is not a file")
            return
    from helix_lm.music.separation import try_pretrained

    if try_pretrained() is None:
        log("!! swap: no song separator here (pip install demucs, with a torchaudio made for this torch): a full "
            "song would be converted whole, as if it were a dry vocal. Only a dry vocal as --song gives a "
            "meaningful result now")  # fmt: skip
    try:
        key = float(args.key)  # a number of semitones, as asked
    except ValueError:
        key = args.key
    if not (math.isfinite(key) and abs(key) <= 48 if isinstance(key, float) else key in ("octave", "free", "none")):
        log(f"!! swap: --key {args.key!r} is not octave, free, none or a number of semitones from -48 to 48")
        return
    from helix_lm.music.style import VoiceStyle

    # an older caller's arguments carry none of the voice's controls: each is then its default (no change)
    controls = ("strength", "depth", "breath", "liveliness", "vibrato", "tune", "tune_speed_ms")
    asked = {name: getattr(args, name) for name in controls if getattr(args, name, None) is not None}
    style = VoiceStyle(**asked, steady=not getattr(args, "no_steady", False))
    tries = int(getattr(args, "tries", 3))
    try:
        style.checked()
    except ValueError as error:
        log(f"!! swap: {error}")
        return
    root = Path(args.root)
    if not (root / "codec" / "codec.pt").exists() or model_file(root, args.size) is None:
        log(f"!! swap: no trained model in {root} (codec/codec.pt and runs/{args.size}/best.pt or latest.pt); "
            "--root names the folder of a run and --size its model")  # fmt: skip
        return
    if not 1 <= tries <= 8:
        log(f"!! swap: --tries is from 1 to 8, not {tries}")
        return
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    converter = load_converter(root, args.size, device)
    converter.candidates = tries
    if converter.model is not None:  # through the fail-safe loop, with the refiner where the backend has one
        if getattr(converter.codec, "backend", "own") == "own":
            converter.refiner = load_refiner(root, device)
        converter.gates = gates_for(converter.model.config)
    song = read_channels(args.song, args.sample_rate)  # both channels: the lead sits in the middle of them
    song = song[:2] if song.shape[0] >= 2 else song[0]
    reference = read_wave(args.reference, args.sample_rate)
    mix, report = swap_voice(song, reference, args.sample_rate, converter=converter, key=key,
                             reference_kind=args.reference_kind, backing=args.backing,
                             fx=getattr(args, "fx", "keep"), style=style,
                             vocal_db_above=getattr(args, "vocal_db", None))  # fmt: skip
    out = Path(args.out or (root / "swap.wav"))
    write_wave(out, mix, args.sample_rate)
    log(f"written {out}\n{report.summary()}")


# ------------------------------------------------------------------------------------------- main --
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="TriStream-2 on one GPU, stage by stage")
    parser.add_argument("--root", default="/workspace/tristream")
    parser.add_argument("--stage", default="all", help="all or one of: " + ", ".join(STAGES))
    parser.add_argument("--size", default="ts-765m", choices=["ts-tiny", "ts-300m", "ts-765m"])
    parser.add_argument("--sample-rate", type=int, default=24000)
    parser.add_argument("--hf-repo", default=DEFAULT_REPO, help="the Hub repo that mirrors the run (private)")
    parser.add_argument("--public", action="store_true", help="make the Hub repo public (private by default)")
    parser.add_argument("--push-every-hours", type=float, default=2.0, help="how often checkpoints go to the Hub")
    parser.add_argument("--no-pull", action="store_true", help="do not resume from the Hub's checkpoints")
    parser.add_argument("--no-squash", action="store_true", help="keep every pushed checkpoint in the Hub history")
    parser.add_argument("--retries", type=int, default=1000, help="all: restart a crashed stage this many times")
    parser.add_argument("--retry-wait", type=float, default=120.0, help="seconds between restarts")
    parser.add_argument("--prepare-workers", type=int, default=0, help="prepare: file threads (0 = every core)")
    parser.add_argument(
        "--loader-workers", type=int, default=0, help="training: CPU workers that build batches (0 = all but two)"
    )
    parser.add_argument(
        "--loader-mode", default="auto", choices=["auto", "process", "thread", "thread-forced"],
        help="training: batch workers as processes (fastest), threads, or auto (processes on a GPU machine)",
    )  # fmt: skip
    parser.add_argument(
        "--max-gb", type=float, default=50.0, help="data: skip a source bigger than this (Slakh2100 is 104 GB)"
    )
    parser.add_argument(
        "--emilia-hours", type=float, default=300.0, help="data: hours of Emilia-YODAS speech (CC BY) to fetch"
    )
    parser.add_argument(
        "--ace-hours", type=float, default=30.0,
        help="data: with --train-on-noncommercial, hours of ACE-Opencpop and ACE-KiSing (CC BY-NC; 149 h in 64 "
        "voices of a singing synthesizer, every voice the same phrases) to fetch: the same phrases for every "
        "voice; 0: none, and fewer than 10 are taken as 10",
    )  # fmt: skip
    parser.add_argument(
        "--sets-repo", default="",
        help="data: a dataset repo of the run's own account on the Hub (made private when it is not there) that "
        "keeps the archives of M4Singer and OpenSinger as sets/<file>. It is asked before Google Drive, which "
        "stops handing a file out for up to a day once many have fetched it; an archive that came from Drive "
        "is put there. '': Google Drive only",
    )  # fmt: skip
    parser.add_argument(
        "--ace-share", type=float, default=0.25,
        help="train: the most of the sung clips drawn that may be the ACE sets' (renditions by a synthesizer: "
        "they add voices, and are kept from outnumbering the recordings of people)",
    )  # fmt: skip
    parser.add_argument(
        "--data-attempts", type=int, default=5, help="data: runs that insist on every source before going on"
    )
    parser.add_argument("--speech-share-start", type=float, default=0.5, help="train: speech share of a batch, start")
    parser.add_argument("--speech-share-end", type=float, default=0.1, help="train: speech share of a batch, end")
    parser.add_argument("--flow-times", default="uniform", choices=["uniform", "logit_normal", "mixed"],
                        help="train: where on the flow's path the lessons fall (uniform: the end of the path, "
                             "where the last noise is taken off, as often as the middle)")  # fmt: skip
    parser.add_argument("--low-band-weight", type=float, default=2.0,
                        help="train: how much more the flow loss counts in the bands below 1.5 kHz of a voiced frame "
                             "sung below 300 Hz (fully from 150 Hz down), where a low voice's harmonics are close "
                             "together; 1 is off. Pretrained backend only")  # fmt: skip
    parser.add_argument("--speech-loss-weight", type=float, default=0.5, help="train: loss weight of a spoken clip")
    parser.add_argument(
        "--spoken-prompt", type=float, default=0.25,
        help="train: for a singer who also has spoken takes (VocalSet's read their words), the share of their sung "
             "clips whose voice is shown by one of the spoken takes: a held note in a voice shown by speech",
    )  # fmt: skip
    parser.add_argument("--augment-prob", type=float, default=0.5, help="rooms, EQ, noise, holes on a clip's input")
    parser.add_argument("--high-register-share", type=float, default=0.25, help="codec: share of high-F0 clips")
    parser.add_argument(
        "--include-research", action="store_true", help="data: also fetch non-commercial sets for evaluation"
    )
    parser.add_argument(
        "--train-on-noncommercial", action="store_true",
        help="data: also fetch and train on GTSinger, M4Singer, OpenSinger and Dagstuhl ChoirSet (CC BY-NC-SA), ESMUC "
        "(CC BY-NC) and --ace-hours of ACE-Opencpop and ACE-KiSing (CC BY-NC), less the ones named with --skip; "
        "the model is then not for commercial use",
    )  # fmt: skip
    parser.add_argument("--allow-cpu", action="store_true", help="train on the CPU when there is no GPU (a test)")
    parser.add_argument("--no-check", action="store_true", help="skip the checks before the run")
    parser.add_argument("--no-rehearsal", action="store_true", help="check: skip the short run of every stage")
    parser.add_argument(
        "--convert-share", type=float, default=0.6,
        help="train: share of the batches that teach conversion (all frames masked, a shifted input voice)",
    )  # fmt: skip
    parser.add_argument(
        "--timbre-shift", type=float, default=0.18,
        help="train: how far the input's pitch and formants are moved in a conversion batch (0.18 = up to 20%%)",
    )  # fmt: skip
    parser.add_argument(
        "--push-in-foreground", action="store_true", help="hub: training waits for each push (no background upload)"
    )
    # 2.6.2: what each step is asked for, to make up for little data (docs/TRISTREAM.md section 16)
    for flag, kind, default, text in (
        ("--prompt-share", float, 0.7, "train: share of the conversion batches with a voice prompt (0 = never)"),
        ("--prompt-seconds", float, 4.0, "train: length of the voice prompt"),
        ("--transpose-share", float, 0.35, "codec, train: share of the batches played into another register"),
        ("--content-weight", float, 0.1, "train: produced frames must read as the target's content codes"),
        ("--voice-weight", float, 0.2, "train: produced frames must be heard as the voice shown"),
        ("--contrast-weight", float, 0.1, "train: the speaker encoder's lesson to tell singers apart"),
        ("--consonant-weight", float, 1.0, "train: how much more a loud frame without pitch counts"),
        ("--motion-weight", float, 0.5, "train: how much more a frame counts whose pitch moves a semitone a frame"),
        ("--high-weight", float, 0.5, "train: how much more a frame counts an octave above --high-from"),
        ("--high-from", float, 500.0, "train: the pitch in Hz from which a frame counts as high"),
        ("--hard-boost", float, 2.0, "train: how many times as often belting, vibrato, trills and runs are drawn"),
        ("--technique-drop", float, 0.5, "train: share of the clips whose technique label is left out"),
        ("--backing-prob", float, 0.15, "train: share of the conversion batches with a second voice under the lead"),
        ("--onset-weight", float, 2.0, "codec: weight of the short-window loss that counts onsets most"),
        ("--invariance-weight", float, 0.3, "codec: the same words in another voice read as the same codes"),
        ("--ema-decay", float, 0.9999, "train: memory of the averaged weights"),
        ("--warmup-steps", int, 1000, "steps of learning-rate warm-up in a stage"),
        ("--lr-floor", float, 0.1, "share of the learning rate left when a stage's hours end (1 = constant)"),
        ("--batch-gain", float, 1.3, "a batch doubling must give this many times the clips a second to be kept"),
    ):
        parser.add_argument(flag, type=kind, default=default, help=text)
    parser.add_argument("--teacher", default="auto", choices=["auto", "none"],
                        help="codec: a frozen HuBERT teaches the first codebook what is said")  # fmt: skip
    # 2.7: the pretrained backend and what the freed hours are spent on (docs/TRISTREAM.md section 17)
    parser.add_argument(
        "--backend", default="auto", choices=["auto", "pretrained", "own"],
        help="where frames, content codes and sound come from: pretrained (BigVGAN v2 and HuBERT; no codec or "
        "refiner is trained and their hours go to the singing model), own (this package's codec, trained in "
        "the run), or auto (pretrained when its weights can be fetched)",
    )  # fmt: skip
    for flag, kind, default, text in (
        ("--units", int, 2048, "units: content units the k-means makes of the content model's features"),
        ("--unit-clips", int, 4000, "units: prepared clips the units are fitted on"),
        ("--dropout", float, 0.1, "train: dropout in the model's encoders (many passes over little data)"),
        ("--pitch-weight", float, 0.1, "train: produced frames must read as the pitch asked for (pretrained)"),
        ("--cycle-share", float, 0.25, "train: share of the conversion batches that hear words in another voice"),
        ("--cycle-after", float, 0.3, "train: share of the hours after which that lesson starts"),
        ("--cycle-rows", int, 16, "train: clips of such a batch sung in another voice by the averaged model"),
        ("--cycle-steps", int, 6, "train: flow steps of that rendition"),
        ("--cycle-agree", float, 0.5, "train: content codes a rendition must keep, as a share of what the "
                                      "same clip at another speed keeps"),
        ("--val-clips", int, 48, "train: clips of held-out singers the averaged model is scored on (0 = none)"),
        ("--patience-hours", float, 6.0, "train: end the stage when the score has been past its best this long"),
        ("--patience-margin", float, 0.02, "train: how much worse than the best the score must be for that"),
        ("--patience-after", float, 0.4, "train: share of the hours before which the stage never ends early"),
    ):
        parser.add_argument(flag, type=kind, default=default, help=text)
    parser.add_argument("--no-pick", action="store_true",
                        help="train: keep best.pt by the flow score alone, without listening at the end of the stage")
    parser.add_argument("--listen-hours", type=float, default=2.0,
                        help="train: hours between listenings of the averaged weights, which are kept as voice.pt "
                             "only when every score locked so far is held and one rises (0: no listening while "
                             "training; the start and the end of the stage still listen)")
    parser.add_argument("--from-best", action="store_true",
                        help="train: go on from best.pt (the weights that scored best) with fresh optimizer "
                             "moments and the patience from zero, leaving the steps after it behind; once per run, "
                             "and once more for each new --release")
    parser.add_argument("--release", default="",
                        help="the release this run trains, as in TriStream-2.1-765M (\"2.1\"): saved with the "
                             "weights. A release other than the one the weights were trained as is the next model "
                             "of the family: --from-best goes back to best.pt for it, and the teacher may make more "
                             "pairs for it")
    parser.add_argument("--skip", nargs="*", default=[])
    parser.add_argument(
        "--uploads-are-mixtures", action="store_true", help="prepare: the uploads are full songs (separate them)"
    )
    parser.add_argument("--upload-accent", default="unknown")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--codec-hours", type=float, default=240.0)
    parser.add_argument("--codec-rate", type=int, default=25, choices=[25, 50, 75], help="codec frames a second")
    parser.add_argument("--refiner-hours", type=float, default=48.0)
    parser.add_argument("--air-hours", type=float, default=0.0, help="air band from 48 kHz uploads; 0 = skip")
    parser.add_argument(
        "--teacher-hours", type=float, default=0.0,
        help="GPU hours for making pairs of the same take in two voices with a published converter "
             "(SoulX-Singer-SVC, Apache-2.0, 3.1 GB fetched once) before training; conversion is then taught "
             "from them too. 0 = no pairs",
    )  # fmt: skip
    parser.add_argument("--teacher-pairs", type=int, default=0, help="teacher: pairs to make (0: six per take)")
    parser.add_argument("--teacher-steps", type=int, default=32, help="teacher: sampling steps of the converter")
    parser.add_argument("--teacher-batch", type=int, default=0, help="teacher: takes at a time (0 = by the card)")
    parser.add_argument("--teacher-drop", type=float, default=0.25, help="teacher: worst share of pairs dropped")
    parser.add_argument("--teacher-speech", type=float, default=0.35, help="teacher: share of voices shown by speech")
    parser.add_argument("--teacher-prompt-seconds", type=float, default=6.0, help="teacher: seconds of the voice")
    parser.add_argument(
        "--distill-share", type=float, default=0.4,
        help="train: share of the conversion batches that are pairs from the teacher (the rest are recordings)",
    )
    parser.add_argument(
        "--fx-share", type=float, default=0.35,
        help="train: share of the clips of a conversion batch heard through a produced vocal chain (pitch correction, "
             "colour, chorus, echoes, reverb) while the dry voice is asked for",
    )  # fmt: skip
    parser.add_argument(
        "--tuned-share", type=float, default=0.1,
        help="train: share of the clips of a conversion batch whose voice is pitch-corrected, snaps and all",
    )  # fmt: skip
    parser.add_argument(
        "--distill-forward", type=float, default=0.5,
        help="train: share of a pair batch asked for the teacher's rendition; the rest are asked for the real take",
    )
    parser.add_argument(
        "--parallel-share", type=float, default=0.1,
        help="train: share of the conversion batches that hear one voice of the ACE sets sing a take and are asked "
        "for another voice's take of the same phrases (0: none; there are none without those sets)",
    )  # fmt: skip
    parser.add_argument("--train-hours", type=float, default=200.0)
    parser.add_argument("--clip-seconds", type=float, default=12.0)
    parser.add_argument("--batch", type=int, default=0, help="clips per step; 0 = auto (largest that fits)")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--eval-clips", type=int, default=50)
    parser.add_argument("--no-bench", action="store_true", help="eval: leave the benchmark suite out")
    parser.add_argument("--no-head-to-head", action="store_true",
                        help="eval: leave out the comparison with SoulX-Singer-SVC on held-out singers")  # fmt: skip
    parser.add_argument("--soulx-eval", action="store_true",
                        help="eval: also compare on the 50 singers of SoulX-Singer-Eval (CC BY-NC 4.0: for "
                             "non-commercial use; about 60 MB fetched, listened to only, never pushed)")  # fmt: skip
    parser.add_argument("--eval-hours", type=float, default=1.0,
                        help="eval: the most hours the evaluation and the benchmark take together")  # fmt: skip
    parser.add_argument("--song", default="")
    parser.add_argument("--reference", default="")
    parser.add_argument("--out", default="")
    parser.add_argument(
        "--key", default="octave",
        help="swap: how the melody may be moved for the new voice: octave (stays in the song's key), free (any "
             "interval, the accompaniment moved with it), none, or a number of semitones",
    )  # fmt: skip
    parser.add_argument(
        "--reference-kind", default="auto", choices=["auto", "spoken", "sung"],
        help="swap: whether the reference is speech or singing; it decides where the voice is taken to sing",
    )  # fmt: skip
    parser.add_argument(
        "--backing", default="keep", choices=["keep", "drop", "convert"],
        help="swap: what becomes of the vocals around the lead in a stereo song (harmonies, doubles)",
    )  # fmt: skip
    # how the new voice sings (2.9.4; helix_lm.music.style.VoiceStyle): every one changes what the model is given
    # or how its sound is drawn, and the defaults change nothing
    voice = parser.add_argument_group("swap: how the new voice sings")
    voice.add_argument("--strength", type=float, default=1.0,
                       help="how hard the new voice is pressed on: 0 to 2 (1 as the model was set up)")  # fmt: skip
    voice.add_argument("--depth", type=float, default=0.0,
                       help="the voice bigger and deeper (up to 1) or smaller and brighter (down to -1)")  # fmt: skip
    voice.add_argument("--breath", type=float, default=1.0,
                       help="0 keeps the singer's own breath and roughness, 1 takes the new voice's")  # fmt: skip
    voice.add_argument("--liveliness", type=float, default=0.5,
                       help="0 steadier and cleaner, 0.5 as the model sounds best, 1 livelier")  # fmt: skip
    voice.add_argument("--vibrato", type=float, default=1.0, help="vibrato depth: 0 none, 1 as sung, 2 twice")
    voice.add_argument("--tune", type=float, default=0.0,
                       help="pitch correction: 0 as sung, 1 hard snaps to the semitones (Auto-Tune)")  # fmt: skip
    voice.add_argument("--tune-speed-ms", type=float, default=20.0,
                       help="how quickly a corrected note reaches its pitch (0 is instant)")  # fmt: skip
    voice.add_argument("--no-steady", action="store_true",
                       help="sing the pitch track as tracked, jitter and all (by default it comes off held "
                            "notes)")  # fmt: skip
    voice.add_argument("--tries", type=int, default=3,
                       help="draws of each stretch, the one heard nearest the new voice kept (1 is three times "
                            "faster than 3)")  # fmt: skip
    voice.add_argument("--vocal-db", type=float, default=None,
                       help="how many dB the new voice sits above the backing (default: where the original lead "
                            "sat)")  # fmt: skip
    parser.add_argument(
        "--fx", default="keep", choices=["keep", "dry", "off"],
        help="swap: the production on the lead (echo, reverb, chorus, pitch correction, saturation, compression) is "
             "taken off before the pitch and the words are read; keep puts it back on the new voice, dry does not",
    )  # fmt: skip
    args = parser.parse_args(argv)
    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    set_environment(root)
    if args.stage == "eta":
        stage_eta(args)
        return 0
    if args.stage != "all" and args.stage not in STAGES:
        parser.error(f"unknown stage {args.stage}")
    if not take_lock(root):
        return 3
    from helix_lm.molab import Session, SessionEnding

    global SESSION, RUN_ROOT, LOG_FILE
    RUN_ROOT, LOG_FILE = root, root / "run.log"
    TRAIN_ON_NONCOMMERCIAL[0] = noncommercial(args)
    SESSION = Session.find()
    log(SESSION.describe())
    STOP.clear()
    shutil.rmtree(root / "push", ignore_errors=True)  # the hard links of the pushes of an earlier process
    import signal

    handlers = {}
    for name in ("SIGTERM", "SIGINT"):  # a stop from the machine or the notebook: save, push, then end
        with contextlib.suppress(ValueError, OSError, AttributeError):  # not the main thread: the default stays
            handlers[name] = signal.signal(getattr(signal, name), on_stop_signal)
    with contextlib.suppress(ValueError, OSError, AttributeError):  # a terminal that hangs up: the run goes on
        handlers["SIGHUP"] = signal.signal(signal.SIGHUP, signal.SIG_IGN)

    def restore_signals() -> None:  # main() called from a notebook leaves its Ctrl-C as it was
        for name, handler in handlers.items():
            with contextlib.suppress(ValueError, OSError, TypeError):
                signal.signal(getattr(signal, name), handler)

    def failed_push_said(pushed: bool, after: str) -> None:
        if not pushed and args.hf_repo and token():
            log(f"!! the push {after} did not go through: the newest state is only in {root} (do not delete this "
                "machine before a run of the cell ends with code 0)")  # fmt: skip

    gpu_max()
    for attempt in range(PULL_TRIES):
        # a download cut off on the way is tried again; the run never goes on from an older state than the Hub's,
        # since its first push would then write over the newer checkpoints there
        try:
            hub_pull(args)
            break
        except Exception as error:
            if attempt == PULL_TRIES - 1:
                log(f"!! hub: the run's checkpoints could not be pulled ({type(error).__name__}: "
                    f"{error_text(error)[:120]}); nothing was trained. Run the cell again")  # fmt: skip
                restore_signals()
                return 4
            wait = min(900.0, 60.0 * 2**attempt)
            log(f"hub: the pull failed ({type(error).__name__}: {error_text(error)[:80]}); tried again in "
                f"{wait / 60:.0f} min")  # fmt: skip
            if pause(wait, root):
                log("stop asked for; stopping before anything started")
                restore_signals()
                return 130
    if args.stage in ("all", "check", "codec", "refiner", "train"):
        settle_backend(args)  # after the pull: a codec file of the run decides before any flag does
    # the check on this machine found no teacher once (a marker pulled from the Hub is not taken on its word: the
    # check of a new machine tests the teacher again, and takes the marker away when it works)
    if (root / "markers" / "no-teacher").exists() and teacher_on(args) and done(root, "check"):
        log("!! teacher: the check on this machine found no teacher; its hours stay with the singing model. To "
            "try the teacher again, delete markers/no-teacher and markers/check")  # fmt: skip
        args.train_hours += args.teacher_hours
        args.teacher_hours = 0.0
    spent = teacher_state(root)  # a teacher stage that ended with hours to spare gave them to the singing model
    # (not one that is to plan again for a new release: it gives what it has left when it ends)
    if teacher_on(args) and done(root, "teacher") and spent.get("exhausted") and complete(root, "teacher", args):
        give_spare_hours(args, args.teacher_hours - float(spent.get("hours", 0.0)))
    cap = root / "markers" / "emilia-hours"  # the check cut the speech to fit this machine's disk
    if cap.exists() and done(root, "check"):
        with contextlib.suppress(OSError, ValueError):
            if float(cap.read_text()) < args.emilia_hours:
                log(f"data: {float(cap.read_text()):g} h of speech, as the check found the disk takes")
                args.emilia_hours = float(cap.read_text())
    try:
        if args.stage != "all":
            log(f"== stage {args.stage}")
            try:
                globals()[f"stage_{args.stage}"](args)
            except SessionEnding as ending:
                pushed = ending.pushed or hub_push(args, force=True, reason="session end")
                log(f"{ending}. Run the cell again in a new session to go on from here")
                failed_push_said(pushed, "before the session ends")
                return 0 if pushed or not (args.hf_repo and token()) else UNPUSHED_CODE
            except CheckFailed as failed:
                log(f"!! {failed}")
                return 2
            except KeyboardInterrupt:
                log("stopped: saving the state to the Hub")
                failed_push_said(hub_push(args, force=True, reason="stopped"), "after the stop")
                return 130
            return 0
        attempt, seen, last_progress, repeats, waits = 0, {}, None, 0, 0
        while True:
            try:
                for stage in STAGES[:-1]:
                    if complete(root, stage, args) and stage != "push":
                        log(f"{stage}: done earlier, skipped (delete markers/{stage} to redo)")
                        continue
                    log(f"== stage {stage}")
                    globals()[f"stage_{stage}"](args)
                    if stop_asked(root):
                        log("stop asked for; stopping")
                        failed_push_said(hub_push(args, force=True, reason="stop"), "after the stop")
                        return 0
                log("all stages done")
                return 0
            except SessionEnding as ending:
                pushed = ending.pushed or hub_push(args, force=True, reason="session end")
                if pushed or not (args.hf_repo and token()):
                    log(f"{ending}. Run the cell again in a new session to go on from here")
                    return 0
                log(f"!! {ending}")
                failed_push_said(False, "before the session ends")
                return UNPUSHED_CODE
            except CheckFailed as failed:
                log(f"!! {failed}")
                if (root / "runs" / args.size / "latest.pt").exists() or done(root, "teacher"):
                    log(f"!! stopped; what was trained before is in {root} and on the Hub")
                else:
                    log("!! stopped before the run started; nothing was trained")
                return 2
            except KeyboardInterrupt:
                log("interrupted: saving the state to the Hub")
                failed_push_said(hub_push(args, force=True, reason="interrupted"), "after the stop")
                return 130
            except Exception as error:
                attempt += 1
                failure = f"{type(error).__name__}: {error_text(error)[:300]}"
                # a fault comes back with other numbers in its text (a worker's number, a pid, CUDA's free memory,
                # the free disk), or takes turns with another: faults are told apart without their numbers, and
                # counted while the run gets no further (no stage done, no checkpoint step, no data attempt)
                progress = run_progress(root, args)
                if progress != last_progress:
                    seen, last_progress, waits = {}, progress, 0
                key = re.sub(r"0x[0-9a-fA-F]+|\d+", "#", (failure.splitlines() or [failure])[0])
                network = transient(error) and waits < NETWORK_WAITS
                if network:  # a network fault that passes is waited out, longer each time, and not counted
                    repeats = 0
                else:
                    seen[key] = repeats = seen.get(key, 0) + 1
                log(f"!! stage failed ({failure[:200]}); attempt {attempt} of {args.retries}")
                log_traceback()
                pushed = hub_push(args, force=True, reason=f"after failure {attempt}")
                if any(sign in failure for sign in STICKY_CUDA):
                    failed_push_said(pushed, "after the failure")
                    log(f"!! the GPU's context is broken in this process (no call to the card can work again here): "
                        f"the program ends with code {RESTART_CODE} and the cell starts it again in a fresh "
                        "process, which goes on from the last checkpoint")  # fmt: skip
                    return RESTART_CODE
                stuck = sum(seen.values())
                if attempt >= args.retries or repeats >= SAME_FAILURE_LIMIT or stuck >= 2 * SAME_FAILURE_LIMIT:
                    if repeats >= SAME_FAILURE_LIMIT:
                        log(f"!! the same failure came back {repeats} times in a row; stopping, not trying again")
                    elif stuck >= 2 * SAME_FAILURE_LIMIT:
                        log(f"!! {stuck} failures without the run getting any further; stopping, not trying again")
                    failed_push_said(pushed, "after the last failure")
                    raise
                if session().wrap_up():
                    log("the session is about to end; run the cell again in a new session to go on")
                    failed_push_said(pushed, "after the failure")
                    return 0 if pushed or not (args.hf_repo and token()) else UNPUSHED_CODE
                if stop_asked(root):
                    log("stop asked for; stopping")
                    failed_push_said(pushed, "after the failure")
                    return 0
                wait = min(1800.0, max(args.retry_wait, 60.0) * 2**waits) if network else args.retry_wait
                if network:
                    waits += 1
                    log(f"a network fault: waited out ({waits} of {NETWORK_WAITS} before it counts), "
                        f"{wait / 60:.0f} min")  # fmt: skip
                if pause(wait, root):
                    log("stop asked for; stopping")
                    return 0
                try:
                    hub_pull(args)
                except Exception as error:  # what is here was pushed a moment ago: the next try goes on from it
                    log(f"hub: no pull before the next try ({type(error).__name__}: {error_text(error)[:80]})")
    finally:
        finish_push()
        restore_signals()
        RUN_ROOT = LOG_FILE = None  # main() called from a notebook: a later call of these helpers is not this run's


def log_traceback() -> None:
    """The traceback of the error being handled: on the output, and in the run's log file."""
    text = traceback.format_exc()
    with contextlib.suppress(Exception):
        sys.stderr.write(text)
        sys.stderr.flush()
    if LOG_FILE is not None:
        with contextlib.suppress(Exception), open(LOG_FILE, "a", encoding="utf-8", errors="backslashreplace") as out:
            out.write(text)


def run_progress(root: Path, args) -> tuple:
    """What tells a run that gets further from one that fails in place: the stages done, the step of each
    checkpoint, the data stage's attempts, the teacher's hours and the prepared folders."""
    steps = tuple(checkpoint_meta(local).get("step", -1) for local, _ in checkpoint_files(root, args.size, False))
    tries = root / "markers" / "data.attempts"
    try:
        tried = tries.read_text() if tries.exists() else ""
    except OSError:
        tried = ""
    return (tuple(s for s in STAGES if done(root, s)), steps, tried, teacher_state(root).get("hours", 0.0),
            sum(1 for _ in (root / "prepared").glob("*/manifest.json")))  # fmt: skip


if __name__ == "__main__":
    raise SystemExit(main())
