# Copyright 2026 Nathan. Licensed under the Apache License, Version 2.0.
"""What the 2.8.1 review found in the program's life across restarts and machines. Each of these failed on 2.8.0."""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("HELIX_TINY_PRETRAINED", "1")
os.environ.setdefault("HELIX_ALLOW_CPU", "1")

import pytest  # noqa: E402
import torch  # noqa: E402

import helix_lm.scripts.tristream_molab as molab  # noqa: E402
from helix_lm.audio.data import synthetic_voice, write_wave  # noqa: E402
from helix_lm.music import distill  # noqa: E402

torch.set_num_threads(1)


@pytest.fixture(autouse=True)
def no_token(monkeypatch):
    monkeypatch.setattr(molab, "token", lambda: None)


SR = 24000


class FolderHub:
    """tests/test_tristream_frontier.py's FolderHub, with a fetch that can fail for some names."""

    def __init__(self, folder):
        self.folder, self.uploads = folder, []

    def _put(self, name, what):
        target = self.folder / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(what, bytes):
            target.write_bytes(what)
        else:
            shutil.copy2(what, target)

    def create_commit(self, repo_id, operations, commit_message=None):
        for operation in operations:
            self._put(operation.path_in_repo, operation.path_or_fileobj)
            if operation.path_in_repo.endswith(".tar"):
                self.uploads.append(operation.path_in_repo)

    def files(self):
        return {str(p.relative_to(self.folder)) for p in self.folder.rglob("*") if p.is_file()}

    def list_repo_files(self, repo_id):
        return sorted(self.files())

    def hf_hub_download(self, repo_id, filename, local_dir=None, **unused):
        to = Path(local_dir) / filename
        to.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(self.folder / filename, to)
        return str(to)

    def fetch(self, cache, broken=()):
        def get(name):
            if name in broken:
                raise OSError(f"connection reset while fetching {name}")
            to = cache / name
            to.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(self.folder / name, to)
            return str(to)

        return get


def pairs_on_disk(root, count, start=0, fill=0):
    folder = root / "teacher"
    (folder / "pairs").mkdir(parents=True, exist_ok=True)
    rows = [{"key": f"take{n}|voice{n % 3}", "file": f"pairs/{n:06d}.wav"} for n in range(start, start + count)]
    for n, row in enumerate(rows):
        (folder / row["file"]).write_bytes(bytes([fill or n]) * 100)
    with (folder / "pairs.jsonl").open("a") as handle:
        handle.write("".join(json.dumps(row) + "\n" for row in rows))
    (folder / "state.json").write_text(json.dumps({"hours": 0.4, "exhausted": False}))
    return rows


def test_a_failed_pull_of_the_pairs_neither_makes_them_again_nor_writes_over_the_hub(tmp_path, monkeypatch):
    # on a new machine one tar of the Hub's did not come (a network fault). The stage then started from nothing
    # with all of its hours, and its first push replaced the Hub's index, list, hours and first tar with its own
    hub = FolderHub(tmp_path / "hub")
    monkeypatch.setattr(molab, "PAIRS_PER_SHARD", 2)
    monkeypatch.setattr(molab, "token", lambda: "a-token")
    monkeypatch.setattr(molab, "hub_api", lambda: hub)
    monkeypatch.setattr(molab, "log", lambda *parts: None)
    first = tmp_path / "first"
    pairs_on_disk(first, 5)
    here = SimpleNamespace(hf_repo="someone/run", public=False, teacher_hours=1.0, root=str(first))
    assert molab.push_pairs(here, first)
    sent = (hub.folder / "teacher" / "pairs-00000.tar").read_bytes()
    second = tmp_path / "second"
    there = SimpleNamespace(hf_repo="someone/run", public=False, teacher_hours=1.0, root=str(second))
    molab.pull_pairs(there, second, hub.files(), hub.fetch(second / "hf", broken={"teacher/pairs-00001.tar"}))
    monkeypatch.setattr(molab, "train_device", lambda args: torch.device("cpu"))
    monkeypatch.setattr(molab, "load_codec", lambda root, device: object())
    with pytest.raises(RuntimeError, match="could not be pulled"):   # the stage waits for the pull, makes nothing
        molab.stage_teacher(there)
    rehearsal = SimpleNamespace(**{**vars(there), "hf_repo": "", "root": str(tmp_path / "rehearsal")})
    molab.stage_teacher(rehearsal)                                   # the check's rehearsal (a copy of args) runs
    pairs_on_disk(second, 2, fill=200)                               # and whatever is made here anyway is not sent
    molab.push_pairs(there, second)
    index = json.loads((hub.folder / "teacher" / "index.json").read_text())
    assert index["rows"] == 5 and (hub.folder / "teacher" / "pairs-00000.tar").read_bytes() == sent
    assert json.loads((hub.folder / "teacher" / "state.json").read_text())["hours"] == 0.4
    shutil.rmtree(second / "teacher")
    assert molab.pull_pairs(there, second, hub.files(), hub.fetch(second / "hf")) == 5   # the next pull that works
    assert molab.push_pairs(there, second)                                               # and it may send again


def test_a_failure_that_comes_back_with_other_numbers_or_in_turns_stops_the_run(tmp_path, monkeypatch):
    # CUDA's out-of-memory text and save_checkpoint's disk check carry numbers that move between tries: the run
    # was started again --retries times (1000), two minutes apart. So it was for two faults that took turns
    faults = {
        "numbers": lambda n: RuntimeError(f"CUDA out of memory. Tried to allocate 2.00 GiB. GPU 0 has a total "
                                          f"capacity of 178.35 GiB of which {1.0 + n / 100:.2f} GiB is free."),
        "in turns": lambda n: OSError("fault A" if n % 2 else "fault B"),
    }
    for name in ("hub_push", "hub_pull", "gpu_max"):
        monkeypatch.setattr(molab, name, lambda *a, **k: None)
    monkeypatch.setattr(molab, "log", lambda *parts: None)
    monkeypatch.setattr(molab, "STAGES", ("setup", "swap"))
    monkeypatch.setenv("HELIX_SESSION_HOURS", "0")
    monkeypatch.setattr(molab.traceback, "print_exc", lambda: None)
    for kind, fault in faults.items():
        tries = []

        def broken(args, fault=fault, tries=tries):
            tries.append(1)
            raise fault(len(tries))

        monkeypatch.setattr(molab, "stage_setup", broken)
        with pytest.raises((RuntimeError, OSError)):
            molab.main(["--root", str(tmp_path / kind), "--retries", "40", "--retry-wait", "0", "--hf-repo", ""])
        assert len(tries) <= 2 * molab.SAME_FAILURE_LIMIT - 1, (kind, len(tries))
    tries = []

    def insisting(args):  # the data stage counts its own attempts (markers/data.attempts): those are not one fault
        tries.append(1)
        if len(tries) <= 5:
            (Path(args.root) / "markers").mkdir(parents=True, exist_ok=True)
            (Path(args.root) / "markers" / "data.attempts").write_text(str(len(tries)))
            raise RuntimeError(f"sources not whole yet: vocalset; data attempt {len(tries)} of 5")
        molab.mark(Path(args.root), "setup")

    monkeypatch.setattr(molab, "stage_setup", insisting)
    assert molab.main(["--root", str(tmp_path / "data"), "--retries", "40", "--retry-wait", "0", "--hf-repo", ""]) == 0
    assert len(tries) == 6


def test_a_network_fault_in_the_pull_between_two_tries_does_not_end_the_run(tmp_path, monkeypatch):
    # the pull after a failed stage downloads the checkpoints' sidecars; one fault there raised out of the
    # handler, and the run ended at its first failure instead of trying again
    import huggingface_hub

    hub = tmp_path / "hub"
    (hub / "checkpoints" / "codec").mkdir(parents=True)
    (hub / "checkpoints" / "codec" / "codec.json").write_text(json.dumps({"step": 1, "hours": 0.0}))
    (hub / "checkpoints" / "codec" / "codec.pt").write_bytes(b"x")
    pulls = []

    def download(repo, name, token=None, local_dir=None, **_):
        if name.endswith(".json"):
            pulls.append(name)
            if len(pulls) == 2:
                raise OSError("connection reset")
        to = Path(local_dir) / name
        to.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(hub / name, to)
        return str(to)

    api = SimpleNamespace(list_repo_files=lambda repo: [str(p.relative_to(hub)) for p in hub.rglob("*")
                                                        if p.is_file()])
    monkeypatch.setattr(molab, "hub_api", lambda: api)
    monkeypatch.setattr(molab, "token", lambda: "a-token")
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    for name in ("hub_push", "gpu_max"):
        monkeypatch.setattr(molab, name, lambda *a, **k: None)
    monkeypatch.setattr(molab, "log", lambda *parts: None)
    monkeypatch.setattr(molab.traceback, "print_exc", lambda: None)
    monkeypatch.setattr(molab, "STAGES", ("setup", "swap"))
    monkeypatch.setenv("HELIX_SESSION_HOURS", "0")
    tries = []

    def flaky(args):
        tries.append(1)
        if len(tries) < 3:
            raise RuntimeError(f"a passing fault, try {len(tries)}")
        molab.mark(Path(args.root), "setup")

    monkeypatch.setattr(molab, "stage_setup", flaky)
    code = molab.main(["--root", str(tmp_path / "run"), "--retries", "10", "--retry-wait", "0",
                       "--hf-repo", "someone/run", "--backend", "pretrained"])  # fmt: skip
    assert code == 0 and len(tries) == 3


def test_a_root_prepared_by_an_older_program_is_prepared_again(tmp_path):
    # --stage all counted a root prepared by 2.7 as prepared, so the pitch refresh of 2.8 (in stage_prepare)
    # never ran: the octave-up ranges of 2.7 went on into the teacher's plan and the evaluation
    from helix_lm.audio.data import RESAMPLER
    from helix_lm.music.data import PITCH_TRACKER
    from helix_lm.music.prepare_cache import RULE

    take = tmp_path / "raw" / "vocalset" / "FULL" / "f1" / "belt" / "f1_belt_a.wav"
    take.parent.mkdir(parents=True)
    write_wave(take, synthetic_voice(1.0, SR), SR)
    folder = tmp_path / "prepared" / "raw_vocalset"
    folder.mkdir(parents=True)
    molab.mark(tmp_path, "prepare")
    args = SimpleNamespace(root=str(tmp_path), train_on_noncommercial=False)
    listed = [{"path": str(take), "accepted": True}]  # 2.9.2: a take the manifest does not list is not prepared
    for tracker, resampler, complete in (("yin", RESAMPLER, False), (None, RESAMPLER, False),
                                         (PITCH_TRACKER, None, False), (PITCH_TRACKER, RESAMPLER, True)):
        (folder / "manifest.json").write_text(json.dumps({"clips": listed, "rule": RULE, "pitch_tracker": tracker,
                                                          "resampler": resampler}))
        assert molab.complete(tmp_path, "prepare", args) is complete, tracker


def tiny_run(root: Path, **more) -> SimpleNamespace:
    """A prepared folder of synthetic takes (four singers, two takes each, one spoken) and the stand-in codec."""
    folder = root / "prepared" / "raw_vocalset"
    folder.mkdir(parents=True)
    clips = []
    for s, f0 in enumerate((120.0, 180.0, 260.0, 330.0)):
        for k, (technique, domain) in enumerate((("belting", "singing"), ("plain", "speech"))):
            stem = f"x{s}_take_{k}"
            write_wave(folder / f"{stem}.vocal.wav", 0.5 * synthetic_voice(3.0, SR, f0=f0 * (1 + 0.1 * k), seed=s), SR)
            clips.append({"path": f"/data/{stem}.wav", "seconds": 3.0, "accepted": True, "reason": "",
                          "tags": {"singer": f"x{s}", "technique": technique, "domain": domain,
                                   "f0_low": 0.8 * f0, "f0_high": 1.2 * f0}})  # fmt: skip
    (folder / "manifest.json").write_text(json.dumps({"clips": clips}))
    args = SimpleNamespace(root=str(root), sample_rate=SR, clip_seconds=2.0, units=16, unit_clips=8, allow_cpu=True,
                           hf_repo="", public=False, teacher_hours=0.5, teacher_pairs=8, teacher_speech=0.35,
                           teacher_prompt_seconds=1.0, teacher_batch=2, teacher_steps=2, teacher_drop=0.0,
                           teacher_keep_all=True)  # fmt: skip
    for name, value in more.items():
        setattr(args, name, value)
    molab.stage_units(args)
    return args


def test_one_group_that_is_not_a_number_does_not_end_the_teacher_stage(tmp_path, monkeypatch):
    # half precision can give one group a sound that is not a number. The stage raised for it, and its catch-all
    # took that for a converter that cannot work: marked done and exhausted after the first pairs, for good
    monkeypatch.setattr(molab, "log", lambda *parts: None)
    monkeypatch.setattr(molab, "SESSION", molab.session().__class__(None))
    args = tiny_run(tmp_path)
    calls = []

    def one_bad(self, source, prompt, source_f0, prompt_f0, shift=None, **unused):
        calls.append(1)                                              # the take itself, the second group not a number
        made = 0.9 * source if len(calls) != 2 else source * float("nan")
        return made, torch.zeros(source.shape[0], dtype=torch.long) if shift is None else torch.as_tensor(shift)

    monkeypatch.setattr(distill.StandInTeacher, "convert", one_bad)
    molab.stage_teacher(args)
    made = json.loads((tmp_path / "teacher" / "manifest.json").read_text())
    assert made["failed"] is None and made["made"] == 6               # 8 planned, the bad group of 2 left out
    assert molab.complete(tmp_path, "teacher", args)


def test_a_teacher_found_missing_by_the_check_stays_missing_in_later_starts(tmp_path, monkeypatch):
    # the check gives a missing teacher's hours to training in its own process only. The next start on the same
    # machine (the check is done) gave them back to the teacher: pairs made after training had its hours
    said = []
    monkeypatch.setattr(molab, "log", lambda *parts: said.append(" ".join(map(str, parts))))
    monkeypatch.setenv("HELIX_SESSION_HOURS", "0")
    monkeypatch.setenv("HELIX_SKIP_DISK_CHECK", "1")

    def no_teacher(device):
        raise OSError("the weights could not be fetched")

    monkeypatch.setattr(molab, "teacher_test", no_teacher)
    common = ["--root", str(tmp_path), "--hf-repo", "", "--emilia-hours", "0", "--skip", "vocalset", "slakh2100",
              "--backend", "pretrained", "--teacher-hours", "1.6", "--train-hours", "2"]
    assert molab.main([*common, "--stage", "check", "--no-rehearsal"]) == 0
    assert "the teacher's hours go to the singing model" in "\n".join(said)
    said.clear()
    molab.main([*common, "--stage", "teacher"])
    assert "teacher stage skipped (--teacher-hours 0)" in said[-1]


def test_a_lock_left_by_a_run_that_was_killed_does_not_stop_the_next_one(tmp_path, monkeypatch):
    # after a restart on the same disk, the pid in run.lock may belong to anything (container pids start alike)
    monkeypatch.setattr(molab, "log", lambda *parts: None)
    monkeypatch.setenv("HELIX_SESSION_HOURS", "0")
    other = subprocess.Popen(["sleep", "30"])
    try:
        time.sleep(0.2)
        (tmp_path / "run.lock").write_text(json.dumps({"pid": other.pid, "started": "yesterday"}))
        assert molab.main(["--root", str(tmp_path), "--stage", "setup", "--hf-repo", ""]) == 0
    finally:
        other.kill()
    alive = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)", "helix_lm.scripts.tristream_molab"])
    try:
        time.sleep(0.2)
        (tmp_path / "run.lock").write_text(json.dumps({"pid": alive.pid, "started": "now"}))
        assert molab.main(["--root", str(tmp_path), "--stage", "setup", "--hf-repo", ""]) == 3   # a real run: refused
    finally:
        alive.kill()


def test_a_take_moved_up_by_the_phase_vocoder_keeps_its_length_and_its_level():
    # key.stretch asked istft for more samples than its frames reach: an octave up raised, and a few semitones
    # up on one length in nine gave a last stretch up to a thousand times louder than the take (a click)
    from helix_lm.music.key import transpose

    g = torch.Generator().manual_seed(0)
    take = 0.1 * torch.randn(72000, generator=g)
    assert transpose(take, 12.0, SR).shape == take.shape
    loud = 0.1 * torch.randn(266194, generator=g)
    moved = transpose(loud, 5.0, SR)
    assert moved.shape == loud.shape and float(moved[-2048:].abs().max()) < 3 * float(moved[:-2048].abs().max())


def test_the_pitch_refresh_measures_each_clip_once(tmp_path, monkeypatch):
    # f0_range runs the tracker again on the clip whose track was just made: half of the refresh's hours
    import helix_lm.music.data as data
    import helix_lm.music.regularize as regularize

    out = tmp_path / "prepared"
    out.mkdir()
    clips = []
    for k in range(3):
        write_wave(out / f"take{k}.vocal.wav", 0.4 * synthetic_voice(2.0, SR, f0=150.0 + 40 * k, seed=k), SR)
        clips.append({"path": f"/x/take{k}.wav", "accepted": True, "tags": {"singer": "s"}})
    before = json.loads(json.dumps({"clips": clips}))
    runs = []
    for module in (data, regularize):
        real = module.estimate_f0
        monkeypatch.setattr(module, "estimate_f0", lambda *a, real=real, **k: runs.append(1) or real(*a, **k))
    done = data.refresh_pitch(out, before, SR, log=lambda *_: None)
    assert len(runs) == 3                                              # once a clip
    for clip, k in zip(done["clips"], range(3), strict=True):
        low, high = regularize.f0_range(data.read_wave(out / f"take{k}.vocal.wav", SR), SR)
        assert (clip["tags"]["f0_low"], clip["tags"]["f0_high"]) == pytest.approx((low, high))


def test_a_clip_measured_by_an_older_tracker_is_measured_again_when_its_folder_was_not_finished(tmp_path):
    # a 2.7 prepare stopped part-way through a folder leaves <stem>.record.json files of 2.7's tracker. 2.8 read
    # them back as finished and wrote the folder's manifest as "yin-2.8": the refresh never saw those clips
    import helix_lm.music.data as data
    from helix_lm.music.prepare_cache import record_path

    take = tmp_path / "in" / "f1_belt_a.wav"
    take.parent.mkdir()
    write_wave(take, 0.4 * synthetic_voice(2.0, SR, f0=200.0), SR)
    out = tmp_path / "out"
    first = data.prepare_uploads([take.parent], out, analysis=False, gate=False)
    high = first["clips"][0]["tags"]["f0_high"]
    record = json.loads(record_path(out, "f1_belt_a").read_text())
    record.pop("pitch_tracker", None)                                  # as 2.7 wrote it: rule 2, no tracker
    record["tags"]["f0_high"] = 2 * high                               # and its octave-up range
    record_path(out, "f1_belt_a").write_text(json.dumps(record))
    (out / "manifest.json").unlink()
    again = data.prepare_uploads([take.parent], out, analysis=False, gate=False)
    assert again["pitch_tracker"] == data.PITCH_TRACKER
    assert again["clips"][0]["tags"]["f0_high"] == pytest.approx(high)


def test_a_log_line_that_nobody_reads_does_not_stop_the_run(monkeypatch):
    # the cell that reads the program's output can go first (a kernel restarted, a machine stopping). Every log
    # line then raised BrokenPipeError, and there are log lines on every way to the final push
    read, write = os.pipe()
    os.close(read)
    monkeypatch.setattr(sys, "stdout", os.fdopen(write, "w"))
    moved = []
    monkeypatch.setattr(molab.os, "dup2", lambda fd, to: moved.append(to))   # not this test process's own output
    molab.log("a line that nobody reads")
    assert moved == [1, 2]


def test_a_stopped_cell_still_reads_the_program_until_it_has_pushed(tmp_path):
    # the cell, stopped, sends SIGINT and waits up to 600 s for the program to save and push, but no longer read
    # its output: the push's progress filled the pipe, the program waited on it, and was killed without its push
    import _thread
    import ast
    import signal
    import threading

    cell = Path(__file__).resolve().parents[0] / "cell_copy.py"
    source = (Path(__file__).resolve().parents[1] / "notebooks" / "tristream_molab_cell.py").read_text()
    tree = ast.parse(source)
    run_src = next(ast.get_source_segment(source, n) for n in tree.body if getattr(n, "name", "") == "run")
    scope = {"os": os, "signal": signal, "subprocess": subprocess, "threading": threading}
    assert "timeout=1800" in run_src and "start_new_session=True" in run_src
    exec(run_src.replace("timeout=1800", "timeout=6"), scope)
    flag = tmp_path / "pushed"
    program = (
        "import signal, sys, time\n"
        "stop = []\n"
        "signal.signal(signal.SIGINT, lambda *a: stop.append(1))\n"
        "while not stop:\n"
        "    print('step', flush=True); time.sleep(0.05)\n"
        "for k in range(3000):\n"
        "    sys.stderr.write(f'\\rUploading latest.pt: {k / 30:5.1f}%|####      | {k}M/9.0G [75MB/s]   ')\n"
        "    sys.stderr.flush()\n"
        f"open({str(flag)!r}, 'w').write('pushed')\n"
    )
    before = signal.signal(signal.SIGINT, signal.default_int_handler)   # main() in other tests left its own
    try:
        threading.Timer(1.0, _thread.interrupt_main).start()
        with pytest.raises(KeyboardInterrupt):
            scope["run"]([sys.executable, "-c", program])
    finally:
        signal.signal(signal.SIGINT, before)
    assert flag.exists()
    assert not cell.exists()
