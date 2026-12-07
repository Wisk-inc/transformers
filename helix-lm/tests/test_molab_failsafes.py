# Copyright 2026 Nathan. Licensed under the Apache License, Version 2.0.
"""What keeps a paid run of the TriStream program from being wasted: a dryness check that keeps real recordings,
licences as their publishers state them, a guard against losses that are not numbers, a backup of every
checkpoint, a push that is checked, a stop that saves, a preflight that refuses a machine without a GPU, and a
rehearsal of every training stage."""

import json
import math
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import helix_lm.scripts.tristream_molab as molab
from helix_lm.audio.data import write_wave
from helix_lm.music import prepare_cache
from helix_lm.music.analysis import decay_fall, reverb_time
from helix_lm.music.data import measure_clip
from helix_lm.music.regularize import align_frames, augment_batch, is_dry_enough, shift_timbre

SR = 24000


def held_note(seconds: float = 1.2, f0: float = 220.0, gap: float = 0.4) -> torch.Tensor:
    """A note with harmonics up to 6 kHz, held, then stopped within 10 ms, then silence."""
    t = torch.arange(int(seconds * SR)) / SR
    wave = sum(torch.sin(2 * math.pi * f0 * k * t) / k for k in range(1, 28))
    edge = int(0.01 * SR)
    wave[:edge] *= torch.linspace(0, 1, edge)
    wave[-edge:] *= torch.linspace(1, 0, edge)
    return 0.2 * torch.cat([wave, torch.zeros(int(gap * SR))])


def in_a_room(wave: torch.Tensor, decay: float) -> torch.Tensor:
    """``wave`` with a noise tail of ``decay`` seconds that carries as much energy as the direct sound."""
    g = torch.Generator().manual_seed(0)
    n = int(1.5 * decay * SR)
    tail = torch.randn(n, generator=g) * torch.exp(-6.908 * torch.arange(n) / SR / decay)
    tail = tail / tail.pow(2).sum().sqrt()
    tail[0] += 1.0
    size = 1 << (wave.numel() + n).bit_length()
    return torch.fft.irfft(torch.fft.rfft(wave, size) * torch.fft.rfft(tail, size), size)[: wave.numel() + n]


def test_a_voice_that_stops_is_dry_a_room_is_not_and_a_held_note_cannot_be_told():
    song = torch.cat([held_note(1.0, 220.0), held_note(0.8, 330.0), held_note(1.2, 262.0)])
    assert reverb_time(song, SR) < 0.35 and is_dry_enough(song, SR)[0]
    hall = in_a_room(song, 1.5)
    assert reverb_time(hall, SR) > 0.6 and not is_dry_enough(hall, SR)[0]
    assert reverb_time(in_a_room(song, 0.3), SR) < reverb_time(in_a_room(song, 0.8), SR) < reverb_time(hall, SR)
    # the measure before 2.6.1 timed the fall after each onset: a note held to the last sample never falls, and
    # read as seconds of room. Now a clip without a stop says so, and is not turned away
    t = torch.arange(3 * SR) / SR
    vibrato = 0.2 * torch.sin(2 * math.pi * 220 * t) * (1 + 0.3 * torch.sin(2 * math.pi * 6 * t))
    assert decay_fall(vibrato, SR)[1] == 0 and reverb_time(vibrato, SR) == 0.0 and is_dry_enough(vibrato, SR)[0]


def test_a_studio_set_is_never_turned_away_for_its_room(tmp_path):
    wet = in_a_room(torch.cat([held_note(1.0, 220.0), held_note(1.0, 330.0)]), 1.5)
    write_wave(tmp_path / "take.wav", 0.9 * wet / wet.abs().max(), SR)
    quiet = lambda *_: None  # noqa: E731
    gated = measure_clip(tmp_path / "take.wav", tmp_path / "a", SR, "s", analysis=False, log=quiet)
    assert not gated.accepted and "not dry" in gated.reason
    trusted = measure_clip(tmp_path / "take.wav", tmp_path / "b", SR, "s", analysis=False, log=quiet, gate=False,
                           technique="belting")  # fmt: skip
    assert trusted.accepted and trusted.reason == "" and trusted.tags["dry"] is False
    assert trusted.tags["technique"] == "belting"


def test_a_record_made_under_an_older_rule_is_measured_again(tmp_path):
    record = {"path": str(tmp_path / "a.wav"), "seconds": 1.0, "tags": {}, "analysis": {}, "f0_path": "",
              "accepted": False, "reason": "not dry enough (reverb 4.00s)"}  # fmt: skip
    saved = prepare_cache.save_record(tmp_path, record)
    assert prepare_cache.load_record(tmp_path, Path(record["path"])) == record
    data = json.loads(saved.read_text())
    del data["rule"]  # as helix-lm 2.6.0 and before wrote it
    saved.write_text(json.dumps(data))
    assert prepare_cache.load_record(tmp_path, Path(record["path"])) is None


def test_a_batch_is_augmented_in_one_go_and_says_which_clips_it_changed():
    waves = torch.stack([held_note(1.0, 200.0 + 40 * i) for i in range(12)])
    out, chosen = augment_batch(waves, SR, prob=1.0, generator=torch.Generator().manual_seed(3), return_chosen=True)
    assert out.shape == waves.shape and bool(torch.isfinite(out).all()) and float(out.abs().max()) <= 0.951
    assert bool(chosen.all()) and int(((out - waves).abs().amax(-1) > 1e-4).sum()) >= 8
    assert torch.equal(augment_batch(waves, SR, prob=0.0), waves)
    half, picked = augment_batch(waves, SR, prob=0.5, generator=torch.Generator().manual_seed(5), return_chosen=True)
    assert 0 < int(picked.sum()) < 12 and torch.equal(half[~picked], waves[~picked])
    again = augment_batch(waves, SR, prob=0.5, generator=torch.Generator().manual_seed(5), return_chosen=True)[1]
    assert torch.equal(picked, again)                              # a seed repeats the choices
    small = augment_batch(waves, SR, generator=torch.Generator().manual_seed(3), max_points=1 << 17)
    assert small.shape == waves.shape and bool(torch.isfinite(small).all())   # row chunks give the same shape


def test_a_shifted_clip_is_shorter_and_its_frames_come_back_onto_the_time_line():
    waves = torch.stack([held_note(1.0, 220.0), held_note(1.0, 330.0)])
    assert shift_timbre(waves, 1.0) is waves
    faster = shift_timbre(waves, 1.25)
    assert faster.shape == (2, round(waves.shape[-1] / 1.25))
    frames = torch.arange(80).float()[None, :, None]              # frame j of the faster clip holds the number j
    lined = align_frames(frames, 100, 1.25)
    assert lined.shape == (1, 100, 1) and float(lined[0, 50, 0]) == 40.0 and float(lined[0, 99, 0]) == 79.0
    assert torch.equal(align_frames(frames, 60, 1.0)[0, :, 0], torch.arange(60).float())


def test_a_step_that_is_not_a_number_is_skipped_then_bf16_is_dropped_then_the_stage_stops(monkeypatch):
    monkeypatch.setenv("HELIX_FORCE_BF16", "1")
    said = []
    monkeypatch.setattr(molab, "log", lambda *parts: said.append(" ".join(map(str, parts))))
    watch = molab.Watch("codec", torch.device("cpu"))
    assert watch.bf16 and watch.ok(torch.tensor(1.5)) and watch.bad == 0
    assert not watch.ok(torch.tensor(float("nan"))) and watch.skipped == 1
    assert watch.ok(torch.tensor(2.0)) and watch.bad == 0          # one bad step is forgotten after a good one
    for _ in range(molab.BAD_STEPS_LIMIT // 2):
        assert not watch.ok(torch.tensor(float("inf")))
    assert not watch.bf16 and any("full precision" in line for line in said)
    with pytest.raises(RuntimeError, match="not a number"):
        for _ in range(molab.BAD_STEPS_LIMIT):
            watch.ok(torch.tensor(float("nan")))


def test_weights_that_are_not_numbers_are_found_before_a_save():
    net = torch.nn.BatchNorm1d(4)
    assert molab.all_finite(net)
    net.running_mean[1] = float("nan")                             # a buffer, as a codebook's running average is
    assert not molab.all_finite(net)
    lin = torch.nn.Linear(2, 2)
    with torch.no_grad():
        lin.weight[0, 0] = float("inf")
    assert not molab.all_finite(torch.nn.Linear(2, 2), lin)


def test_the_checkpoint_before_becomes_the_backup_and_a_torn_file_falls_back_to_it(tmp_path, monkeypatch):
    monkeypatch.setattr(molab, "log", lambda *_: None)
    path = tmp_path / "runs" / "latest.pt"
    backup = molab.backup_of(path)
    assert backup.name == "latest.backup.pt"
    for step, hours in ((1, 0.5), (2, 1.0)):
        molab.save_checkpoint({"step": step, "hours": hours, "w": torch.ones(3) * step}, path)
    assert molab.checkpoint_meta(backup)["step"] == 1              # the first save became the backup
    for step, hours in ((3, 1.5), (4, 3.0)):
        molab.save_checkpoint({"step": step, "hours": hours, "w": torch.ones(3) * step}, path)
    assert molab.checkpoint_meta(backup)["step"] == 1              # under two hours behind: the backup stays
    molab.save_checkpoint({"step": 5, "hours": 3.5, "w": torch.ones(3) * 5}, path)
    assert molab.checkpoint_meta(backup)["step"] == 4 and molab.checkpoint_meta(path)["step"] == 5
    assert molab.load_checkpoint(path, torch.device("cpu"), "test")["step"] == 5
    path.write_bytes(b"cut short")                                 # the newest file does not load
    state = molab.load_checkpoint(path, torch.device("cpu"), "test")
    assert state["step"] == 4 and float(state["w"][0]) == 4.0
    assert molab.checkpoint_meta(path)["step"] == 4 and torch.load(path)["step"] == 4   # the backup took its place
    assert path.with_name("latest.pt.unreadable").exists()
    assert molab.load_checkpoint(tmp_path / "none.pt", torch.device("cpu"), "test") is None
    names = [remote for _, remote in molab.checkpoint_files(tmp_path, "ts-tiny")]
    assert "checkpoints/runs/ts-tiny/latest.backup.pt" in names and "checkpoints/codec/codec.backup.pt" in names


class FakeHub:
    """The calls a push makes, with the sizes the Hub would list afterwards."""

    def __init__(self, shrink: int = 0, gate: threading.Event | None = None) -> None:
        self.shrink, self.gate, self.commits, self.squashed, self.read = shrink, gate, [], 0, {}

    def create_repo(self, *args, **kwargs):
        pass

    def create_commit(self, repo, operations, commit_message):
        if self.gate is not None:
            self.gate.wait(10)
        for op in operations:
            source = op.path_or_fileobj
            self.read[op.path_in_repo] = source if isinstance(source, bytes) else Path(source).read_bytes()
        self.commits.append(commit_message)

    def get_paths_info(self, repo, paths):
        sizes = {p: len(self.read[p]) - self.shrink for p in paths if p in self.read}
        return [SimpleNamespace(path=p, size=size, lfs=None) for p, size in sizes.items()]

    def hf_hub_download(self, repo, name, local_dir, **kwargs):  # the push reads the Hub's sidecars first
        path = Path(local_dir) / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(self.read[name])
        return str(path)

    def super_squash_history(self, repo):
        self.squashed += 1


def push_args(root: Path) -> SimpleNamespace:
    return SimpleNamespace(root=str(root), hf_repo="me/model", size="ts-tiny", public=False, no_squash=False,
                           push_every_hours=1.0, speech_share_start=0.5, speech_share_end=0.1)  # fmt: skip


def test_a_push_is_checked_before_the_history_is_squashed(tmp_path, monkeypatch):
    monkeypatch.setattr(molab, "log", lambda *_: None)
    monkeypatch.setattr(molab, "token", lambda: "hf_x")
    molab.save_checkpoint({"step": 7, "hours": 1.0, "w": torch.ones(100)}, tmp_path / "codec" / "codec.pt")
    short = FakeHub(shrink=10)                                     # the Hub lists fewer bytes than the disk holds
    monkeypatch.setattr(molab, "hub_api", lambda: short)
    assert molab.hub_push(push_args(tmp_path), force=True) is False
    assert short.commits and short.squashed == 0 and molab.LAST_PUSH == 0.0
    whole = FakeHub()
    monkeypatch.setattr(molab, "hub_api", lambda: whole)
    assert molab.hub_push(push_args(tmp_path), force=True) is True
    assert whole.squashed == 1 and "checkpoints/codec/codec.pt" in whole.read and "README.md" in whole.read
    assert json.loads(whole.read["checkpoints/codec/codec.json"])["step"] == 7


def test_a_scheduled_push_runs_in_the_background_on_a_snapshot(tmp_path, monkeypatch):
    monkeypatch.setattr(molab, "log", lambda *_: None)
    monkeypatch.setattr(molab, "token", lambda: "hf_x")
    monkeypatch.setattr(molab, "LAST_PUSH", 0.0)
    path = tmp_path / "codec" / "codec.pt"
    molab.save_checkpoint({"step": 1, "hours": 0.1, "w": torch.ones(50)}, path)
    first = path.read_bytes()
    gate = threading.Event()
    hub = FakeHub(gate=gate)
    monkeypatch.setattr(molab, "hub_api", lambda: hub)
    args = push_args(tmp_path)
    try:
        assert molab.hub_push(args) is True and molab.PUSHING is not None and molab.PUSHING.is_alive()
        molab.save_checkpoint({"step": 2, "hours": 0.2, "w": torch.zeros(5000)}, path)   # training goes on
        assert molab.hub_push(args) is False                       # one push at a time; the schedule holds too
        gate.set()
        molab.finish_push()
        assert hub.read["checkpoints/codec/codec.pt"] == first     # the upload read the file as it was
        assert hub.squashed == 1 and not (tmp_path / "push").exists() and molab.PUSHING is None
        assert molab.hub_push(args) is False                       # under an hour since the last push
        assert molab.hub_push(args, force=True) is True and len(hub.read["checkpoints/codec/codec.pt"]) > len(first)
    finally:
        gate.set()
        molab.finish_push()


def test_licences_are_read_from_the_publisher_and_non_commercial_sets_are_left_out():
    by = [{"name": "a.zip", "licence": "cc-by-4.0"}]
    nc = [{"name": "a.zip", "licence": "cc-by-nc-sa-4.0"}]
    assert molab.licence_problem(by, False) is None and molab.licence_problem([{"name": "a.zip"}], False) is None
    assert "not for commercial use" in molab.licence_problem(nc, False) and molab.licence_problem(nc, True) is None
    assert "no derivatives" in molab.licence_problem([{"licence": "cc-by-nd-4.0"}], True)
    # since 2.9.7 GTSinger (CC BY-NC-SA 4.0) is one of the non-commercial sets a run can be told to train on,
    # and since 2.9.8 the two ACE sets (CC BY-NC 4.0), which are taken only with hours of them asked for
    # and since 2.9.9 M4Singer and OpenSinger (CC BY-NC-SA), each one archive of its authors'
    assert set(molab.NONCOMMERCIAL_SOURCES) == {"dagstuhl-choirset", "esmuc", "gtsinger", "m4singer", "opensinger",
                                                "ace-opencpop", "ace-kising"}  # fmt: skip
    assert not set(molab.NONCOMMERCIAL_SOURCES) & set(molab.CLEAN_SOURCES)
    args = SimpleNamespace(skip=[], emilia_hours=0.0)
    assert molab.wanted_sources(Path("."), args) == ["vocalset"]
    args.train_on_noncommercial = True
    assert molab.wanted_sources(Path("."), args) == ["vocalset", "dagstuhl-choirset", "esmuc", "gtsinger",
                                                     "m4singer", "opensinger"]  # fmt: skip
    from helix_lm.music.data import MUSIC_SOURCES

    listed = {s.name: s for s in MUSIC_SOURCES}
    assert not listed["dagstuhl-choirset"].commercial_ok and not listed["esmuc"].commercial_ok
    assert not listed["gtsinger"].commercial_ok
    assert not listed["ace-opencpop"].commercial_ok and not listed["ace-kising"].commercial_ok
    assert listed["vocalset"].commercial_ok


def test_speech_archives_are_counted_by_what_one_holds():
    assert [molab.emilia_shards(h) for h in (0, 1, 68, 69, 150, 300)] == [0, 1, 1, 2, 3, 5]


def test_vocalset_names_give_the_singer_and_the_technique():
    path = Path("raw/vocalset/extracted/VocalSet/FULL/female1/arpeggios/belt/f1_arpeggios_belt_c_a.wav")
    assert molab.vocalset_singer(path) == "vocalset/f1" and molab.vocalset_technique(path) == "belting"
    typo = Path("FULL/female2/arpeggios/vibrado/f2_arpeggios_vibrado_a.wav")       # as the set spells it
    assert molab.vocalset_technique(typo) == "vibrato"
    assert molab.vocalset_technique(Path("FULL/male10/scales/lip_trill/m10_scales_lip_trill_e.wav")) == "lip_trill"
    assert molab.vocalset_singer(Path("m10_scales_lip_trill_e.wav")) == "vocalset/m10"


def test_a_machine_without_a_gpu_is_refused_before_anything_is_trained(tmp_path, monkeypatch):
    monkeypatch.delenv("HELIX_ALLOW_CPU", raising=False)
    monkeypatch.setenv("HELIX_SESSION_HOURS", "0")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    said = []
    monkeypatch.setattr(molab, "log", lambda *parts: said.append(" ".join(map(str, parts))))
    with pytest.raises(molab.CheckFailed, match="no GPU"):
        molab.train_device(SimpleNamespace())
    assert molab.train_device(SimpleNamespace(allow_cpu=True)).type == "cpu"
    code = molab.main(["--root", str(tmp_path), "--hf-repo", "", "--emilia-hours", "0", "--skip", "vocalset",
                       "slakh2100", "--retries", "5", "--retry-wait", "0"])  # fmt: skip
    assert code == 2 and not (tmp_path / "markers" / "check").exists()
    assert sum("no GPU is visible" in line for line in said) >= 1
    assert not any("attempt" in line for line in said)             # stopped at once, not tried again


def test_a_stop_signal_ends_the_loops_and_a_second_one_stops_at_once(tmp_path, monkeypatch):
    monkeypatch.setattr(molab, "log", lambda *_: None)
    monkeypatch.setenv("HELIX_SESSION_HOURS", "0")
    monkeypatch.setattr(molab, "SESSION", None)
    budget = molab.Budget(1.0)
    try:
        assert molab.keep_going(budget, tmp_path) and not molab.should_stop()
        molab.on_stop_signal(15, None)
        assert molab.STOP.is_set() and not molab.keep_going(budget, tmp_path) and molab.should_stop()
        with pytest.raises(KeyboardInterrupt):                     # after the stage saved: the run ends
            molab.stop_if_session_ends(SimpleNamespace(hf_repo=""), "codec")
        molab.on_stop_signal(2, None)       # the same stop a moment later (a notebook's interrupt reaches the group
        assert molab.STOP.is_set()          # and the cell passes it on): one stop, the step still ends and saves
        molab.STOP_AT[0] -= 10.0
        with pytest.raises(KeyboardInterrupt):                     # asked again seconds later: at once
            molab.on_stop_signal(15, None)
    finally:
        molab.STOP.clear()
    (tmp_path / "stop").write_text("")
    assert molab.stop_asked(tmp_path) and not molab.keep_going(budget, tmp_path)


def test_the_environment_is_set_before_the_hub_library_is_loaded(tmp_path, monkeypatch):
    for name in ("HF_HOME", "HF_XET_HIGH_PERFORMANCE", "PYTORCH_CUDA_ALLOC_CONF"):
        monkeypatch.delenv(name, raising=False)
    molab.set_environment(tmp_path)
    import os

    assert os.environ["HF_HOME"] == str(tmp_path / "hf") and os.environ["HF_XET_HIGH_PERFORMANCE"] == "1"
    monkeypatch.setenv("HF_HOME", "/elsewhere")
    molab.set_environment(tmp_path)
    assert os.environ["HF_HOME"] == "/elsewhere"                   # a value already set is left alone


def test_a_rate_limit_is_waited_out_as_long_as_the_server_asks():
    import urllib.error

    limited = urllib.error.HTTPError("u", 429, "Too Many Requests", {"Retry-After": "7"}, None)
    assert molab.retry_after(limited) == 7.0
    assert molab.retry_after(urllib.error.HTTPError("u", 429, "x", {"Retry-After": "9999"}, None)) == 300.0
    assert molab.retry_after(urllib.error.HTTPError("u", 404, "x", {}, None)) == 0.0
    assert molab.retry_after(OSError("cut")) == 0.0


def test_the_rehearsal_runs_every_training_stage_saves_and_resumes(tmp_path, monkeypatch):
    monkeypatch.setenv("HELIX_SESSION_HOURS", "0")
    monkeypatch.setenv("HELIX_REHEARSAL_SECONDS", "1")
    monkeypatch.setenv("HELIX_FORCE_BF16", "1")                    # the casts a GPU run makes, made on the CPU
    monkeypatch.setenv("HELIX_SKIP_DISK_CHECK", "1")
    said = []
    monkeypatch.setattr(molab, "log", lambda *parts: said.append(" ".join(map(str, parts))))
    code = molab.main(["--root", str(tmp_path), "--hf-repo", "", "--emilia-hours", "0", "--skip", "vocalset",
                       "slakh2100", "--size", "ts-tiny", "--batch", "4", "--loader-mode", "thread",
                       "--loader-workers", "2", "--clip-seconds", "4", "--teacher", "none", "--backend", "own",
                       "--stage", "check"])  # fmt: skip
    text = "\n".join(said)
    assert code == 0, text[-3000:]
    assert "every training stage ran, saved and resumed" in text and "resumed at step" in text
    assert "44 clips accepted" in text                             # the made-up voices pass the dryness check
    assert (tmp_path / "markers" / "check").exists() and not (tmp_path / "rehearsal").exists()
    assert molab.CODEC_DISC_AFTER == 5000 * 96                     # the schedule is put back after the rehearsal
