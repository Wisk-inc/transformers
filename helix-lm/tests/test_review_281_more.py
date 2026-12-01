# Copyright 2026 Nathan. Licensed under the Apache License, Version 2.0.
"""The rest of the 2.8.1 fixes: the pairs' mirror, the teacher once training has begun, the run's first pull, the
signal handlers, the setup stage and the cell's installs, the clip shown as a voice, the share of pair lessons,
the content units under TF32, and the swap commands. Nothing is downloaded."""

import json
import signal
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from test_review_281_lifecycle import FolderHub, pairs_on_disk, tiny_run

import helix_lm.scripts.tristream_molab as molab
from helix_lm.audio.content import full_float32, nearest_units
from helix_lm.audio.data import synthetic_voice, write_wave
from helix_lm.music import distill

SR = 24000
CELL = Path(__file__).resolve().parents[1] / "notebooks" / "tristream_molab_cell.py"


@pytest.fixture(autouse=True)
def quiet(monkeypatch):
    monkeypatch.setattr(molab, "token", lambda: None)


# ------------------------------------------------------------------------------------------- the pairs --
def test_the_plan_never_asks_for_the_same_pair_twice():
    # the plan drew voices with replacement: four takes and a few voices gave seven pairs for eight asked, since
    # a pair drawn twice is made once
    takes = [{"singer": f"s{i}", "technique": "belting", "centre": 200.0 + 30 * i} for i in range(4)]
    voices = [{"singer": f"s{i % 4}", "domain": "speech" if i % 2 else "singing", "centre": 180.0 + 25 * i}
              for i in range(8)]  # fmt: skip
    for seed in range(20):
        plan = distill.plan_pairs(takes, voices, 8, seed=seed)
        assert len(plan) == len(set(plan)) == 8, (seed, plan)
        assert all(voices[v]["singer"] != takes[s]["singer"] for s, v in plan)


def test_a_push_never_sends_fewer_pairs_than_the_hub_holds(tmp_path, monkeypatch):
    hub = FolderHub(tmp_path / "hub")
    monkeypatch.setattr(molab, "PAIRS_PER_SHARD", 2)
    monkeypatch.setattr(molab, "token", lambda: "a-token")
    monkeypatch.setattr(molab, "hub_api", lambda: hub)
    said = []
    monkeypatch.setattr(molab, "log", lambda *parts: said.append(" ".join(map(str, parts))))
    first, second = tmp_path / "first", tmp_path / "second"
    pairs_on_disk(first, 5)
    args = SimpleNamespace(hf_repo="someone/run", public=False, teacher_hours=1.0, root=str(first))
    assert molab.push_pairs(args, first)
    pairs_on_disk(second, 2, fill=200)  # a machine that has fewer, made on its own
    assert not molab.push_pairs(SimpleNamespace(**{**vars(args), "root": str(second)}), second)
    assert json.loads((hub.folder / "teacher" / "index.json").read_text())["rows"] == 5
    assert any("the Hub holds 5" in line for line in said)


def test_a_stage_with_no_pairs_still_sends_its_hours_and_its_marker(tmp_path, monkeypatch):
    # the state went to the Hub only with a pair: a stage that made none (no voices to pair) was done again on
    # every new machine
    hub = FolderHub(tmp_path / "hub")
    monkeypatch.setattr(molab, "token", lambda: "a-token")
    monkeypatch.setattr(molab, "hub_api", lambda: hub)
    monkeypatch.setattr(molab, "log", lambda *parts: None)
    root = tmp_path / "run"
    (root / "teacher").mkdir(parents=True)
    (root / "teacher" / "state.json").write_text(json.dumps({"hours": 0.0, "exhausted": True}))
    (root / "teacher" / "manifest.json").write_text(json.dumps({"pairs": [], "made": 0}))
    molab.mark(root, "teacher")
    args = SimpleNamespace(hf_repo="someone/run", public=False, teacher_hours=1.0, root=str(root))
    assert molab.push_pairs(args, root)
    assert {"teacher/index.json", "teacher/state.json", "teacher/manifest.json", "markers/teacher"} <= hub.files()
    there = tmp_path / "there"
    molab.pull_pairs(args, there, hub.files(), hub.fetch(there / "hf"))
    assert json.loads((there / "teacher" / "state.json").read_text())["exhausted"] is True


def test_a_download_of_the_pairs_is_tried_again_before_the_stage_waits(tmp_path, monkeypatch):
    hub = FolderHub(tmp_path / "hub")
    monkeypatch.setattr(molab, "PAIRS_PER_SHARD", 2)
    monkeypatch.setattr(molab, "token", lambda: "a-token")
    monkeypatch.setattr(molab, "hub_api", lambda: hub)
    monkeypatch.setattr(molab, "log", lambda *parts: None)
    monkeypatch.setattr(molab.time, "sleep", lambda seconds: None)
    first = tmp_path / "first"
    pairs_on_disk(first, 5)
    args = SimpleNamespace(hf_repo="someone/run", public=False, teacher_hours=1.0, root=str(first))
    assert molab.push_pairs(args, first)
    second = tmp_path / "second"
    there = SimpleNamespace(**{**vars(args), "root": str(second)})
    fetch, cuts = hub.fetch(second / "hf"), []

    def cut_twice(name):
        if name.endswith(".tar") and len(cuts) < 2:
            cuts.append(name)
            raise OSError("connection reset")
        return fetch(name)

    assert molab.pull_pairs(there, second, hub.files(), cut_twice) == 5
    assert len(cuts) == 2 and there._pairs_not_pulled is False


def test_no_pairs_are_made_once_the_singing_model_has_trained(tmp_path, monkeypatch):
    # more teacher hours asked for on a later start sent the run back to the teacher halfway through training
    said = []
    monkeypatch.setattr(molab, "log", lambda *parts: said.append(" ".join(map(str, parts))))
    root = tmp_path / "run"
    (root / "runs" / "ts-tiny").mkdir(parents=True)
    (root / "runs" / "ts-tiny" / "latest.pt").write_bytes(b"a checkpoint")
    args = SimpleNamespace(root=str(root), size="ts-tiny", teacher_hours=2.0)

    def never(device):
        raise AssertionError("the converter was loaded")

    monkeypatch.setattr(molab, "new_teacher", never)
    molab.stage_teacher(args)
    assert molab.done(root, "teacher") and molab.complete(root, "teacher", args)
    assert any("has trained already" in line for line in said)


def test_a_short_voice_is_played_again_to_the_prompts_length(tmp_path, monkeypatch):
    # a voice of three seconds was padded to six with silence: half of what the converter heard as the voice
    # was no voice at all
    monkeypatch.setattr(molab, "log", lambda *parts: None)
    monkeypatch.setattr(molab, "SESSION", molab.session().__class__(None))
    monkeypatch.setenv("HELIX_SKIP_DISK_CHECK", "1")
    args = tiny_run(tmp_path, teacher_prompt_seconds=6.0)
    heard = []
    real = distill.StandInTeacher.convert

    def listen(self, source, prompt, *rest, **more):
        heard.append(prompt.clone())
        return real(self, source, prompt, *rest, **more)

    monkeypatch.setattr(distill.StandInTeacher, "convert", listen)
    molab.stage_teacher(args)
    assert heard
    for prompt in heard:
        assert prompt.shape[-1] == 6 * SR
        quiet = prompt[:, -2 * SR :].abs().amax(-1)  # the last two seconds of each voice shown
        assert bool((quiet > 0.05).all()), quiet


# ---------------------------------------------------------------------------------------------- training --
def test_a_clip_is_shown_as_its_own_voice_only_when_its_singer_has_no_other():
    g = torch.Generator().manual_seed(0)
    assert {molab.another_clip([3, 7], 3, g) for _ in range(50)} == {7}
    assert molab.another_clip([3], 3, g) == 3
    assert molab.another_clip([], 3, g) is None
    assert {molab.another_clip([3, 7, 9], None, g) for _ in range(80)} == {3, 7, 9}


def test_few_pairs_are_a_small_share_of_the_batches():
    assert molab.pair_share(0.4, 0) == 0.0
    assert molab.pair_share(0.4, 4) == pytest.approx(0.4 * 4 / molab.PAIRS_FOR_FULL_SHARE)
    assert molab.pair_share(0.4, molab.PAIRS_FOR_FULL_SHARE) == molab.pair_share(0.4, 40000) == 0.4


def test_a_resumed_optimizer_keeps_its_moments_and_its_step_counters_on_the_cpu():
    from helix_lm.optim import build_optimizer
    from helix_lm.optim.muon import unwrap_optimizers

    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.LayerNorm(8), torch.nn.Linear(8, 2))
    optimizer = build_optimizer(net, "muon", lr=1e-3, weight_decay=0.05)
    for _ in range(2):
        net(torch.randn(4, 8)).pow(2).mean().backward()
        optimizer.step()
        optimizer.zero_grad()
    fresh = build_optimizer(net, "muon", lr=1e-3, weight_decay=0.05)
    molab.restore_optimizer(fresh, optimizer.state_dict(), "test")
    steps = [slot["step"] for inner in unwrap_optimizers(fresh) for slot in inner.state.values() if "step" in slot]
    assert steps and all(not torch.is_tensor(s) or s.device.type == "cpu" for s in steps)
    assert all(float(s) == 2 for s in steps)


def test_the_content_units_are_found_in_full_float32_whatever_the_program_set():
    before = torch.backends.cuda.matmul.allow_tf32, torch.get_float32_matmul_precision()
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        with full_float32():
            assert torch.backends.cuda.matmul.allow_tf32 is False
            assert torch.get_float32_matmul_precision() == "highest"
        assert torch.backends.cuda.matmul.allow_tf32 is True and torch.get_float32_matmul_precision() == "high"
        features, centres = torch.randn(2, 50, 16), torch.randn(10, 16)
        codes = nearest_units(features, centres)
        exact = (features.double()[..., None, :] - centres.double()).pow(2).sum(-1).argmin(-1)
        assert torch.equal(codes, exact) and torch.get_float32_matmul_precision() == "high"
    finally:
        torch.backends.cuda.matmul.allow_tf32 = before[0]
        torch.set_float32_matmul_precision(before[1])


# ----------------------------------------------------------------------------------------- the program --
def quick_program(monkeypatch, setup):
    for name in ("hub_push", "gpu_max"):
        monkeypatch.setattr(molab, name, lambda *a, **k: None)
    monkeypatch.setattr(molab, "STAGES", ("setup", "swap"))
    monkeypatch.setattr(molab, "stage_setup", setup)
    monkeypatch.setattr(molab.time, "sleep", lambda seconds: None)
    monkeypatch.setenv("HELIX_SESSION_HOURS", "0")


def test_the_runs_first_pull_is_tried_again_and_a_run_never_starts_from_an_older_state(tmp_path, monkeypatch):
    said, pulls, ran = [], [], []
    monkeypatch.setattr(molab, "log", lambda *parts: said.append(" ".join(map(str, parts))))
    quick_program(monkeypatch, lambda args: ran.append(1) or molab.mark(Path(args.root), "setup"))

    def cut(args):
        pulls.append(1)
        raise OSError("connection reset by peer")

    monkeypatch.setattr(molab, "hub_pull", cut)
    assert molab.main(["--root", str(tmp_path / "a"), "--hf-repo", "someone/run"]) == 4
    assert len(pulls) == molab.PULL_TRIES and not ran
    assert any("could not be pulled" in line for line in said)
    pulls.clear()

    def twice(args):
        pulls.append(1)
        if len(pulls) <= 2:
            raise OSError("connection reset by peer")

    monkeypatch.setattr(molab, "hub_pull", twice)
    assert molab.main(["--root", str(tmp_path / "b"), "--hf-repo", "someone/run"]) == 0
    assert len(pulls) == 3 and ran


def test_the_program_gives_back_the_signal_handlers_it_found(tmp_path, monkeypatch):
    # main() called from a notebook left its own Ctrl-C handler in the kernel after it returned
    monkeypatch.setattr(molab, "log", lambda *parts: None)
    quick_program(monkeypatch, lambda args: molab.mark(Path(args.root), "setup"))
    monkeypatch.setattr(molab, "hub_pull", lambda args: None)

    def mine(signum, frame):
        return None

    before = signal.signal(signal.SIGINT, mine)
    try:
        assert molab.main(["--root", str(tmp_path), "--hf-repo", ""]) == 0
        assert signal.getsignal(signal.SIGINT) is mine
    finally:
        signal.signal(signal.SIGINT, before)


def test_the_setup_stage_does_not_bring_a_new_torch_with_the_separator(tmp_path, monkeypatch):
    # demucs pulls a torchaudio, and that pulls the torch it was built for: the machine's own torch, made for
    # its GPU, was replaced in the middle of the run
    import importlib.util

    monkeypatch.setattr(molab, "log", lambda *parts: None)
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec",
                        lambda name, *a: None if name in ("demucs", "torchaudio") else real(name, *a))  # fmt: skip
    installs = []
    monkeypatch.setattr(subprocess, "run", lambda command, **k: installs.append(command))
    molab.stage_setup(SimpleNamespace(root=str(tmp_path)))
    assert not [c for c in installs if "demucs" in c]


def test_the_cell_installs_helix_lm_without_extras_and_holds_the_cards_torch():
    # 2.9.2: the run separates nothing, so the separator (and the torchaudio it needs) is not installed at all;
    # the install of helix-lm holds this machine's torch where it is (a constraint), and never asks uv to upgrade
    # every package; the fallback to the source is a commit, not a branch that moves on
    cell = CELL.read_text()
    assert "helix-lm[music]" not in cell
    assert 'f"helix-lm=={HELIX}"' in cell
    assert 'run(PIP + ["demucs"])' not in cell and "torchaudio==" not in cell
    assert 'held.write_text(f"torch=={TORCH}\\n")' in cell and 'PIP += ["-c", str(held)]' in cell
    assert '"--upgrade", f"helix-lm' not in cell and "@claude/" not in cell


# --------------------------------------------------------------------------------------------- the swap --
def test_a_swap_from_a_folder_without_a_model_stops_and_says_so(tmp_path, capsys):
    from helix_lm.cli import main

    song, voice = tmp_path / "song.wav", tmp_path / "voice.wav"
    write_wave(song, synthetic_voice(1.0, SR, f0=220.0), SR)
    write_wave(voice, synthetic_voice(1.0, SR, f0=150.0), SR)
    base = ["music", "swap", str(song), str(voice), "--sample-rate", str(SR), "--out", str(tmp_path / "out.wav")]
    with pytest.raises(SystemExit, match="no trained model"):
        main([*base, "--root", str(tmp_path / "empty")])
    with pytest.raises(SystemExit, match="octave, free, none"):
        main([*base, "--key", "a fifth"])
    assert not (tmp_path / "out.wav").exists()


def test_the_programs_swap_stage_checks_the_key_and_the_model_first(tmp_path, monkeypatch):
    import helix_lm.music.separation as separation

    said = []
    monkeypatch.setattr(molab, "log", lambda *parts: said.append(" ".join(map(str, parts))))
    monkeypatch.setattr(separation, "try_pretrained", lambda *a, **k: None)  # nothing fetched
    song, voice = tmp_path / "song.wav", tmp_path / "voice.wav"
    args = SimpleNamespace(song=str(song), reference=str(voice), key="nan", root=str(tmp_path), size="ts-tiny")
    molab.stage_swap(args)                  # 2.9.2: a file that is not there is said first, before anything loads
    assert "--song" in said[-1] and "is not a file" in said[-1]
    for path in (song, voice):
        write_wave(path, synthetic_voice(0.5, SR), SR)
    molab.stage_swap(args)                  # (a note on the separator may come first: one is not always installed)
    assert "is not octave, free, none" in said[-1]
    args.key = "octave"
    molab.stage_swap(args)
    assert "no trained model" in said[-1]


def test_the_singing_benchmark_leaves_out_a_singers_spoken_take(tmp_path):
    # VocalSet has each singer reading the words too: the benchmark scored that take as singing
    from helix_lm.bench.data import vocalset

    for name in ("f2_row_spoken.wav", "f2_arpeggios_belt_a.wav", "m3_scales_vibrato_e.wav"):
        write_wave(tmp_path / name, synthetic_voice(0.2, SR), SR)
    assert sorted(item.path.name for item in vocalset.items(tmp_path)) == ["f2_arpeggios_belt_a.wav",
                                                                           "m3_scales_vibrato_e.wav"]


# ------------------------------------------------------------------------------------------- the gates --
def test_a_clip_that_ends_loud_and_begins_quiet_has_no_dropout_but_a_hole_in_the_middle_does():
    # the level "20 ms before" was a circular shift: the loud end of a clip came round to its quiet start, and a
    # faithful copy of 3 of 71 real takes failed the glitch gate at its first sample
    from helix_lm.music.effects import detect_glitches

    t = torch.arange(SR) / SR
    note = 0.3 * torch.sin(2 * torch.pi * 220 * t)
    clip = torch.cat([torch.zeros(SR // 5), note])
    assert detect_glitches(clip, SR)["dropouts"].numel() == 0
    holed = torch.cat([note[: SR // 2], torch.zeros(SR // 10), note[: SR // 2]])
    assert detect_glitches(holed, SR)["dropouts"].numel() > 0


def test_a_click_the_take_has_at_the_same_moment_is_not_held_against_the_output():
    from helix_lm.music.artifacts import clicks_of_its_own
    from helix_lm.music.effects import detect_glitches

    g = torch.Generator().manual_seed(0)
    t = torch.arange(SR) / SR
    take = 0.2 * torch.sin(2 * torch.pi * 180 * t) + 0.01 * torch.randn(SR, generator=g)
    take[12000] += 0.4  # a sharp transient of the performance itself
    copy = take.clone()
    found = detect_glitches(copy, SR)
    assert found["clicks"].numel() and not found["ok"]
    kept = clicks_of_its_own(found, copy, take, SR)
    assert kept["clicks"].numel() == 0 and kept["ok"] and kept["the_takes_own"] == found["clicks"].numel()
    smooth = take.clone()
    smooth[12000] -= 0.4  # the take without it: the output's click is its own
    assert clicks_of_its_own(found, copy, smooth, SR)["clicks"].numel() == found["clicks"].numel()
