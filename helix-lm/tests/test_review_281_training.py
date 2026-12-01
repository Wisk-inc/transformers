# Copyright 2026 Nathan. Licensed under the Apache License, Version 2.0.
"""What the 2.8.1 review found in training, the evaluation and the rehearsal. Each of these failed on 2.8.0;
nothing is downloaded."""

import json
import sys
from pathlib import Path

import pytest
import torch

import helix_lm.music.failsafe as failsafe
import helix_lm.scripts.tristream_molab as molab
from helix_lm.audio import MelCodec, SpeakerEncoder
from helix_lm.audio.data import synthetic_voice, write_wave
from helix_lm.music.conversion import model_file
from helix_lm.music.tristream import TriStreamConfig, TriStreamForSinging

SR = 24000


def eval_root(tmp_path, techniques=("belting", "trill", "plain"), extra_singers=()) -> Path:
    """A run as the stages leave it, small: the tiny stand-in codec, an untrained ts-tiny model, and a few
    prepared takes of a benchmark singer (held out, so they are what the evaluation scores)."""
    root = tmp_path / "run"
    codec = MelCodec.tiny(64)
    molab.save_checkpoint({**codec.state(), "step": 1, "hours": 0.0}, root / "codec" / "codec.pt")
    config = TriStreamConfig.named("ts-tiny", frame_dim=codec.config.dim, sample_rate=SR, semantic_codebook=64,
                                   frame_rate=codec.config.frame_rate, noise_input="measured", guide_prompt=True,
                                   trunk_block=32, lookahead_frames=32, level_peak=0.95, prompt_seconds=1.0,
                                   clip_seconds=2.0)  # fmt: skip
    torch.manual_seed(0)
    model = TriStreamForSinging(config)
    speaker = SpeakerEncoder(frame_dim=codec.config.dim, embedding_dim=config.speaker_dim)
    molab.save_checkpoint({"model": model.state_dict(), "speaker": speaker.state_dict(), "step": 1, "hours": 0.0,
                           "config": dict(config.__dict__)}, root / "runs" / "ts-tiny" / "latest.pt")  # fmt: skip
    folder = root / "prepared" / "raw_vocalset"
    folder.mkdir(parents=True)
    clips = []
    for singer in ("f2", *extra_singers):
        for i, technique in enumerate(techniques):
            stem = f"{singer}_take{i}_{technique}"
            wave = 0.5 * synthetic_voice(1.6, SR, f0=180.0 + 40 * i, seed=len(clips))
            write_wave(folder / f"{stem}.vocal.wav", wave, SR)
            clips.append({"path": f"FULL/{singer}/{technique}/{stem}.wav", "accepted": True,
                          "tags": {"singer": f"vocalset/{singer}", "technique": technique, "f0_high": 300.0,
                                   "f0_low": 150.0, "accent": "unknown", "domain": "singing"}})  # fmt: skip
    (folder / "manifest.json").write_text(json.dumps({"clips": clips}))
    return root


def eval_args(root, **more):
    return molab.argparse.Namespace(root=str(root), size="ts-tiny", sample_rate=SR, eval_clips=3, no_bench=True,
                                    hf_repo="", **more)  # fmt: skip


def report_of(rounds, applied=(), fallback=None):
    """A fail-safe report: the model's own rounds as given, and a final sound that passed."""
    final = {"ok": True, "failed": [], "f0_rmse_cents": 3.0, "f0_gross": 0.0, "f0_missing": 0.0,
             "glitches": {"clicks": torch.zeros(0), "dropouts": torch.zeros(0), "ok": True},
             "buzz": {"buzz_db": 0.0}, "coherence": {"hnr_db": 20.0}, "sync": {"lag_ms": 0.0},
             "robotic": {"score": 0.1}}  # fmt: skip
    if fallback:
        final["fallback"] = fallback
    return failsafe.FailsafeReport(rounds=list(rounds), applied=list(applied), final=final, ok=True)


def own(rmse, gross, missing=0.0):
    return {"round": 2, "steps": 64, "guidance": 2.5, "ok": False, "failed": ["pitch"], "f0_rmse_cents": rmse,
            "f0_gross": gross, "f0_missing": missing, "onsets": 0.5}  # fmt: skip


def test_every_vocalset_singer_but_the_benchmark_ones_is_taught():
    # the held-out sung voices are VocalSet's five benchmark singers (docs section 17.4). The 5 % hash of
    # split_singers held out f4, m7 and m8 as well: 3 of the 15 singers that may be taught, about a fifth of the
    # singing hours of the run, were never trained on and never paired by the teacher
    from helix_lm.music.regularize import ClipTags

    names = [f"vocalset/f{i}" for i in range(1, 10)] + [f"vocalset/m{i}" for i in range(1, 12)]
    split = molab.singer_split([ClipTags(singer=n) for n in names] + [ClipTags(singer="EN_B00000_S00001")])
    assert sorted(n for n in names if split[n] == "validation") == [
        "vocalset/f2", "vocalset/f8", "vocalset/m10", "vocalset/m3", "vocalset/m5"]  # fmt: skip
    assert split["EN_B00000_S00001"] in ("train", "validation")       # speech keeps the hash: many speakers


def test_a_stop_during_the_evaluation_ends_it_before_the_next_clip(tmp_path, monkeypatch):
    # a SIGINT from the cell (or a SIGTERM from the machine) during the evaluation was answered after the last
    # clip: minutes of a GPU, past the 600 s the cell waits before it kills, and the push of the end of training
    # never came. With the benchmark left out the stage then marked itself done, as if it had not been stopped
    root = eval_root(tmp_path)
    calls = []

    def scored(model, codec, batch, sample_rate, f0_hz, **kw):
        calls.append(1)
        molab.STOP.set()                                            # the signal handler, during the first clip
        return kw["source_wave"].float().cpu().clone(), report_of([own(40.0, 0.05)])

    monkeypatch.setattr(failsafe, "synthesize_with_gates", scored)
    monkeypatch.setattr(molab, "log", lambda *parts: None)
    try:
        with pytest.raises(KeyboardInterrupt):
            molab.stage_eval(eval_args(root))
    finally:
        molab.STOP.clear()
    assert len(calls) == 1 and not (root / "markers" / "eval").exists()


def test_the_evaluation_does_not_take_the_sketch_for_the_models_singing(tmp_path, monkeypatch):
    # the loop's last rungs: the source-filter sketch, whose harmonics are the melody asked for, and the take.
    # Only the take was counted as standing in: a model that failed its gates on every clip, rescued by the
    # sketch, read "passed 1.0, pitch 3 cents" and the line saying the numbers are not the model's was not said
    root = eval_root(tmp_path)
    said = []
    sketch = "source-filter sketch rendered for the failing span"
    monkeypatch.setattr(failsafe, "synthesize_with_gates", lambda *a, **kw: (
        kw["source_wave"].float().cpu().clone(), report_of([own(90.0, 0.95)], applied=[sketch])))
    monkeypatch.setattr(molab, "log", lambda *parts: said.append(" ".join(map(str, parts))))
    molab.stage_eval(eval_args(root))
    summary = json.loads((root / "eval" / "summary.json").read_text())
    assert summary["passed"] == 1.0 and summary["own_passed"] == 0.0 and summary["handed_back"] == 0.0
    assert any("for 100% of the clips the model's singing failed its gates" in line for line in said)


def test_the_models_own_pitch_error_is_not_lowered_by_a_clip_with_no_frame_near_the_melody(tmp_path, monkeypatch):
    # the gate's fine error is 0 when no frame is within 300 cents. Averaged as a 0, a clip whose every frame is
    # far off made the mean pitch error better: "belting: pitch 0 cents with 100.0% of frames far off"
    root = eval_root(tmp_path)
    reports = iter([own(0.0, 1.0), own(40.0, 0.0), own(50.0, 0.0)])
    monkeypatch.setattr(failsafe, "synthesize_with_gates", lambda *a, **kw: (
        kw["source_wave"].float().cpu().clone(), report_of([next(reports)])))
    monkeypatch.setattr(molab, "log", lambda *parts: None)
    molab.stage_eval(eval_args(root))
    summary = json.loads((root / "eval" / "summary.json").read_text())
    assert summary["own_f0_rmse_cents"] == pytest.approx(45.0)
    assert summary["by_kind"]["belting"]["own_f0_gross"] == 1.0
    assert summary["by_kind"]["belting"]["own_f0_rmse_cents"] != 0.0     # no fine error to give, not a perfect one


def run_check(tmp_path, monkeypatch, *more) -> tuple[int, str]:
    monkeypatch.setenv("HELIX_SESSION_HOURS", "0")
    monkeypatch.setenv("HELIX_REHEARSAL_SECONDS", "1")
    monkeypatch.setenv("HELIX_FORCE_BF16", "1")
    monkeypatch.setenv("HELIX_SKIP_DISK_CHECK", "1")
    said = []
    monkeypatch.setattr(molab, "log", lambda *parts: said.append(" ".join(map(str, parts))))
    code = molab.main(["--root", str(tmp_path), "--hf-repo", "", "--emilia-hours", "0", "--skip", "vocalset",
                       "slakh2100", "--size", "ts-tiny", "--batch", "4", "--loader-mode", "thread",
                       "--loader-workers", "2", "--clip-seconds", "3", "--stage", "check", *more])  # fmt: skip
    return code, "\n".join(said)


def test_the_rehearsal_hears_a_second_voice_under_the_lead(tmp_path, monkeypatch):
    # every lesson of the paid run is to run once in the rehearsal. The second voice under the lead (a phase
    # vocoder and a resampler on the card) was left to a draw of --backing-prob, and the rehearsal on the CPU
    # never drew it; at 0.15 a step the card's rehearsal misses it too, now and then
    code, text = run_check(tmp_path, monkeypatch, "--backend", "pretrained", "--backing-prob", "0.000001")
    assert code == 0, text[-3000:]
    assert "the first lesson with a second voice under the lead" in text
    # 2.9: and the lessons of a produced lead (pitch correction, colour, a double, space) and of a voice that is
    # itself pitch-corrected, each at a share the card's run may not draw in its first steps either
    assert "the first lesson on a produced vocal" in text
    assert "the first lesson in a pitch-corrected voice" in text


def test_the_rehearsal_fails_when_training_did_not_go_on_from_its_checkpoint(tmp_path, monkeypatch):
    # the rehearsal says "saved and resumed" and checked only that latest.pt holds a step: a checkpoint that does
    # not load (set aside, and training starts again from nothing) passed as a resume
    real, seen = molab.load_checkpoint, []

    def load_checkpoint(path, device, what):
        if Path(path).name == "latest.pt" and Path(path).parent.parent.name == "runs":
            seen.append(path)
            if len(seen) == 2:                                      # the second training's start: as if unreadable
                return None
        return real(path, device, what)

    monkeypatch.setattr(molab, "load_checkpoint", load_checkpoint)
    code, text = run_check(tmp_path, monkeypatch, "--backend", "pretrained")
    assert code == 2 and "did not go on from its checkpoint" in text, text[-2000:]


def test_after_a_score_that_failed_the_last_weights_are_the_ones_used(tmp_path, monkeypatch):
    # "the score on held-out clips failed ...; left out from here on, the last weights are the ones used" - but
    # best.pt from before the failure stayed, and evaluation, the benchmark and conversion took it. From 2.9.2 one
    # failure is not the end (a passing fault); after three in a row best.pt follows the averaged weights, so
    # what the evaluation and the owner take is the last model, here and on the Hub alike
    root = eval_root(tmp_path, techniques=("belting", "plain"), extra_singers=("f1", "m1", "f4"))
    for name in ("latest.pt", "latest.json"):                       # a new run on these takes
        (root / "runs" / "ts-tiny" / name).unlink()
    import helix_lm.audio.data as audio_data

    real_read = audio_data.read_wave

    def read_wave(path, *a, **k):
        if sys._getframe(1).f_code.co_name == "score_batch" and (root / "runs" / "ts-tiny" / "best.pt").exists():
            raise OSError(f"cannot read {Path(path).name}")        # a held-out clip, after the first score
        return real_read(path, *a, **k)

    monkeypatch.setattr(audio_data, "read_wave", read_wave)
    monkeypatch.setattr(molab, "SAVE_SECONDS", 0.5)
    monkeypatch.setenv("HELIX_SESSION_HOURS", "0")
    said = []
    monkeypatch.setattr(molab, "log", lambda *parts: said.append(" ".join(map(str, parts))))
    code = molab.main(["--root", str(root), "--hf-repo", "", "--emilia-hours", "0", "--allow-cpu", "--size",
                       "ts-tiny", "--batch", "2", "--loader-mode", "thread", "--loader-workers", "1", "--backend",
                       "pretrained", "--codec-hours", "0", "--refiner-hours", "0", "--clip-seconds", "2",
                       "--train-hours", "0.004", "--val-clips", "2", "--stage", "train"])  # fmt: skip
    assert code == 0, "\n".join(said[-20:])
    assert any("1 of 3" in line for line in said)                   # counted, not given up on at once
    assert any("best.pt follows the averaged weights" in line for line in said), "\n".join(said[-30:])
    latest = torch.load(root / "runs" / "ts-tiny" / "latest.pt", map_location="cpu")
    best = torch.load(root / "runs" / "ts-tiny" / "best.pt", map_location="cpu")
    assert latest["step"] > 1 and best.get("scored") is False and best["step"] == latest["step"]
    assert model_file(root, "ts-tiny") == root / "runs" / "ts-tiny" / "best.pt"
