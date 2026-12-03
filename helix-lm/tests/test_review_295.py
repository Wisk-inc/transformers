# Copyright 2026 Nathan. Licensed under the Apache License, Version 2.0.
"""The review of 2.9.4: a run that goes on under another loss scores best.pt again, the sampler is picked by how it
sounds, depth takes a stereo voice sample whole, the strength holds through the fail-safe loop's climb, a converter
built by hand keeps the loop's own sampler."""

import math

import pytest
import torch

import helix_lm.scripts.tristream_molab as molab
from helix_lm.music.listen import Heard, better, sounds_better


def test_the_scores_of_two_loss_recipes_are_told_apart():
    old = molab.scoring_recipe({"time_sampling": "logit_normal"})  # a checkpoint from before 2.9.4
    assert old == ("logit_normal", 0, 1.0)
    assert molab.scoring_recipe({}) == old
    new = molab.scoring_recipe({"time_sampling": "uniform", "low_bands": 41, "low_band_weight": 2.0})
    assert new == ("uniform", 41, 2.0) and new != old
    # bands without a weight, or a weight without bands, count nothing: the same loss as none at all
    assert molab.scoring_recipe({"time_sampling": "uniform", "low_bands": 41, "low_band_weight": 1.0}) == (
        "uniform", 0, 1.0)
    assert molab.scoring_recipe({"time_sampling": "uniform", "low_bands": 0, "low_band_weight": 2.0}) == (
        "uniform", 0, 1.0)


def test_a_run_that_goes_on_under_another_loss_scores_best_pt_again(tmp_path, monkeypatch):
    from test_review_293 import tiny_run, train

    said = []
    monkeypatch.setattr(molab, "log", lambda *parts: said.append(" ".join(map(str, parts))))
    monkeypatch.setattr(molab, "SAVE_SECONDS", 0.5)
    monkeypatch.setenv("HELIX_SESSION_HOURS", "0")
    root = tiny_run(tmp_path)
    assert train(root, 0.002, "--flow-times", "logit_normal", "--low-band-weight", "1") == 0, "\n".join(said[-20:])
    run = root / "runs" / "ts-tiny"
    first = torch.load(run / "latest.pt", map_location="cpu")
    assert molab.scoring_recipe(first["config"]) == ("logit_normal", 0, 1.0)
    said.clear()
    assert train(root, float(first["hours"]) + 0.004) == 0, "\n".join(said[-20:])  # the 2.9.4 defaults
    assert any("best.pt is scored again first" in line for line in said), "\n".join(said)
    assert any("with this run's loss" in line or "the next score is the best" in line for line in said)
    after = torch.load(run / "latest.pt", map_location="cpu")
    assert molab.scoring_recipe(after["config"])[0] == "uniform"
    # the same recipe again: nothing to score again
    said.clear()
    assert train(root, float(after["hours"]) + 0.004) == 0, "\n".join(said[-20:])
    assert not any("scored again first" in line for line in said)


def heard(margin_voice, clarity, lost, alive=0.2):
    return Heard(margin_voice, 0.70, clarity, lost, [], 1.0, 1.1, alive)


def test_a_sampler_is_kept_for_how_it_sounds_with_the_voice_as_a_guard():
    old = heard(0.80, 9.0, 0.13)
    clearer = heard(0.80, 11.0, 0.10)  # the same voice, clearer, fewer notes lost
    assert sounds_better(clearer, old) and not better(clearer, old)  # the weights' rule would never take it
    assert sounds_better(heard(0.795, 9.1, 0.10), old)  # fewer notes lost is enough
    assert not sounds_better(heard(0.78, 11.0, 0.10), old)  # but not for 0.02 of the voice
    assert not sounds_better(heard(0.80, 11.0, 0.14), old)  # nor clearer with more notes lost
    assert not sounds_better(heard(0.80, 8.5, 0.05), old)  # nor fewer notes lost and noisier
    assert not sounds_better(heard(0.80, 11.0, 0.10, alive=0.5), old)  # nor flatter or wavier
    assert not sounds_better(heard(0.80, math.nan, 0.10), old)


def tiny_converter():
    from test_voice_style import tiny_converter as make

    return make()


def test_depth_reads_a_stereo_voice_sample_as_one_voice(monkeypatch):
    from helix_lm.audio.data import synthetic_voice
    from helix_lm.music.style import VoiceStyle

    sr = 24000
    conv = tiny_converter()
    heard_lengths = []
    monkeypatch.setattr(conv, "embed", lambda wave, rate, robust=True: heard_lengths.append(tuple(wave.shape)) or
                        torch.zeros(1, conv.model.config.speaker_dim))  # fmt: skip
    vocal = 0.5 * synthetic_voice(1.0, sr, f0=220.0)
    f0 = torch.full((int(float(conv.codec.config.frame_rate)),), 220.0)
    mono = 0.5 * synthetic_voice(1.5, sr, f0=180.0, seed=2)
    stereo = torch.stack([mono, 0.8 * mono])
    VoiceStyle(depth=1.0).apply(conv)
    conv.convert(vocal, f0, torch.zeros(1, conv.model.config.speaker_dim), sr, reference=stereo)
    assert len(heard_lengths[-1]) == 1  # one voice, not two channels laid end to end
    assert 1.15 * mono.numel() < heard_lengths[-1][0] < 1.25 * mono.numel()


def test_the_strength_holds_through_the_fail_safe_loops_climb_and_a_hand_built_converter_keeps_its_sampler(
    monkeypatch,
):
    import helix_lm.music.failsafe as failsafe
    from helix_lm.audio.data import synthetic_voice
    from helix_lm.music.conversion import Converter
    from helix_lm.music.inputs import gates_for
    from helix_lm.music.style import VoiceStyle

    sr = 24000
    seen = []

    def gated(model, codec, batch, sample_rate, f0_hz, **kw):
        seen.append(kw["gates"])
        return torch.zeros(sample_rate), failsafe.FailsafeReport(ok=True)

    monkeypatch.setattr(failsafe, "synthesize_with_gates", gated)
    conv = tiny_converter()
    conv.gates = gates_for(conv.model.config)
    vocal = 0.5 * synthetic_voice(1.0, sr, f0=220.0)
    f0 = torch.full((int(float(conv.codec.config.frame_rate)),), 220.0)
    VoiceStyle(strength=0.0).apply(conv)
    conv.convert(vocal, f0, torch.zeros(1, conv.model.config.speaker_dim), sr)
    assert seen[-1].guidance == pytest.approx(1.0) and seen[-1].guidance_step == pytest.approx(0.0)
    # by hand: the model and the gates, no converter_from_state, no style
    plain = Converter(conv.model, conv.codec, conv.speaker_encoder, gates=gates_for(conv.model.config))
    plain.convert(vocal, f0, torch.zeros(1, conv.model.config.speaker_dim), sr)
    assert seen[-1].temperature == failsafe.Gates().temperature and seen[-1].finish_at == failsafe.Gates().finish_at


def test_liveliness_reads_a_wave_wherever_it_is():
    from helix_lm.audio.data import synthetic_voice
    from helix_lm.bench.metrics.liveliness import liveliness_metrics

    wave = synthetic_voice(2.0, 24000)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = liveliness_metrics(wave.to(device), wave, 24000)
    assert abs(out["top_movement_ratio"] - 1.0) < 1e-5
