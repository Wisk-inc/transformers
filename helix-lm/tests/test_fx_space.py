# Copyright 2026 Nathan. Licensed under the Apache License, Version 2.0.
"""Echo, delay and long reverb on a produced vocal: detection, removal, re-application and the training batch.
Nothing is downloaded; every signal is made here."""

import math

import torch

import helix_lm.music.fx_space as P
from helix_lm.audio.data import synthetic_voice
from helix_lm.music.effects import detect_glitches

SR = 24000


def phrases(count: int = 6, seconds: float = 0.8, gap: float = 0.45, seed: int = 0) -> torch.Tensor:
    """Sung phrases on changing notes with gaps between them: what a lead line looks like to the envelope."""
    parts = []
    for i in range(count):
        f0 = 150.0 * 2 ** (((i * 5) % 12) / 12)
        parts.append(synthetic_voice(seconds, SR, f0=f0, vibrato_hz=5.5, seed=seed + i))
        parts.append(torch.zeros(int(gap * SR)))
    return torch.cat(parts)


def test_a_tempo_delay_is_read_to_a_fraction_of_a_millisecond_and_named_on_the_tempo():
    # the delay must come from the repeats, not from the pitch periods or the singer's rhythm
    x = phrases()
    params = {"delay_ms": 250.0, "level": 0.4, "feedback": 0.4, "high_cut": 4000.0, "low_cut": 300.0}
    found = P.detect_echo(P.apply_echo(x, SR, params), SR, tempo_bpm=120)
    assert found is not None
    assert abs(found["delay_ms"] - 250.0) < 0.5
    assert found["note"] == "1/8" and abs(found["sync_error_ms"]) < 0.5
    assert not found["thrown"] and found["kind"] == "delay"
    assert 0.2 < found["level"] < 0.6


def test_a_dry_voice_has_no_echo():
    # a false echo would make remove_echo carve a comb into a dry vocal
    assert P.detect_echo(phrases(seed=3), SR) is None


def test_removing_a_constant_delay_with_its_own_settings_gives_the_dry_voice_back():
    # the inverse filter must be the exact inverse of apply_echo's delay line (filtered repeats included)
    x = phrases()
    params = {"delay_ms": 473.684, "level": 0.35, "feedback": 0.5, "high_cut": 3000.0, "low_cut": 400.0}
    wet = P.apply_echo(x, SR, params)
    back = P.remove_echo(wet, SR, params)
    before = 10 * math.log10(float((wet - x).pow(2).sum() / x.pow(2).sum()))
    after = 10 * math.log10(float((back - x).pow(2).sum() / x.pow(2).sum()))
    assert before > -20 and after < -40


def test_a_throw_starts_and_ends_without_a_click_and_lands_after_the_phrase_end():
    # the send is a gate on the dry vocal: a hard gate would put a step (a click) into the repeats
    x = phrases()
    params = {"delay_ms": 600.0, "level": 0.8, "feedback": 0.45, "high_cut": 3500.0, "low_cut": 350.0,
              "thrown": True, "throw_seconds": 0.4}  # fmt: skip
    wet = P.apply_echo(x, SR, params)
    echo = wet - x
    assert float(echo.abs().max()) > 0.05  # something was thrown
    assert detect_glitches(wet, SR)["clicks"].numel() == detect_glitches(x, SR)["clicks"].numel() == 0
    # the gate itself is smooth: no step larger than a 15 ms raised-cosine ramp makes in one sample
    gate = P.throw_send(x[None], SR, 0.4)[0]
    assert float((gate[1:] - gate[:-1]).abs().max()) < 3 * math.pi / 2 / (0.015 * SR)
    # the first phrase ends at 0.8 s and its last 0.4 s are sent: the first repeat starts at 0.4 + 0.6 = 1.0 s
    assert float(echo[: int(0.95 * SR)].abs().max()) < 1e-3
    assert float(echo[int(1.0 * SR) : int(1.4 * SR)].abs().max()) > 0.05


def test_a_thrown_delay_is_taken_off_where_it_was_sent():
    x = phrases()
    params = {"delay_ms": 600.0, "level": 0.8, "feedback": 0.45, "high_cut": 3500.0, "low_cut": 350.0,
              "thrown": True, "throw_seconds": 0.4}  # fmt: skip
    wet = P.apply_echo(x, SR, params)
    back = P.remove_echo(wet, SR, params)
    left = float((back - x).pow(2).sum() / (wet - x).pow(2).sum())
    assert left < 0.2  # at least 7 dB of the throws' energy is gone (9.4 dB measured)


def test_the_send_of_a_throw_is_measured_on_phrase_ends_only():
    # remove_echo trusts the measured send: a send on the whole phrase would subtract echoes that are not there
    x = phrases()
    params = {"delay_ms": 600.0, "level": 0.8, "feedback": 0.45, "high_cut": 3500.0, "low_cut": 350.0,
              "thrown": True, "throw_seconds": 0.4}  # fmt: skip
    wet = P.apply_echo(x, SR, params)
    send = P.measure_send(wet, SR, params)
    truth = P.throw_send(x[None], SR, 0.4)[0]
    inside = truth > 0.5
    assert float(send[inside].mean()) > 0.5
    sung_not_sent = (x.abs() > 0.05) & (truth < 0.05)
    assert float(send[sung_not_sent].mean()) < 0.25


def test_remove_reverb_shortens_the_tails_and_keeps_the_phrases():
    # late-reverb suppression must take the tail in the gaps, not the voice itself
    x = phrases()
    params = {"t60": 2.5, "pre_delay": 0.02, "drr_db": 0.0, "kind": "plate"}
    wet = P.apply_reverb(x, SR, params)
    dry = P.remove_reverb(wet, SR, params)
    gaps = x.abs() < 1e-3
    gaps[: int(0.9 * SR)] = False
    tail_before = float(wet[gaps].pow(2).mean())
    tail_after = float(dry[gaps].pow(2).mean())
    assert 10 * math.log10(tail_before / tail_after) > 6
    sung = x.abs() > 0.1
    kept = 10 * math.log10(float(dry[sung].pow(2).mean()) / float(x[sung].pow(2).mean()))
    assert -3 < kept < 3


def test_apply_reverb_sets_the_direct_to_reverberant_ratio_it_is_asked_for():
    # match_reverb scales its wet path by a peak, so its ratio depends on the vocal; this one must not
    ir = P.reverb_ir(SR, [3.0, 3.0, 2.5, 1.8], pre_delay=0.03, drr_db=6.0)
    ratio = 10 * math.log10(1.0 / float(ir[1:].pow(2).sum()))
    assert abs(ratio - 6.0) < 0.01
    assert float(ir[1 : int(0.03 * SR)].abs().max()) == 0.0  # nothing before the pre-delay


def test_space_batch_leaves_clips_without_space_alone_and_keeps_the_shape():
    torch.manual_seed(0)
    waves = torch.stack([phrases(seed=s)[: 4 * SR] for s in range(4)])
    draw = torch.rand(4, P.SPACE_DRAWS, generator=torch.Generator().manual_seed(1))
    draw[0, 0], draw[0, 9] = 0.1, 0.1  # no delay, no reverb
    draw[1, 0], draw[1, 9] = 0.9, 0.1  # throws only
    draw[2, 0], draw[2, 9] = 0.5, 0.8  # a slapback and a hall
    draw[3, 0], draw[3, 9] = 0.7, 0.6  # a tempo delay and a plate
    out = P.space_batch(waves, SR, draw)
    assert out.shape == waves.shape and torch.isfinite(out).all()
    assert torch.allclose(out[0], waves[0], atol=1e-5)
    for row in (1, 2, 3):
        assert float((out[row] - waves[row]).pow(2).sum()) > 1e-3 * float(waves[row].pow(2).sum())
    assert float(out.abs().max()) <= 0.95 + 1e-6
