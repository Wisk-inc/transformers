# Copyright 2026 Nathan. Licensed under the Apache License, Version 2.0.
"""Tests for the colour family of vocal_fx (fx_color): saturation, band limits, compression, the gate between
lines and the tracker's fundamental. Synthetic voices only: deterministic, no files, no network."""

import math

import pytest
import torch

import helix_lm.music.fx_color as P

SR = 24000


def voice(seconds=2.0, f0=150.0, vibrato=0.3, seed=0, sr=SR, swell_db=0.0):
    """A sung vowel: a glottal pulse train (harmonics in cosine phase falling 9 dB an octave, up to the top of the
    band), a 5.5 Hz vibrato, a little breath noise, and a crescendo of ``swell_db`` over the note."""
    g = torch.Generator().manual_seed(seed)
    t = torch.arange(int(seconds * sr)) / sr
    pitch = f0 * 2 ** (vibrato / 12 * torch.sin(2 * math.pi * 5.5 * t))
    phase = 2 * math.pi * torch.cumsum(pitch, 0) / sr
    x = torch.zeros_like(t)
    for k in range(1, int(sr / 2 / f0)):
        alive = (k * pitch < sr / 2 - 500).float()
        x = x + alive * torch.cos(k * phase) / k**1.5
    x = x + 0.002 * torch.randn(t.shape, generator=g)
    x = x * 10 ** (swell_db * (t / seconds - 1) / 20)
    return x / x.abs().max() * 0.8


def lines(sr=SR, seed=0):
    """Three sung lines of 0.8 s with a 60 ms /s/ before each, 0.6 s apart, and the clean line mask (10 ms)."""
    g = torch.Generator().manual_seed(seed)
    parts, mask = [torch.zeros(int(0.5 * sr))], [torch.zeros(50, dtype=torch.bool)]
    for k in range(3):
        hiss = P.band_limit(torch.randn(int(0.06 * sr), generator=g), sr, 3000, 9000, 4, 4) * 0.08
        sung = voice(0.8, 140.0 + 40 * k, seed=k, sr=sr)
        fade = torch.linspace(0, 1, int(0.03 * sr))
        sung[: fade.numel()] *= fade
        sung[-fade.numel() :] *= fade.flip(0)
        parts += [hiss, sung, torch.zeros(int(0.6 * sr))]
        mask += [torch.ones(6, dtype=torch.bool), torch.ones(80, dtype=torch.bool), torch.zeros(60, dtype=torch.bool)]
    return torch.cat(parts), torch.cat(mask)


# ------------------------------------------------------------------------------------------ dynamics --
def test_compressor_gain_attack_and_release_follow_their_settings():
    """The vectorised compressor (a running maximum for the release, a moving mean for the attack) must build a
    reduction over ``attack`` frames and let it go at ``release`` dB a frame: a loop-free version that got either
    wrong would pump or not compress at all."""
    level = torch.full((1, 200), -40.0)
    level[0, 50:100] = 0.0  # 40 dB over a -40 dB threshold... the threshold is -20: 20 dB over
    gr = P.compressor_gain(level, torch.tensor([-20.0]), torch.tensor([10.0]), torch.tensor([10.0]),
                           torch.tensor([1.0]), knee_db=0.0)[0]  # fmt: skip
    assert float(gr[:50].abs().max()) < 1e-4
    assert abs(float(gr[59]) - 18.0) < 1e-3  # 20 dB over at 10:1 is 18 dB, reached after the 10-frame attack
    assert 0.0 < float(gr[52]) < float(gr[56]) < 18.0  # and built up on the way
    # after the level drops, the reduction falls by 1 dB a frame (smoothed by the attack's mean)
    assert abs(float(gr[110] - gr[111]) - 1.0) < 1e-3
    assert float(gr[140:].abs().max()) < 1e-4


def test_compress_brings_the_quiet_line_up_by_the_reduction():
    """Heavy compression with make-up gain keeps the loud line where it was and lifts what is quieter: that is
    what pulls breaths and bleed up between lines. A 30 dB step must shrink to a few dB at 20:1 with the threshold
    24 dB under the loud level."""
    x = torch.cat([voice(1.0), voice(1.0, seed=1) * 10 ** (-30 / 20)])
    y = P.compress(x, SR, 20.0, 24.0, 1.0, 80.0)
    loud = lambda s: 20 * math.log10(float(s.pow(2).mean().sqrt()))  # noqa: E731
    before = loud(x[: SR - 2400]) - loud(x[SR + 4800 :])
    after = loud(y[: SR - 2400]) - loud(y[SR + 4800 :])
    assert before == pytest.approx(30.0, abs=0.5)
    assert after < 10.0
    assert abs(loud(y[: SR - 2400]) - loud(x[: SR - 2400])) < 2.0  # the make-up gain brought the line back


def test_brickwall_never_passes_the_ceiling_and_never_clips():
    """The look-ahead limiter: nothing over the ceiling, and the shape of the wave kept (no flat tops)."""
    x = voice(1.0) * 3.0
    y = P.brickwall(x[None], SR, 0.9)[0]
    assert float(y.abs().max()) <= 0.9 + 1e-6
    gain = y / x.where(x.abs() > 1e-3, torch.ones_like(x))
    gain = gain[x.abs() > 1e-3]
    assert float(gain.max()) <= 1.0 + 1e-5  # it only turns down
    assert float((y.abs() > 0.8995).float().mean()) < 0.01  # peaks touch the ceiling, they do not sit on it


# ---------------------------------------------------------------------------------------- augmentation --
def test_color_batch_keeps_shape_level_and_its_seed():
    """The training colour: same shape, finite, under 0.95 of full scale, the same result for the same draw, and
    rows that are not chosen are returned untouched (the clean share of a batch must stay clean)."""
    waves = torch.stack([voice(1.5, 120 + 40 * k, seed=k) for k in range(6)])
    draw = torch.rand(6, P.COLOR_DRAWS, generator=torch.Generator().manual_seed(4))
    draw[:, 0] = 0.1
    draw[0, 0] = 0.99  # not chosen at prob 0.5
    a = P.color_batch(waves, SR, draw, prob=0.5)
    assert a.shape == waves.shape and bool(torch.isfinite(a).all())
    assert float(a.abs().max()) <= 0.95 + 1e-5
    assert torch.equal(a[0], waves[0])
    # without the compressor's leftovers (clicks and breaths are drawn on the device) a draw repeats exactly
    draw[:, 1] = 0.9
    torch.testing.assert_close(P.color_batch(waves, SR, draw), P.color_batch(waves, SR, draw))


def test_color_batch_covers_every_colour():
    """Each branch must do what it says on the heard input: compression narrows the level range, a hard clip
    flattens the peaks, the telephone band-pass removes what is under its corner and over its top."""
    x = torch.cat([voice(1.0), voice(1.0, seed=1) * 0.05])[None]
    d = torch.full((1, P.COLOR_DRAWS), 0.99)
    d[0, 0] = 0.0
    squash = d.clone()
    squash[0, 1], squash[0, 2], squash[0, 3] = 0.0, 1.0, 1.0  # ratio 20, 24 dB deep
    y = P.color_batch(x, SR, squash)[0]
    step = lambda s: 20 * math.log10(float(s[: SR - 2400].pow(2).mean().sqrt() / s[SR + 4800 :].pow(2).mean().sqrt()))  # noqa: E731
    assert step(y) < step(x[0]) - 10.0
    clip = d.clone()
    clip[0, 6], clip[0, 7], clip[0, 8] = 0.0, 0.5, 1.0  # a hard clip, 12 dB
    y = P.color_batch(x, SR, clip)[0]
    assert float((y.abs() > 0.999 * y.abs().max()).float().mean()) > 0.01
    phone = d.clone()
    phone[0, 13], phone[0, 14], phone[0, 15] = 0.0, 0.5, 0.5
    y = P.color_batch(x, SR, phone)[0]
    spec = torch.fft.rfft(y).abs().pow(2)
    freqs = torch.fft.rfftfreq(y.numel(), 1 / SR)
    low = spec[(freqs > 100) & (freqs < 160)].sum() / spec.sum()
    high = spec[freqs > 6000].sum() / spec.sum()
    assert float(low) < 1e-3 and float(high) < 1e-4


# ------------------------------------------------------------------------------------------- detect --
def test_detect_color_leaves_a_dry_voice_alone():
    """A dry voice with its fundamental in place must not be called saturated, band-limited or compressed:
    every false call puts a colour on the converted vocal that the original never had."""
    d = P.detect_color(voice(3.0, swell_db=18.0), SR)
    assert not d["saturated"] and not d["high_pass"] and not d["low_pass"] and not d["compressed"]


def test_detect_color_finds_a_telephone_and_a_clip():
    """A 400 Hz to 3 kHz band-pass on a 150 Hz voice is a telephone, with corners near the real ones; a 12 dB
    hard clip is clipped."""
    phone = P.band_limit(voice(3.0, swell_db=18.0), SR, 400.0, 3000.0, 6.0, 6.0)
    d = P.detect_color(phone, SR)
    assert d["telephone"] and d["high_pass"] and d["low_pass"]
    assert 250.0 < d["low_hz"] < 700.0 and 2000.0 < d["high_hz"] < 4500.0
    clipped = P.saturate(voice(3.0, swell_db=18.0)[None], torch.tensor([2]), torch.tensor([12.0]))[0]
    d = P.detect_color(clipped, SR)
    assert d["saturated"] and d["clipped"] > P.CLIP_SHARE


def test_apply_color_puts_the_measured_colour_back():
    """What detect_color measured on a coloured vocal, put on the dry one by apply_color, must measure the same:
    the band, the drive, the level range (to a few dB), and no step anywhere (one gain curve, one filter)."""
    dry = torch.cat([voice(1.5, swell_db=12.0), voice(1.5, f0=180.0, seed=1) * 0.2])
    coloured = P.band_limit(P.compress(dry, SR, 12.0, 20.0), SR, 350.0, 3200.0, 6.0, 6.0)
    want = P.detect_color(coloured, SR)
    got = P.detect_color(P.apply_color(dry, SR, want), SR)
    assert got["telephone"] == want["telephone"]
    assert abs(got["range_db"] - want["range_db"]) < 4.0
    out = P.apply_color(dry, SR, want)
    assert float((out[1:] - out[:-1]).abs().max()) < 0.5


# --------------------------------------------------------------------------------------------- gate --
def test_quiet_between_lines_cuts_the_gaps_and_keeps_every_onset():
    """The gate before conversion: what compression lifted between the lines (here a hiss bed and clicks 25 dB
    under the lines) must go down by most of the depth, and the lines, with the /s/ before each and the tail
    after it, must keep their gain."""
    clean, mask = lines()
    g = torch.Generator().manual_seed(1)
    bed = P.band_limit(torch.randn(clean.shape, generator=g), SR, 200.0, 6000.0, 2.0, 2.0)
    bed = bed / bed.pow(2).mean().sqrt() * float(clean[mask.repeat_interleave(SR // 100)[: clean.numel()]].pow(2).mean().sqrt()) * 10 ** (-25 / 20)  # noqa: E501
    heard = clean + bed
    out, gain = P.quiet_between_lines(heard, SR, return_gain=True)
    t = min(gain.numel(), mask.numel())
    gain, mask = gain[:t], mask[:t]
    # the gate holds 60 ms before a line and 200 ms after it, then releases over 120 ms
    far = ~P._grow(mask[None], 16, 40)[0]
    assert int(far.sum()) > 50
    assert float(gain[mask].min()) > -0.5  # every line frame, the /s/ included, at full gain
    assert float(gain[far].max()) < -15.0  # the gaps, 160 ms before and 400 ms after any line, well down
    assert float((gain[1:] - gain[:-1]).abs().max()) < 12.0  # ramps, not steps, at 10 ms frames


def test_quiet_between_lines_does_not_chatter_in_a_line():
    """A line with a short pause (100 ms) must stay open across it: a gate that closes for a pause makes a
    pumping hole in the line."""
    a, b = voice(0.8), voice(0.8, f0=170.0, seed=2)
    x = torch.cat([torch.zeros(SR // 2), a, torch.zeros(SR // 10), b, torch.zeros(SR // 2)])
    x = x + 0.001 * torch.randn(x.shape, generator=torch.Generator().manual_seed(0))
    _, gain = P.quiet_between_lines(x, SR, return_gain=True)
    pause = slice(130, 140)
    assert float(gain[pause].min()) > -0.5


# ----------------------------------------------------------------------------------------- tracker --
def test_restore_fundamental_gives_the_tracker_back_a_low_voice():
    """A telephone high-pass over a man's fundamental: the tracker must still read his pitch after
    restore_fundamental (and the result must not move the pitch of a voice whose fundamental is still there)."""
    from helix_lm.audio.yin import yin_f0

    low = voice(2.0, f0=110.0, vibrato=0.0)
    phone = P.band_limit(low, SR, 450.0, 3000.0, 8.0, 8.0)
    fixed = P.restore_fundamental(phone, SR, 450.0)
    f = yin_f0(fixed[None], SR, 100.0, centre=0.5)[0][20:-20]
    voiced = f[f > 0]
    assert voiced.numel() > 0.9 * f.numel()
    assert float((1200 * torch.log2(voiced / 110.0)).abs().median()) < 20.0
    high = voice(2.0, f0=330.0, vibrato=0.0)
    f = yin_f0(P.restore_fundamental(high, SR, 300.0)[None], SR, 100.0, centre=0.5)[0][20:-20]
    assert float((1200 * torch.log2(f[f > 0] / 330.0)).abs().median()) < 20.0
