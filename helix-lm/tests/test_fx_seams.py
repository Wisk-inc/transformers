# Copyright 2026 Nathan. Licensed under the Apache License, Version 2.0.
"""Seamless joins (2.9): every place the conversion cuts, pastes, fades or switches audio. Each test names the
seam it guards against; nothing is downloaded."""

import math

import torch

from helix_lm.music import effects, failsafe, longform, seams

SR = 24000


def voice(seconds: float = 2.0, hz: float = 220.0, seed: int = 0) -> torch.Tensor:
    """A harmonic voice with a slow vibrato and a little breath noise."""
    g = torch.Generator().manual_seed(seed)
    t = torch.arange(int(seconds * SR)) / SR
    f0 = hz * 2 ** (0.3 / 12 * torch.sin(2 * math.pi * 5 * t))
    phase = 2 * math.pi * torch.cumsum(f0 / SR, 0)
    out = sum((0.5 / k) * torch.sin(k * phase + 0.3 * k) for k in range(1, 16))
    return 0.3 * out / out.abs().max() + 0.003 * torch.randn(t.numel(), generator=g)


def level(x: torch.Tensor) -> float:
    return 10 * math.log10(float(x.double().pow(2).mean()) + 1e-12)


def jump(x: torch.Tensor, pos: int, reach: int = 48) -> float:
    """The largest sample step near ``pos`` over the RMS step around it."""
    d = (x[1:] - x[:-1]).abs()
    around = torch.cat([d[pos - 480 : pos - reach], d[pos + reach : pos + 480]])
    return float(d[pos - reach : pos + reach].max() / around.pow(2).mean().sqrt())


def test_the_fade_law_keeps_the_level_of_copies_and_of_unrelated_renders():
    # an equal-gain fade between two unrelated renders dips 3 dB in its middle; equal power bulges 3 dB on copies
    g = torch.Generator().manual_seed(0)
    a, b = torch.randn(48000, generator=g), torch.randn(48000, generator=g)
    for rho, x, y in ((0.0, a, b), (1.0, a, a)):
        out_gain, in_gain = seams.fade_gains(48000, rho)
        mixed = x * out_gain + y * in_gain
        for s in range(0, 48000, 4800):
            assert abs(level(mixed[s : s + 4800]) - level(x[s : s + 4800])) < 0.5
    o, i = seams.fade_gains(100, 0.5)
    assert torch.allclose(o.pow(2) + i.pow(2) + o * i, torch.ones(100), atol=1e-5)
    assert float(o[0]) == 1.0 and float(i[-1]) == 1.0


def test_two_renders_a_millisecond_apart_are_lined_up_before_they_are_faded():
    # a crossfade of two renders 0.75 ms apart is a comb with notches every 1.3 kHz across the whole fade
    x = voice(1.0)
    lag, peak = seams.best_lag(x, seams.shift(x, 18), 48)
    assert lag == 18 and peak > 0.99
    assert seams.best_lag(x, seams.shift(x, -7), 48)[0] == -7


def test_a_splice_cuts_in_the_gap_between_two_notes_and_keeps_the_level():
    # a long fade across a held vowel is heard as a phasey swell; the gap between notes hides the cut
    a, b = voice(1.0), voice(1.0, seed=1)
    a[10000:12400] *= 0.01
    b[10000:12400] *= 0.01
    joined, info = seams.splice(a, seams.shift(b, 10), SR, fade_ms=40.0, max_shift_ms=2.0)
    assert 10000 <= info["cut"] <= 12400 and info["lag"] == -10
    assert joined.shape == a.shape and abs(level(joined) - level(a)) < 0.5


def test_a_long_render_keeps_its_level_through_every_join_and_its_place_on_the_grid():
    # longform.render_long fades 1 s of two renders with a different phase by equal gain: about -3 dB at the joins
    source = voice(9.0)
    g = torch.Generator().manual_seed(3)

    def synth(start, end):  # each chunk 0-1 ms late, a new noise floor: what a model's second draw gives
        seg = source[start * 256 : end * 256]
        late = int(torch.randint(0, 24, (), generator=g))
        return seams.shift(seg, late) + 0.003 * torch.randn(seg.numel(), generator=g)

    total = source.numel() // 256
    out = longform.render_long(synth, total, 256, 300, 80, sample_rate=SR)
    assert out.shape == (total * 256,)
    for s in range(0, out.numel() - 4800, 2400):
        assert abs(level(out[s : s + 4800]) - level(source[s : s + 4800])) < 1.0
    lag = seams.best_lag(source[: out.numel()], out, 240)[0]
    assert 0 <= lag <= 24  # never further off the grid than one chunk's own shift


def test_a_hole_in_a_held_note_is_bridged_without_a_jump_at_either_edge():
    # 2.8: effects.repair_glitches copied the 30 ms before a dropout from its start: a jump where the copy begins
    x = voice(1.0)
    y = x.clone()
    y[12000:12360] = 0.0
    report = effects.detect_glitches(y, SR)
    assert report["dropouts"].numel() > 0
    fixed = effects.repair_glitches(y, SR, report)
    for edge in (12000, 12360):
        assert jump(fixed, edge) < jump(x, edge) + 1.0  # no step beyond what the voice itself makes there
    err = (fixed[11950:12410] - x[11950:12410]).pow(2).mean() / x[11950:12410].pow(2).mean()
    assert float(err) < 0.2  # within 7 dB of the note that was there (the old repair: about 4 dB off it)


def test_a_note_cut_dead_is_let_go_and_a_click_is_taken_out():
    # an abrupt end is a click in itself; the old repair also stepped over the same span once per sample
    x = voice(1.0)
    y = x.clone()
    y[15000:] = 0.0
    y[6000] += 0.7
    fixed = effects.repair_glitches(y, SR)
    assert jump(fixed, 15000) < jump(x, 15000) + 1.0 and jump(fixed, 6000) < jump(x, 6000) + 1.0
    assert float(fixed[15000 + 720 :].abs().max()) < 1e-3  # the release is 30 ms; after it, silence (less the DC)
    assert seams.runs(torch.tensor([5, 6, 7, 40, 41, 90]), 10) == [(5, 8), (40, 42), (90, 91)]


def test_a_span_switched_to_a_rerender_keeps_its_level_through_the_switch():
    # failsafe.crossfade_in fades a re-render with a new phase in by equal gain over 10 ms: a dip at each edge
    x = voice(1.0)
    size = 1 << 15
    spec = torch.fft.rfft(x, size)
    w = torch.linspace(0, math.pi, spec.numel())
    patch = torch.fft.irfft(spec * torch.exp(1j * 3.0 * torch.sin(7 * w)), size)[: x.numel()]  # a new phase
    span = torch.zeros(25, dtype=torch.bool)
    span[10:18] = True
    out = failsafe.crossfade_in(x, patch, span, SR, 25.0)
    for s in range(0, x.numel() - 480, 240):
        assert abs(level(out[s : s + 480]) - level(x[s : s + 480])) < 1.0


def test_a_gate_switches_softly():
    gate = seams.smooth_gate(torch.cat([torch.zeros(1000), torch.ones(1000)]), SR, 20.0)
    assert float((gate[1:] - gate[:-1]).max()) < 2.5 / (0.02 * SR)  # no step steeper than a 20 ms raised cosine


def test_the_band_is_ducked_without_a_step_and_without_a_loop_over_samples():
    # effects.duck drops the band 3 dB in 10 ms at every onset of the voice (a pump), one sample at a time
    band = 0.2 * torch.ones(3 * SR)
    vocal = torch.zeros(3 * SR)
    vocal[SR : 2 * SR] = voice(1.0)
    out = effects.duck(band, vocal, SR, 3.0)
    gain = 20 * torch.log10(out / band)
    assert float(gain.min()) < -2.5 and float(gain[: SR // 2].min()) > -0.01
    assert float((gain[240:] - gain[:-240]).abs().max()) < 1.0  # under 1 dB per 10 ms


def test_a_stream_cut_while_it_sounds_ends_on_a_fade():
    x = voice(0.5)
    y = seams.taper_end(x, SR, 30.0)
    assert float(y[-1].abs()) < 1e-6 and torch.equal(y[: -720], x[: -720])
    plan = longform.plan_chunks(1000, 300, 80)
    assert plan[0] == (0, 300) and all(b[0] == a[1] - 80 for a, b in zip(plan, plan[1:], strict=False))
