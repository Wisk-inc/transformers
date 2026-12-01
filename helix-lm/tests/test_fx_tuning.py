# Copyright 2026 Nathan. Licensed under the Apache License, Version 2.0.
"""Hard tuning: the detector, the waveform corrector, its batch form for training, the natural melody made from a
staircase, and the tracker clean-up. Synthetic signals only; nothing is downloaded."""

import math

import torch

from helix_lm.audio.yin import yin_f0
from helix_lm.music.effects import detect_glitches
from helix_lm.music.fx_tuning import (
    clean_snaps,
    detect_tuning,
    hard_tune,
    hard_tune_batch,
    natural_f0,
    tune_target,
)
from helix_lm.music.humanize import humanize

SR = 24000
RATE = 93.75


def cents(f0):
    return torch.where(f0 > 0, 1200 * torch.log2(f0.clamp(min=1.0) / 440.0), torch.zeros_like(f0))


def staircase(notes, rate=RATE, offset=0.0, noise=1.0, seed=0):
    """A tracked hard-tuned line: (midi, seconds) notes, each flat on a grid ``offset`` cents off A440 with a
    tracker's noise of ``noise`` cents; a midi of None is a rest."""
    g = torch.Generator().manual_seed(seed)
    parts = []
    for midi, seconds in notes:
        n = int(round(seconds * rate))
        if midi is None:
            parts.append(torch.zeros(n))
        else:
            c = (midi - 69) * 100 + offset + noise * torch.randn(n, generator=g)
            parts.append(440.0 * torch.pow(2.0, c / 1200))
    return torch.cat(parts)


def voice(seconds=2.4, seed=0):
    """A voice with fixed formants (a pulse train through two resonances at 700 and 1200 Hz): three notes sung
    20-25 cents off the grid with a 6 Hz vibrato of 20 cents (inside one note), joined by a 60 ms glide, and a
    noise burst (a consonant) in a gap. Returns the wave and its pitch at RATE (frame centres), 0 where unvoiced."""
    g = torch.Generator().manual_seed(seed)
    n = int(seconds * SR)
    t = torch.arange(n) / SR
    plan = [(0.0, 0.7, 57.25), (0.7, 1.4, 60.25), (1.6, 2.4, 62.2)]   # (start, end, midi off the grid)
    midi = torch.full((n,), float("nan"))
    for start, end, m in plan:
        midi[(t >= start) & (t < end)] = m
    # glide between the first two notes (they touch), vibrato everywhere
    glide = (t >= 0.67) & (t < 0.73)
    midi[glide] = 57.25 + (60.25 - 57.25) * ((t[glide] - 0.67) / 0.06)
    voiced = ~midi.isnan()
    hz = 440.0 * torch.pow(2.0, (midi.nan_to_num(69.0) - 69) / 12 + 0.2 / 12 * torch.sin(2 * math.pi * 6 * t))
    phase = 2 * math.pi * torch.cumsum(hz / SR, 0)
    wave = torch.zeros(n)
    for k in range(1, 40):  # harmonics under 8 kHz, each as loud as the two formants make it at its frequency
        f = k * hz
        gain = 1 / (1 + ((f - 700) / 90) ** 2) + 0.6 / (1 + ((f - 1200) / 110) ** 2) + 0.02
        wave = wave + torch.where(f < 8000, gain / math.sqrt(k), torch.zeros_like(f)) * torch.sin(k * phase)
    fade = torch.zeros(n)
    for start, end, _ in [(0.0, 1.4, 0), (1.6, 2.4, 0)]:
        inside = (t >= start) & (t < end)
        edge = torch.minimum(t - start, end - t).clamp(min=0)
        fade[inside] = (edge[inside] / 0.01).clamp(max=1)
    wave = wave * fade
    burst = (t >= 1.45) & (t < 1.55)
    wave = wave / wave.abs().max() * 0.5
    wave[burst] += 0.05 * torch.randn(int(burst.sum()), generator=g)
    centres = ((torch.arange(int(seconds * RATE)) + 0.5) / RATE * SR).long().clamp(max=n - 1)
    f0 = torch.where(voiced[centres], hz[centres], torch.zeros(centres.numel()))
    return wave, f0


# ------------------------------------------------------------------------------------------ detection --
def test_the_detector_reads_a_hard_tuned_line_and_its_grid():
    # a staircase 17 cents above A440 in C major: the grid, the flatness and the key are read back
    line = staircase([(60, 0.3), (62, 0.25), (64, 0.3), (65, 0.2), (67, 0.4), (None, 0.2), (64, 0.3), (60, 0.5)],
                     offset=17.0)  # fmt: skip
    found = detect_tuning(line, RATE)
    assert found is not None and found["confidence"] > 0.9
    assert abs(found["offset_cents"] - 17.0) < 1.0
    assert found["flatness_cents"] < 2.0
    assert set(found["scale"]) <= {0, 2, 4, 5, 7, 9, 11}
    # at 25 frames a second too (the rate capture_effects tracks at)
    coarse = staircase([(60, 0.3), (62, 0.25), (64, 0.3), (65, 0.2), (67, 0.4), (64, 0.3), (60, 0.5)], rate=25.0)
    assert detect_tuning(coarse, 25.0) is not None


def test_the_detector_does_not_fire_on_a_sung_line_or_on_one_held_note():
    # a humanized line (glides, vibrato, drift) is natural singing; one perfectly flat note has no grid to tell
    notes = [(60, 0.0, 0.4), (62, 0.4, 0.7), (64, 0.7, 1.2), (65, 1.2, 1.5), (67, 1.5, 2.3), (64, 2.5, 3.2)]
    sung = humanize(notes, fine_rate=RATE, seed=3)["f0_hz"]
    assert detect_tuning(sung, RATE) is None
    assert detect_tuning(staircase([(64, 2.0)], noise=0.5), RATE) is None
    assert detect_tuning(torch.zeros(300), RATE) is None


# ------------------------------------------------------------------------------------------ the shifter --
def test_hard_tune_puts_a_sung_voice_on_the_notes_without_clicks_or_a_chipmunk():
    # guards: the corrector must land every voiced frame on the nearest note (the vibrato gone), leave the
    # consonant exactly as it was, add no clicks at the snaps or the voicing edges, and keep the formants
    wave, f0 = voice()
    out = hard_tune(wave, SR, f0, RATE)
    assert out.shape == wave.shape and bool(torch.isfinite(out).all())
    got = yin_f0(out[None], SR, RATE, centre=0.5)[0][: f0.numel()]
    c = cents(got)
    note = torch.round(c / 100) * 100
    steady = (f0 > 0) & (got > 0)
    edge = torch.zeros_like(steady)
    for s in ((cents(f0)[1:] - cents(f0)[:-1]).abs() > 60).nonzero().flatten().tolist():
        edge[max(0, s - 3) : s + 4] = True
    for s in ((f0[1:] > 0) != (f0[:-1] > 0)).nonzero().flatten().tolist():
        edge[max(0, s - 3) : s + 4] = True
    off = (c - note).abs()[steady & ~edge]
    assert float(off.median()) < 2.0 and float(off.quantile(0.95)) < 8.0
    before = (cents(yin_f0(wave[None], SR, RATE, centre=0.5)[0][: f0.numel()]) % 100)[steady & ~edge]
    assert float(torch.minimum(before, 100 - before).median()) > 15.0   # it was off the grid before
    # the consonant, 20 ms or more from any voiced frame, is the input sample for sample
    t = torch.arange(wave.numel()) / SR
    assert torch.equal(out[(t > 1.425) & (t < 1.575)], wave[(t > 1.425) & (t < 1.575)])
    assert detect_glitches(out, SR)["clicks"].numel() <= detect_glitches(wave, SR)["clicks"].numel()

    def envelope(x):
        spec = torch.stft(x, 1024, 256, window=torch.hann_window(1024), return_complex=True).abs()
        spec = spec[:, : f0.numel()]
        cep = torch.fft.irfft(spec.clamp(min=1e-6).log(), dim=0)
        cep[30:-30] = 0
        return 8.686 * torch.fft.rfft(cep, dim=0).real[:, f0[: spec.shape[-1]] > 0].mean(-1)

    band = slice(int(300 / SR * 1024), int(3000 / SR * 1024))
    assert float((envelope(out) - envelope(wave))[band].abs().mean()) < 1.5


def test_retune_speed_and_amount_change_how_far_and_how_fast():
    # speed 0 reaches the note at once; at 50 ms the vibrato partly survives; amount 0 leaves the pitch alone
    _, f0 = voice()
    at_once = cents(tune_target(f0, RATE, speed_ms=0.0))
    slow = cents(tune_target(f0, RATE, speed_ms=50.0))
    none = tune_target(f0, RATE, amount=0.0)
    voiced = f0 > 0
    held = voiced.clone()
    held[:20] = False
    spread = lambda c: float((c - torch.round(c / 100) * 100)[held].abs().mean())  # noqa: E731
    assert spread(at_once) < 0.5 < 5.0 < spread(slow)
    assert torch.allclose(none[voiced], f0[voiced], rtol=1e-4)
    # a key: every note is a pitch class of the scale
    key = cents(tune_target(f0, RATE, scale=[0, 2, 4, 5, 7, 9, 11]))
    assert set(((torch.round(key[voiced] / 100) + 69) % 12).long().tolist()) <= {0, 2, 4, 5, 7, 9, 11}


def test_the_batch_form_draws_its_settings_per_row():
    # guards: one call for a batch, rows independent, settings from the draw, the same draw the same output
    wave, f0 = voice(seconds=1.2)
    waves = torch.stack([wave, wave * 0.5, wave])
    f0s = torch.stack([f0, f0, f0])
    draw = torch.tensor([[0.1, 0.1, 0.1, 0.1, 0.1, 0.1], [0.9, 0.8, 0.9, 0.9, 0.9, 0.9],
                         [0.1, 0.5, 0.1, 0.1, 0.1, 0.1]])  # fmt: skip
    out = hard_tune_batch(waves, SR, f0s, RATE, draw)
    assert out.shape == waves.shape and bool(torch.isfinite(out).all())
    assert torch.equal(out, hard_tune_batch(waves, SR, f0s, RATE, draw))
    # row 0 (speed 0, chromatic, full amount) is the single-clip corrector
    assert torch.allclose(out[0], hard_tune(wave, SR, f0, RATE), atol=1e-5)
    assert not torch.allclose(out[0], out[2], atol=1e-3)                  # a major key moves other notes
    assert detect_glitches(out[1], SR)["clicks"].numel() == 0


# ------------------------------------------------------------------------------------- natural melody --
def test_natural_f0_turns_snaps_into_glides_and_keeps_the_notes():
    # guards: no step left larger than a natural transition, every note's median on its plateau, the timing
    # and the voicing unchanged, deterministic
    line = staircase([(60, 0.3), (62, 0.25), (67, 0.6), (65, 0.15), (64, 0.5), (None, 0.2), (72, 0.8), (60, 0.4)])
    tuning = detect_tuning(line, RATE)
    assert tuning is not None
    sung = natural_f0(line, RATE, tuning)
    assert torch.equal(sung > 0, line > 0)
    assert torch.equal(sung, natural_f0(line, RATE, tuning))
    sc, lc = cents(sung), cents(line)
    both = (sung[1:] > 0) & (sung[:-1] > 0)
    step = (sc[1:] - sc[:-1]).abs()[both]
    assert float(step.max()) < 150.0           # the octave leap is spread over ~130 ms, not one frame
    assert float((lc[1:] - lc[:-1]).abs()[both].max()) > 700.0   # the staircase had it in one frame
    # each note: its plateau's median kept to within 10 cents
    bounds = [0.0]
    for seconds in (0.3, 0.25, 0.6, 0.15, 0.5, 0.2, 0.8, 0.4):
        bounds.append(bounds[-1] + seconds)
    for a, z in zip(bounds[:-1], bounds[1:], strict=True):
        i, j = int(round(a * RATE)), int(round(z * RATE))
        if line[i] > 0:
            assert abs(float(sc[i:j].median() - lc[i:j].median())) < 10.0
    # the long note (0.55-1.15 s) moves late in its life (drift, vibrato); the staircase did not
    k = slice(int(0.85 * RATE), int(1.1 * RATE))
    assert float(sc[k].std()) > 3.0 > float(lc[k].std())
    assert natural_f0(line, RATE, None) is line


# ----------------------------------------------------------------------------------------- the tracker --
def test_clean_snaps_takes_the_jitter_off_the_notes_and_keeps_the_steps_sharp():
    # a tracked staircase with 3 cents of jitter and one smeared frame at each step (what the trackers do)
    line = staircase([(60, 0.3), (62, 0.3), (64, 0.3), (65, 0.3)], noise=3.0, seed=1)
    c = cents(line)
    for s in (28, 56, 84):
        c[s] = (c[s - 1] + c[s + 1]) / 2
    smeared = 440.0 * torch.pow(2.0, c / 1200)
    tuning = {"offset_cents": 0.0, "flatness_cents": 3.0}
    clean = cents(clean_snaps(smeared, RATE, tuning))
    jitter = (clean[1:] - clean[:-1]).abs()
    assert int((jitter > 1e-3).sum()) == 3                  # only the three steps move
    assert float(jitter.max()) > 150.0                      # and each is one frame
