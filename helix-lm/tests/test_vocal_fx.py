# Copyright 2026 Nathan. Licensed under the Apache License, Version 2.0.
"""The production layer of a conversion (vocal_fx): what is found on a lead, what is taken off before the pitch and
the words are read, the melody the model is asked to sing, what is put back on the new voice, and what a training
lesson hears. Synthetic voices only; nothing is downloaded."""

import math

import pytest
import torch
import torch.nn.functional as F

from helix_lm.music import vocal_fx as V
from helix_lm.music.fx_color import COLOR_DRAWS, band_limit
from helix_lm.music.fx_doubling import DRAWS as DOUBLING_DRAWS
from helix_lm.music.fx_space import SPACE_DRAWS, apply_echo
from helix_lm.music.fx_tuning import detect_tuning, hard_tune, tuning_evidence
from helix_lm.music.inputs import pitch_track

SR = 24000
RATE = 93.75
PER = 0.45   # seconds a note
REST = 0.5   # seconds of rest after the fourth note


def natural_line(notes=(60, 62, 64, 65, 67, 65, 64, 62), seed=0) -> torch.Tensor:
    """A line as a singer sings it, as the pitch per sample (0 in the rest): each note up to 15 cents off the grid,
    a different way each time, 60 ms glides between the notes, a 5.5 Hz vibrato of 25 cents, a rest after the
    fourth note."""
    g = torch.Generator().manual_seed(seed)
    midi, voiced = [], []
    for i, m in enumerate(notes):
        off = (float(torch.rand(1, generator=g)) * 2 - 1) * 0.15
        midi.append(torch.full((int(PER * SR),), m + off))
        voiced.append(torch.ones(int(PER * SR), dtype=torch.bool))
        if i == 3:
            midi.append(torch.full((int(REST * SR),), m + off))
            voiced.append(torch.zeros(int(REST * SR), dtype=torch.bool))
    midi, voiced = torch.cat(midi), torch.cat(voiced)
    w = int(0.06 * SR) | 1
    midi = F.avg_pool1d(F.pad(midi[None, None], (w // 2, w // 2), mode="replicate"), w, 1)[0, 0]
    t = torch.arange(midi.numel()) / SR
    hz = 440.0 * 2 ** ((midi + 0.25 * torch.sin(2 * math.pi * 5.5 * t) - 69) / 12)
    return torch.where(voiced, hz, torch.zeros_like(hz))


def sung(f0: torch.Tensor, seed: int = 0) -> torch.Tensor:
    """A voice with two formants on the pitch ``f0 (N,)``, silent where it is 0, with 30 ms fades at each phrase
    edge and a slow swell of 6 dB: what a dry lead looks like to the detectors."""
    g = torch.Generator().manual_seed(seed)
    hz = torch.where(f0 > 0, f0, torch.full_like(f0, 200.0))
    phase = 2 * math.pi * torch.cumsum(hz / SR, 0)
    out = torch.zeros_like(f0)
    for k in range(1, 40):
        freq = k * hz
        gain = (1.0 / k) * (1 + 3 * torch.exp(-0.5 * ((freq - 700) / 150) ** 2)
                            + 2 * torch.exp(-0.5 * ((freq - 2600) / 300) ** 2))  # fmt: skip
        out += torch.where(freq < SR / 2 - 500, gain, torch.zeros_like(gain)) * torch.sin(k * phase + 0.7 * k)
    w = int(0.03 * SR) | 1
    edge = F.avg_pool1d(F.pad((f0 > 0).float()[None, None], (w // 2, w // 2)), w, 1)[0, 0]
    t = torch.arange(f0.numel()) / SR
    swell = 10 ** (6.0 / 20 * torch.sin(2 * math.pi * t / 2.3))
    out = out * edge * swell
    return 0.5 * out / out.abs().max() + 0.002 * torch.randn(f0.shape, generator=g)


def cents_of(f0: torch.Tensor) -> torch.Tensor:
    return 1200 * torch.log2(f0.clamp(min=1.0) / 440.0)


# ------------------------------------------------------------------------------------------- tuning --
def test_a_dry_sung_line_has_no_pitch_correction_found():
    # a singer's notes are off the grid by a different few cents each and carry vibrato: no grid to find
    profile = V.analyze_fx(sung(natural_line()), SR)
    assert profile.tuning is None and profile.echo is None and profile.reverb is None


def test_a_hard_tuned_line_is_found_and_sung_back_with_glides_on_the_same_notes():
    dry = sung(natural_line(seed=1))
    tuned = hard_tune(dry, SR, pitch_track(dry[None], SR, RATE)[0][0], RATE)
    profile = V.analyze_fx(tuned, SR)
    assert profile.tuning is not None
    assert profile.tuning["speed_ms"] <= 20.0                     # a 0 ms corrector: the hard sound
    assert set(profile.tuning["scale"]) == {0, 2, 4, 5, 7}       # C, D, E, F, G: the notes that were sung
    assert "pitch correction" in profile.describe()
    staircase = pitch_track(tuned[None], SR, RATE)[0][0]
    melody = V.melody_for_model(staircase, RATE, profile)
    # the snaps became glides: a step from one note to the next takes a singer's time, not the corrector's
    assert tuning_evidence(melody, RATE)["snap_ms"] > 2.5 * tuning_evidence(staircase, RATE)["snap_ms"]
    both = (staircase[1:] > 0) & (staircase[:-1] > 0)
    steps = lambda f0: (cents_of(f0)[1:] - cents_of(f0)[:-1]).abs()[both]  # noqa: E731
    assert float(steps(melody).max()) < 0.75 * float(steps(staircase).max())
    frames = int(PER * RATE)
    for i in range(8):  # each note's middle: the same note, within a few cents
        a = int((i * PER + (REST if i >= 4 else 0.0)) * RATE) + frames // 4
        held = slice(a, a + frames // 2)
        sung_at, snapped_at = melody[held], staircase[held]
        keep = (sung_at > 0) & (snapped_at > 0)
        assert abs(float(cents_of(sung_at[keep]).median() - cents_of(snapped_at[keep]).median())) < 12.0


def test_the_corrector_goes_back_on_the_new_voice_in_the_key_the_melody_was_moved_to():
    profile = V.FxProfile(tuning={"key": (0, "major"), "reference_hz": 440.0, "speed_ms": 0.0, "offset_cents": 0.0})
    new_voice = sung(natural_line(seed=2))
    out, done = V.reapply_fx(new_voice, SR, profile, semitones=2.3)
    assert done == ["tuning"] and out.shape == new_voice.shape and bool(torch.isfinite(out).all())
    found = detect_tuning(pitch_track(out[None], SR, RATE)[0][0], RATE)
    assert found is not None
    assert set(found["scale"]) <= {2, 4, 6, 7, 9, 11, 1}         # D major: C major moved up two semitones
    assert abs(found["offset_cents"] - 30.0) < 5.0               # and the grid by the 0.3 left over


def test_retune_speed_reads_the_trackers_smear_off_a_step():
    # measured on hard-tuned VocalSet takes at 93.75 frames a second: 0, 10, 25 and 50 ms read as 9, 12, 19, 30 ms
    assert V.retune_speed(9.0, 93.75) == 0.0
    assert 5.0 < V.retune_speed(12.0, 93.75) < 15.0
    assert 18.0 < V.retune_speed(19.0, 93.75) < 32.0
    assert 40.0 < V.retune_speed(30.0, 93.75) < 60.0
    assert V.retune_speed(float("inf"), 93.75) == 0.0
    assert V.retune_speed(25.0, 25.0) == 0.0


# ------------------------------------------------------------------------------------------- space --
def phrases(count: int = 6, seconds: float = 0.8, gap: float = 0.45) -> torch.Tensor:
    parts = []
    for i in range(count):
        line = torch.full((int(seconds * SR),), 150.0 * 2 ** (((i * 5) % 12) / 12))
        line = line * 2 ** (0.3 / 12 * torch.sin(2 * math.pi * 5.5 * torch.arange(line.numel()) / SR))
        parts += [line, torch.zeros(int(gap * SR))]
    return sung(torch.cat(parts), seed=3)


def test_a_tempo_delay_is_taken_off_before_analysis_and_put_back_on_the_new_voice():
    x = phrases()
    params = {"delay_ms": 500.0, "level": 0.45, "feedback": 0.35, "high_cut": 4000.0, "low_cut": 300.0}
    wet = apply_echo(x, SR, params)
    profile = V.analyze_fx(wet, SR, tempo=120.0)
    assert profile.echo is not None and abs(profile.echo["delay_ms"] - 500.0) < 2.0
    assert profile.echo["note"] == "1/4"
    only_echo = V.FxProfile(echo=profile.echo)
    cleaned, done = V.clean_for_analysis(wet, SR, only_echo)
    assert done == ["the echo's repeats taken off"]
    error = lambda y: 10 * math.log10(float((y - x).pow(2).sum() / x.pow(2).sum()))  # noqa: E731
    assert error(cleaned) < error(wet) - 10.0
    back, put = V.reapply_fx(x, SR, only_echo)
    assert put == ["echo"]
    assert abs(10 * math.log10(float((back - x).pow(2).sum() / (wet - x).pow(2).sum()))) < 3.0


def test_a_hard_tuned_leads_own_notes_are_not_an_echo_and_a_real_delay_on_it_is_found():
    # every note held at exactly one pitch: 12 periods of D4 are 16 of G4 (40.9 ms), a sharp cepstral peak that
    # read as a delay, was taken off the lead as one and put on the new voice as a slapback
    lines = [natural_line(seed=s, notes=n) for s, n in ((1, (60, 62, 64, 65, 67, 65, 64, 62)),
                                                        (2, (57, 60, 62, 64, 62, 60, 57, 55)))]  # fmt: skip
    dry = torch.cat([sung(line, seed=i) for i, line in enumerate(lines)])
    tuned = hard_tune(dry, SR, pitch_track(dry[None], SR, RATE)[0][0], RATE)
    profile = V.analyze_fx(tuned, SR)
    assert profile.tuning is not None and profile.echo is None
    params = {"delay_ms": 250.0, "level": 0.3, "feedback": 0.3, "high_cut": 4000.0, "low_cut": 300.0}
    found = V.analyze_fx(apply_echo(tuned, SR, params), SR).echo
    assert found is not None and abs(found["delay_ms"] - 250.0) < 1.0


def test_a_long_reverb_goes_back_by_its_measure_and_a_room_is_left_to_the_old_path(monkeypatch):
    x = sung(natural_line(seed=6))
    profile = V.FxProfile(reverb={"decays": [2.6, 2.4, 2.2, 1.6], "t60": 2.2, "pre_delay": 0.03, "drr_db": 2.0})
    out, done = V.reapply_fx(x, SR, profile)
    assert done == ["reverb"]
    rest = slice(int((4 * PER + 0.15) * SR), int((4 * PER + REST - 0.05) * SR))
    assert 10 * math.log10(float(out[rest].pow(2).mean() / x[rest].pow(2).mean())) > 20.0  # the rest now rings
    monkeypatch.setattr(V, "detect_reverb", lambda *a, **k: {"t60": 0.4, "decays": [0.4] * 4, "drr_db": 3.0})
    assert V.analyze_fx(x, SR).reverb is None                    # 0.4 s: a room, for match_reverb as before
    monkeypatch.setattr(V, "detect_reverb", lambda *a, **k: {"t60": 1.9, "decays": [1.9] * 4, "drr_db": 17.0})
    assert V.analyze_fx(x, SR).reverb is None                    # 17 dB under the voice: no produced plate
    monkeypatch.setattr(V, "detect_reverb", lambda *a, **k: {"t60": 1.9, "decays": [1.9] * 4, "drr_db": 4.0})
    assert V.analyze_fx(x, SR).reverb is not None


def test_a_detector_that_breaks_finds_nothing_and_says_so(monkeypatch):
    def broken(*a, **k):
        raise RuntimeError("out of memory")

    monkeypatch.setattr(V, "detect_echo", broken)
    profile = V.analyze_fx(sung(natural_line()), SR)
    assert profile.echo is None
    assert any(note.startswith("echo: not measured (RuntimeError") for note in profile.notes)


# ------------------------------------------------------------------------------------------- colour --
def test_a_telephone_line_is_tracked_with_its_fundamental_made_again():
    from helix_lm.audio.singing import estimate_f0

    line = natural_line(notes=(45, 47, 48, 50, 52, 50, 48, 47), seed=4)  # A2 to E3: a low voice
    dry = sung(line)
    phone = band_limit(dry, SR, 500.0, 2500.0, 8.0, 8.0)
    found = V.detect_color(phone, SR)
    assert found is not None and found["high_pass"]
    truth = estimate_f0(dry[None], SR, frame_rate=25)[0]

    def gross(x):
        f0 = estimate_f0(x[None], SR, frame_rate=25)[0]
        both = (f0 > 0) & (truth > 0)
        return float((1200 * torch.log2(f0[both] / truth[both])).abs().gt(50).float().mean())

    assert gross(V.for_the_tracker(phone, SR, V.FxProfile(color=found))) < 0.5 * gross(phone)
    assert V.for_the_tracker(phone, SR, V.FxProfile()) is phone   # nothing found: the vocal itself


def test_a_dry_voice_with_its_own_dynamics_has_no_colour_found():
    assert V.detect_color(sung(natural_line(seed=7)), SR) is None


def test_a_band_no_lead_is_given_is_never_put_back():
    # a bare tone reads as a low-pass at its own pitch (252 Hz): put back, the new voice would be muffled to nothing
    tone = 0.4 * torch.sin(2 * math.pi * 220.0 * torch.arange(2 * SR) / SR)
    found = V.detect_color(tone, SR)
    assert found is None or (not found["low_pass"] and found["high_hz"] == 0.0)
    assert V.plausible_color({"low_pass": True, "high_hz": 3400.0})["high_hz"] == 3400.0
    assert V.plausible_color({"high_pass": True, "low_hz": 1900.0, "telephone": True})["telephone"] is False


# ----------------------------------------------------------------------------------------- training --
def test_production_batch_changes_every_chosen_clip_and_leaves_the_rest():
    waves = torch.stack([sung(natural_line(seed=i))[: 3 * SR] for i in range(6)])
    out, chosen = V.production_batch(waves, SR, prob=1.0, generator=torch.Generator().manual_seed(1),
                                     return_chosen=True)  # fmt: skip
    assert bool(chosen.all()) and out.shape == waves.shape and bool(torch.isfinite(out).all())
    assert float(out.abs().max()) <= 0.95 + 1e-5
    assert all(not torch.allclose(o, w, atol=1e-4) for o, w in zip(out, waves, strict=True))
    none, chosen = V.production_batch(waves, SR, prob=0.0, return_chosen=True)
    assert not bool(chosen.any()) and torch.equal(none, waves)
    assert V.PRODUCTION_DRAWS == 1 + V.TUNE_DRAWS + COLOR_DRAWS + SPACE_DRAWS + DOUBLING_DRAWS


def test_tuned_batch_tunes_the_chosen_clips_only():
    waves = torch.stack([sung(natural_line(seed=i))[: 3 * SR] for i in range(6)])
    gen = torch.Generator().manual_seed(4)
    out = V.tuned_batch(waves, SR, prob=0.5, generator=gen)
    chosen = torch.rand(6, generator=torch.Generator().manual_seed(4)) < 0.5
    assert 0 < int(chosen.sum()) < 6
    for row in range(6):
        assert torch.equal(out[row], waves[row]) != bool(chosen[row])
    assert bool(torch.isfinite(out).all())


# ------------------------------------------------------------------------------------- the swap --
def test_swap_voice_takes_the_snaps_off_and_puts_them_back_or_leaves_the_new_voice_dry(monkeypatch):
    import helix_lm.music.conversion as conversion

    dry = sung(natural_line(seed=2))
    tuned = hard_tune(dry, SR, pitch_track(dry[None], SR, RATE)[0][0], RATE)
    band = 0.03 * torch.sin(2 * math.pi * 110.0 * torch.arange(tuned.numel()) / SR)
    monkeypatch.setattr(conversion, "try_pretrained", lambda *a, **k: lambda w, sr, stereo=False: {
        "vocals": w - band, "other": band})  # fmt: skip
    reference = sung(natural_line(notes=(55, 57, 59, 60, 62, 60, 59, 57), seed=5))

    class Converting(conversion.Converter):  # a stand-in that converts everything: nothing is handed back
        def convert(self, vocal, f0_hz, speaker, sample_rate, *args, **kwargs):
            self.source_spans = []
            return vocal.clone(), "converted by a stand-in"

    with pytest.raises(ValueError, match="fx"):
        conversion.swap_voice(tuned + band, reference, SR, converter=Converting(), fx="wet")
    reports = {}
    for fx in ("keep", "dry", "off"):
        _, reports[fx] = conversion.swap_voice(tuned + band, reference, SR, converter=Converting(),
                                               key="none", fx=fx)  # fmt: skip
    keep = " ".join(reports["keep"].notes)
    assert "pitch correction" in keep and "put back: the pitch correction" in keep
    assert "tuning" in reports["keep"].captured["fx"]
    assert "left dry" in " ".join(reports["dry"].notes)
    assert "fx" not in reports["off"].captured


# ------------------------------------------------------------------------------- handed back as it came in --
def test_move_voice_moves_the_pitch_and_keeps_the_length():
    x = sung(natural_line(seed=8))
    up = V.move_voice(x, SR, 5.0)
    assert up.shape == x.shape and bool(torch.isfinite(up).all())
    a, b = pitch_track(x[None], SR, RATE)[0][0], pitch_track(up[None], SR, RATE)[0][0]
    both = (a > 0) & (b > 0)
    assert abs(float(1200 * torch.log2(b[both] / a[both]).median()) - 500.0) < 20.0
    assert V.move_voice(x, SR, 0.0) is x


def test_source_mask_covers_the_spans_with_soft_edges():
    mask = V.source_mask([(SR, 2 * SR)], 3 * SR, SR)
    assert float(mask[: SR - SR // 20].max()) == 0.0 and float(mask[SR + SR // 20 : 2 * SR - SR // 20].min()) == 1.0
    assert 0.0 < float(mask[SR]) < 1.0                            # a ramp, not a step
    assert V.source_mask([], 100, SR) is None


def test_a_vocal_handed_back_keeps_its_own_colour_and_moves_with_a_moved_accompaniment(monkeypatch):
    import helix_lm.music.conversion as conversion

    dry = sung(natural_line(seed=2))
    tuned = hard_tune(dry, SR, pitch_track(dry[None], SR, RATE)[0][0], RATE)
    lead = band_limit(tuned, SR, 500.0, 2500.0, 8.0, 8.0)        # a telephone line, hard-tuned
    band = 0.03 * torch.sin(2 * math.pi * 110.0 * torch.arange(lead.numel()) / SR)
    monkeypatch.setattr(conversion, "try_pretrained", lambda *a, **k: lambda w, sr, stereo=False: {
        "vocals": w - band, "other": band})  # fmt: skip
    placed = {}
    real_place = conversion.place_in_mix

    def place(vocal, instrumental, *a, **k):
        placed["vocal"] = vocal.clone()
        return real_place(vocal, instrumental, *a, **k)

    monkeypatch.setattr(conversion, "place_in_mix", place)
    reference = sung(natural_line(notes=(55, 57, 59, 60, 62, 60, 59, 57), seed=5))
    _, report = conversion.swap_voice(lead + band, reference, SR, converter=conversion.Converter(), key=-5,
                                      fx="keep")  # fmt: skip
    notes = " ".join(report.notes)
    assert "passed through unchanged" in notes                    # no model: the vocal is handed back
    assert "the colour" not in notes.split("put back:")[-1]       # 2.9.1 put the telephone band on it twice
    assert "left dry" not in notes                                # 2.9.1 said so whenever a reverb went back
    assert "moved -5 semitones with the accompaniment" in notes
    before, after = pitch_track(lead[None], SR, RATE)[0][0], pitch_track(placed["vocal"][None], SR, RATE)[0][0]
    both = (before > 0) & (after > 0)
    assert abs(float(1200 * torch.log2(after[both] / before[both]).median()) + 500.0) < 30.0
