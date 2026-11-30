# Copyright 2026 Nathan. Licensed under the Apache License, Version 2.0.
"""What the 2.8.1 review found in the pitch tracker and the gates. Each of these failed on 2.8.0."""

import math

import torch
from test_tristream_frontier import held, vibrato, voice

import helix_lm.audio.yin as yin
import helix_lm.music.artifacts as artifacts
import helix_lm.music.failsafe as failsafe

SR = 24000
RATE = 93.75


def _track(line: torch.Tensor) -> torch.Tensor:
    frames = int(line.numel() * RATE // SR)
    return line[((torch.arange(frames) + 0.5) * SR / RATE).long().clamp(max=line.numel() - 1)]


# ------------------------------------------------------------------------------------------ the buzz gate --
def test_buzz_is_measured_on_a_high_voice_and_a_planted_pattern_is_caught():
    # a soprano at 660 Hz with a 40-cent vibrato is nowhere near a whole or half multiple of 93.75 frames a
    # second for long; every frame of her was left out as 'locked', and a buzz in every frame passed unmeasured
    line = vibrato(660.0, 40.0, 5.5, 3.0)
    track = _track(line)
    t = torch.arange(line.numel()) / SR
    pattern = 10 ** (3.0 * torch.sin(2 * math.pi * RATE * t) / 20)   # the same 3 dB curve inside every frame
    clean = artifacts.frame_rate_buzz(voice(line), SR, RATE, f0_hz=track)
    buzzing = artifacts.frame_rate_buzz(voice(line) * pattern, SR, RATE, f0_hz=track)
    assert clean["ok"] and clean.get("measured", True)
    assert buzzing.get("measured", True) and not buzzing["ok"], buzzing
    # a pitch that does sit on a multiple is still left out: its own pulse is in the same place in every frame
    locked = artifacts.frame_rate_buzz(voice(held(3 * RATE, 3.0)), SR, RATE, f0_hz=torch.full((281,), 3 * RATE))
    assert locked["ok"] and locked["measured"] is False


# ------------------------------------------------------------------------------------- the path decoder --
def test_the_path_is_one_path_when_two_readings_cost_the_same():
    # two dips an octave apart, equally deep, whose ranks swap from one frame to the next: staying on one pitch
    # costs nothing either way. A frame-by-frame argmin of (cost to reach + cost onward) takes candidate 0 in
    # both frames, which is an octave jump the cheapest path never makes
    cost = torch.tensor([[[0.1, 0.1, 0.35], [0.1, 0.1, 0.35]]])
    octave = torch.tensor([[[0.0, 1.0], [1.0, 0.0]]])
    state = yin.best_path(cost, octave)[0].tolist()
    assert state in ([0, 1], [1, 0]), state


def test_the_path_matches_viterbi_when_costs_tie():
    g = torch.Generator().manual_seed(0)
    for trial in range(60):
        frames, k = int(torch.randint(2, 30, (), generator=g)), int(torch.randint(1, 5, (), generator=g))
        cost = (torch.rand(1, frames, k + 1, generator=g) * 4).round() / 4          # many exact ties
        cost[..., -1] = 0.35
        octave = (torch.rand(1, frames, k, generator=g) * 6).round() / 2
        best = cost[0, 0].clone().double()
        for i in range(1, frames):
            apart = (octave[0, i - 1, :, None] - octave[0, i, None, :]).abs()
            between = torch.full((k + 1, k + 1), 0.03, dtype=torch.float64)
            between[:-1, :-1] = ((apart - 0.25).clamp(min=0) * 0.8).clamp(max=0.6)
            between[-1, -1] = 0.0
            best = (best[:, None] + between).amin(0) + cost[0, i].double()
        state = yin.best_path(cost, octave)[0]
        total = float(cost[0, torch.arange(frames), state].double().sum())
        for i in range(1, frames):
            a, z = int(state[i - 1]), int(state[i])
            if a < k and z < k:
                total += min(0.6, max(0.0, abs(float(octave[0, i - 1, a] - octave[0, i, z])) - 0.25) * 0.8)
            elif a != z:
                total += 0.03
        assert total <= float(best.min()) + 1e-6, (trial, total, float(best.min()))


# ----------------------------------------------------------------- the reference in a moved conversion --
class _SameSound:
    """A model whose every try is the same sound, and the codec that hands it back."""

    def __init__(self, wave: torch.Tensor) -> None:
        self.wave = wave

    def sample(self, batch, **_):
        return torch.zeros(1, batch["source"].shape[1], 1)

    def decode_frames(self, frames):
        return self.wave[None, None]


def test_a_conversion_up_an_octave_does_not_excuse_a_metallic_output():
    # a man's take, converted up an octave for a woman's voice: the source vocal was judged along the moved
    # melody, where its harmonics fall half-way between the asked ones (HNR -1.6 dB instead of 50), so it
    # "failed" coherence and any output no worse than that was excused
    line = vibrato(220.0, 30.0, 5.5, 3.0)
    source = voice(line)
    asked = _track(2.0 * line)
    metallic = voice(2.0 * line, seed=4) + 0.8 * voice(3.0 * line, seed=6)     # partials half-way between
    alone = artifacts.harmonic_coherence(metallic, asked, SR, RATE)
    assert not alone["ok"]                                                       # it fails on its own
    gates = failsafe.Gates(max_rounds=1, min_similarity=None, use_transplant=False, use_sketch_fallback=False,
                           frame_rate=RATE, fine_rate=RATE)  # fmt: skip
    stub = _SameSound(metallic)
    batch = {"source": torch.zeros(1, asked.numel(), 11)}
    _, report = failsafe.synthesize_with_gates(stub, stub, batch, SR, asked, source_wave=source, gates=gates)
    assert "coherence" in report.rounds[0]["failed"], report.rounds[0]["failed"]


# ------------------------------------------------------------------------------ the coherence flicker --
def test_flicker_is_measured_between_neighbouring_frames():
    # short held notes, every other one breathy: each note is steady, and the change of HNR from one note to
    # the next is not flicker. It was counted as flicker: consecutive entries of hnr[steady] are frames of
    # different notes
    parts, f0 = [], []
    for i in range(12):
        hz = 220 * 2 ** ([0, 4, 7, 12][i % 4] / 12)
        parts.append(voice(held(hz, 0.15), noise=0.5 if i % 2 else 0.001, seed=i))
        f0.append(torch.full((int(round(0.15 * RATE)),), hz))
    wave, f0 = torch.cat(parts), torch.cat(f0)
    got = artifacts.harmonic_coherence(wave, f0[: int(wave.numel() / SR * RATE)], SR, RATE)
    assert got["flicker_db"] < 3.0, got


# ------------------------------------------------------------------------------- the robotic detector --
def test_the_robotic_detector_listens_to_the_sound():
    # it read the curve the sound was asked to follow, the same in every try: a voice that wanders as a voice
    # does and one with a function's vibrato scored alike (0.622 both), and in the evaluation a take, white
    # noise and silence scored alike
    line = vibrato(440.0, 60.0, 5.5, 4.0)
    curve = _track(line)
    noise = torch.randn(1, 1, 60, generator=torch.Generator().manual_seed(1))
    wander = torch.nn.functional.interpolate(noise, size=line.numel(), mode="linear")[0, 0] * 12
    machine, sung = voice(line), voice(line * 2 ** (wander / 1200))
    a = artifacts.own_report(machine, SR, curve, RATE, curve, RATE)["robotic"]
    b = artifacts.own_report(sung, SR, curve, RATE, curve, RATE)["robotic"]
    assert not a["ok"] and b["ok"], (a["score"], b["score"])
