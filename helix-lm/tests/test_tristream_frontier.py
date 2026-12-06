# Copyright 2026 Nathan. Licensed under the Apache License, Version 2.0.
"""What 2.8 added for the hard kinds of singing, and for a conversion between voices that are far apart: a pitch
tracker timed on the stretch it compares, gates that pass a faithful copy of a real take, the conversion path of
a published converter and the pairs it makes, a published speaker model as a judge, the key a melody is moved
to, the lead taken out of a stereo stem, breath taken from the new voice, and the conditions a caller may leave
out.

Everything here runs on small stand-ins: nothing is downloaded. What was measured on real takes and on the
published weights is in ``docs/TRISTREAM.md`` section 18."""

import json
import math
import os
import shutil
import struct
from pathlib import Path

import pytest
import torch

import helix_lm.scripts.tristream_molab as molab
from helix_lm.audio import MelCodec, SpeakerEncoder
from helix_lm.audio.teacher import (
    Teacher,
    TeacherConfig,
    fit_frames,
    read_safetensors,
    sinc_resample,
    whisper_features,
)
from helix_lm.audio.voiceprint import Voiceprint, features, filterbank
from helix_lm.audio.yin import best_path, steady, yin_f0
from helix_lm.music import distill
from helix_lm.music.artifacts import as_bad, frame_rate_buzz, harmonic_coherence
from helix_lm.music.conversion import Converter, held_mask, swap_voice
from helix_lm.music.inputs import texture_of, with_texture
from helix_lm.music.key import moved, outside, plan_for_reference, plan_key, transpose, voice_range
from helix_lm.music.lead import split_lead, stereo_width
from helix_lm.music.regularize import ClipTags, mixture_weights
from helix_lm.music.tristream import ALWAYS_GIVEN, TriStreamConfig, TriStreamForSinging

SR = 24000
RATE = 93.75


def voice(f0: torch.Tensor, odd: float = 1.0, noise: float = 0.002, seed: int = 0) -> torch.Tensor:
    """A harmonic voice with two formants whose pitch is ``f0 (N,)`` Hz at every sample."""
    g = torch.Generator().manual_seed(seed)
    phase = 2 * math.pi * torch.cumsum(f0 / SR, 0)
    out = torch.zeros_like(f0)
    for k in range(1, 31):
        freq = k * f0
        gain = (1.0 / k) * (1 + 3 * torch.exp(-0.5 * ((freq - 700) / 150) ** 2)
                            + 2 * torch.exp(-0.5 * ((freq - 2600) / 300) ** 2))  # fmt: skip
        gain = gain * (odd if k % 2 else 1.0)
        out += torch.where(freq < SR / 2 - 500, gain, torch.zeros_like(gain)) * torch.sin(k * phase + 0.7 * k)
    return 0.3 * out / out.abs().max() + noise * torch.randn(f0.shape, generator=g)


def held(hz: float, seconds: float = 2.0) -> torch.Tensor:
    return torch.full((int(seconds * SR),), float(hz))


def vibrato(hz: float, cents: float, rate: float, seconds: float = 2.0) -> torch.Tensor:
    t = torch.arange(int(seconds * SR)) / SR
    return hz * 2 ** (cents / 1200 * torch.sin(2 * math.pi * rate * t))


def glide(steps: torch.Tensor, seconds: float) -> torch.Tensor:
    """A staircase of semitones ``(N,)`` with its steps rounded over ``seconds``."""
    k = int(seconds * SR) | 1
    padded = torch.nn.functional.pad(steps[None, None], (k // 2, k // 2), mode="replicate")
    return torch.nn.functional.avg_pool1d(padded, k, 1)[0, 0]


def errors(f0: torch.Tensor, wave: torch.Tensor | None = None, **more) -> tuple[float, float]:
    """The fine error in cents (frames within three semitones) and the share of frames further off, against
    the pitch at the middle of each frame."""
    wave = voice(f0) if wave is None else wave
    got = yin_f0(wave[None], SR, RATE, centre=0.5, **more)[0]
    frames = int(f0.numel() * RATE // SR)
    truth = f0[((torch.arange(frames) + 0.5) * SR / RATE).long().clamp(max=f0.numel() - 1)]
    got = got[:frames]
    both = got > 0
    cents = 1200 * torch.log2(got[both] / truth[both])
    far = cents.abs() > 300
    return float(cents[~far].pow(2).mean().sqrt()), float(far.float().mean())


# -------------------------------------------------------------------------------- the pitch tracker --
def test_a_heavy_vibrato_is_read_where_it_is_and_not_a_frame_late():
    line = vibrato(440.0, 200.0, 7.5)
    fine, far = errors(line)
    assert fine < 10 and far == 0                                   # 58 cents until 2.8: the frame was 9 ms off
    late, _ = errors(line, again=False)
    assert fine < late                                              # the second measurement, on three periods


def test_a_fast_run_is_followed_note_by_note():
    scale = [0, 2, 4, 5, 7, 9, 11, 12, 11, 9, 7, 5, 4, 2]
    per = int(0.06 * SR)
    semis = torch.tensor([scale[(i // per) % len(scale)] for i in range(2 * SR)], dtype=torch.float32)
    fine, far = errors(330.0 * 2 ** (glide(semis, 0.015) / 12))
    assert fine < 8 and far == 0                                    # 43 cents until 2.8


def test_notes_above_the_old_ceiling_are_read_and_a_strong_second_harmonic_is_not_an_octave():
    for hz in (1200.0, 1700.0):
        fine, far = errors(vibrato(hz, 80.0, 6.0))
        assert fine < 10 and far < 0.02                             # every frame wrong until 2.8
    fine, far = errors(vibrato(300.0, 40.0, 5.5), voice(vibrato(300.0, 40.0, 5.5), odd=0.3))
    assert far < 0.02                                               # a belt: the octave above is nearly as periodic


def harmonics(f0: torch.Tensor, levels: list[float]) -> torch.Tensor:
    """A voice whose first harmonics have these levels in dB (the rest 40 dB down)."""
    phase = 2 * math.pi * torch.cumsum(f0 / SR, 0)
    out = torch.zeros_like(f0)
    for k in range(1, 21):
        level = levels[k - 1] if k <= len(levels) else -40.0
        out += 10 ** (level / 20) * torch.sin(k * phase + 0.7 * k)
    return 0.3 * out / out.abs().max() + 0.002 * torch.randn(f0.shape, generator=torch.Generator().manual_seed(0))


def test_a_voice_with_one_strong_harmonic_is_read_at_its_own_pitch():
    # found on real takes: a man's scale on "u" (the vowel's resonance on his second harmonic) was read an octave
    # up in a fifth of its frames, a trill on "o" at its upper notes, and a low voice with a resonance on its
    # third harmonic a twelfth up for whole notes. A period that is too short leaves the other harmonics
    # unexplained; a period twice too long explains no more than the right one
    semis = torch.tensor([[0, 2, 4, 5, 7, 5, 4, 2][(i // int(0.4 * SR)) % 8] for i in range(3 * SR)]).float()
    for base in (150.0, 220.0, 330.0):
        line = base * 2 ** (glide(semis, 0.04) / 12)
        for levels in ([-15, 0, -21, -20, -18], [-23, 0, -19, -16, -19], [-30, 0, -17, -38, -36, -37, -34, -14],
                       [-24, -16, 0, -29, -28]):  # fmt: skip
            fine, far = errors(line, harmonics(line, levels))
            assert fine < 5 and far == 0, (base, levels, fine, far)
        fine, far = errors(line, harmonics(line, [-15, 0, -21, -20, -18]), path=False)
        assert far > 0.9                                            # YIN by its own rule: the octave above
    lead = vibrato(262.0, 30.0, 5.5)
    under = (torch.arange(lead.numel()) > 0.6 * SR).float() * voice(vibrato(131.2, 25.0, 6.1), seed=1)
    fine, far = errors(lead, voice(lead) + 10 ** (-16 / 20) * under)
    assert fine < 5 and far == 0                                    # a quiet voice an octave below is not the lead


def test_a_breathy_note_and_an_octave_leap_keep_their_octave():
    line = vibrato(180.0, 30.0, 5.0)
    fine, far = errors(line, voice(line, noise=0.06))
    assert far < 0.02
    alone, slipped = errors(line, voice(line, noise=0.06), path=False)
    assert slipped > 0.2                                            # each frame choosing by itself: an octave down
    per = int(0.12 * SR)
    leaps = torch.tensor([12.0 * ((i // per) % 2) for i in range(2 * SR)])
    assert errors(165.0 * 2 ** (glide(leaps, 0.008) / 12))[1] < 0.02   # a real leap is followed, both ways


def test_a_second_voice_under_the_lead_does_not_move_the_track():
    lead, other = vibrato(262.0, 30.0, 5.5), vibrato(262.0 * 2 ** (4 / 12) * 1.004, 25.0, 6.1)
    enters = (torch.arange(lead.numel()) > 0.6 * SR).float()
    mix = voice(lead) + 10 ** (-6 / 20) * enters * voice(other, seed=1)
    fine, far = errors(lead, mix)
    assert far < 0.03 and fine < 15                                 # the common period of the two, until 2.8
    assert errors(lead, mix, path=False)[1] > 0.5


def test_the_path_through_the_clip_is_the_cheapest_one():
    g = torch.Generator().manual_seed(0)
    for _ in range(20):
        frames, k = int(torch.randint(1, 30, (), generator=g)), 4
        cost = torch.rand(1, frames, k + 1, generator=g)
        cost[..., -1] = 0.35
        octave = torch.rand(1, frames, k, generator=g) * 3
        best = cost[0, 0].clone()
        back = []
        for i in range(1, frames):
            apart = (octave[0, i - 1, :, None] - octave[0, i, None, :]).abs()
            move = ((apart - 0.25).clamp(min=0) * 0.8).clamp(max=0.6)
            between = torch.full((k + 1, k + 1), 0.03)
            between[:-1, :-1] = move
            between[-1, -1] = 0.0
            total = best[:, None] + between
            back.append(total.argmin(0))
            best = total.amin(0) + cost[0, i]
        state = [int(best.argmin())]
        for pointers in reversed(back):
            state.append(int(pointers[state[-1]]))
        assert best_path(cost, octave)[0].tolist() == state[::-1]


def test_only_a_doubtful_frame_is_calmed():
    f0 = torch.tensor([[220.0, 221.0, 300.0, 222.0, 223.0, 0.0, 224.0]])
    sure = torch.ones_like(f0)
    assert torch.equal(steady(f0, sure), f0)
    doubt = sure.clone()
    doubt[0, 2] = 0.3
    out = steady(f0, doubt)
    assert abs(float(out[0, 2]) - 221.5) < 1.5 and float(out[0, 5]) == 0.0 and torch.equal(out[0, :2], f0[0, :2])


# -------------------------------------------------------------------------------------- the gates --
def test_buzz_is_what_the_frames_have_in_common_and_a_pitch_is_not():
    t = torch.arange(3 * SR) / SR
    clean = voice(vibrato(220.0, 40.0, 5.5, 3.0))
    track = torch.full((281,), 220.0)
    assert frame_rate_buzz(clean, SR, RATE, f0_hz=track)["ok"]
    pattern = 10 ** (2.0 * torch.sin(2 * math.pi * RATE * t) / 20)   # the same 2 dB curve inside every frame
    buzzing = frame_rate_buzz(clean * pattern, SR, RATE, f0_hz=track)
    assert not buzzing["ok"] and buzzing["buzz_db"] > 12
    # a voice at three times the frame rate puts a pulse at the same place in every frame: that is its pitch
    locked = voice(held(3 * RATE, 3.0))
    assert not frame_rate_buzz(locked, SR, RATE)["ok"]
    told = frame_rate_buzz(locked, SR, RATE, f0_hz=torch.full((281,), 3 * RATE))
    assert told["ok"] and told["measured"] is False
    assert frame_rate_buzz(torch.zeros(1000), SR, RATE)["ok"]


def test_an_output_no_worse_than_the_take_is_not_refused_for_sitting_across_a_line():
    take = {"hnr_db": 25.3, "flicker_db": 4.6, "ok": True}          # passes: clean enough to forgive the flicker
    copy = {"hnr_db": 24.8, "flicker_db": 4.7, "ok": False}         # half a dB on the other side of that line
    assert as_bad("coherence", copy, take)
    assert not as_bad("coherence", {"hnr_db": 20.0, "flicker_db": 4.7, "ok": False}, take)
    assert not as_bad("coherence", {"hnr_db": 24.8, "flicker_db": 6.0, "ok": False}, take)
    assert as_bad("buzz", {"buzz_db": 9.0}, {"buzz_db": 6.5, "ok": True})
    assert not as_bad("buzz", {"buzz_db": 9.0}, {"buzz_db": 0.0, "ok": True, "measured": False})
    def clicks(n: int) -> dict:
        return {"clicks": torch.zeros(n), "dropouts": torch.zeros(0), "clipped_fraction": 0.0, "dc_offset": 0.0}

    assert as_bad("glitches", clicks(2), {**clicks(1), "ok": False})   # a trillo: one edge more than the take
    assert not as_bad("glitches", clicks(3), {**clicks(1), "ok": False})
    assert not as_bad("glitches", clicks(1), {**clicks(0), "ok": True})
    assert not as_bad("coherence", copy, None) and not as_bad("coherence", copy, {})


def test_a_note_is_held_when_it_holds_for_as_long_as_the_window_reaches():
    trill = vibrato(250.0, 150.0, 9.0, 3.0)                         # the pitch never rests for 85 ms
    wave = voice(trill)
    f0 = yin_f0(wave[None], SR, RATE, centre=0.5)[0]
    moving = harmonic_coherence(wave, f0, SR, RATE)
    assert moving["flicker_db"] == 0.0 and moving["ok"]             # nothing held: nothing to flicker
    still = voice(held(250.0, 3.0))
    flat = yin_f0(still[None], SR, RATE, centre=0.5)[0]
    assert harmonic_coherence(still, flat, SR, RATE)["ok"]


# ------------------------------------------------------------------------------------ the teacher --
def test_the_resampler_gives_the_length_it_promises_and_keeps_the_pitch():
    wave = voice(held(330.0, 1.0))[None]
    down = sinc_resample(wave, 24000, 16000)
    assert down.shape == (1, 16000) and sinc_resample(wave, 24000, 24000) is wave
    assert sinc_resample(torch.randn(2, 3, 1001), 3, 2).shape == (2, 3, 668)
    got = yin_f0(down, 16000, 50.0)[0]
    assert abs(float(got[got > 0].median()) - 330.0) < 2.0
    torchaudio = pytest.importorskip("torchaudio")
    theirs = torchaudio.functional.resample(wave, 24000, 16000)
    assert float((down - theirs).abs().max()) < 1e-5                # the filters the converter was trained behind


def test_whispers_features_are_floored_eight_below_the_loudest_and_one_every_ten_ms():
    from helix_lm.audio.vocoder import slaney_mel_basis

    basis = slaney_mel_basis(16000, 400, 80, 0.0, 8000.0)
    wave = torch.cat([voice(held(220.0, 0.5))[::3] * 3, torch.zeros(4000)])[None]
    out = whisper_features(wave, basis)
    assert out.shape == (1, 80, wave.shape[1] // 160)
    assert abs(float(out.max() - out.min()) - 2.0) < 1e-4            # (max - 8 + 4) / 4 at the floor


def test_the_teachers_pitch_steps_and_the_move_between_two_voices():
    model = Teacher.tiny()
    c1 = model.config.f0_min
    f0 = torch.tensor([[0.0, c1, c1 * 2 ** (40 / 1200), c1 * 2, 30.0, 9000.0]])
    assert model.bins(f0).tolist() == [[0, 1, 3, 61, 1, 360]]       # 20 cents a step from C1, 0 is unvoiced
    assert model.bins(f0, torch.tensor([2])).tolist() == [[0, 11, 13, 71, 11, 360]]
    assert model.bins(f0, torch.tensor([-12])).tolist() == [[0, 1, 1, 1, 1, 300]]
    low, high = torch.tensor([[0.0, 110.0, 112.0, 108.0]]), torch.tensor([[330.0, 0.0, 332.0, 328.0]])
    assert Teacher.shift_for(low, high).tolist() == [-19] and Teacher.shift_for(high, low).tolist() == [19]
    assert Teacher.shift_for(torch.zeros(1, 4), high).tolist() == [0]


def test_the_teacher_converts_each_row_as_it_would_alone_and_keeps_the_length():
    model = Teacher.tiny()
    takes = torch.stack([voice(held(220.0, 0.9)), voice(held(330.0, 0.9), seed=1)])
    voices = torch.stack([voice(held(150.0, 0.5), seed=2), voice(held(260.0, 0.5), seed=3)])
    take_f0, voice_f0 = distill.teacher_pitch(takes), distill.teacher_pitch(voices)
    assert take_f0.shape == (2, 45) and voice_f0.shape == (2, 25)   # one value every 20 ms, the last one too
    noise = torch.randn(2, 45, model.config.num_mels)
    both, shift = model.convert(takes, voices, take_f0, voice_f0, noise=noise)
    assert both.shape == takes.shape and bool(torch.isfinite(both).all()) and shift.shape == (2,)
    for row in range(2):
        alone, _ = model.convert(takes[row : row + 1], voices[row : row + 1], take_f0[row : row + 1],
                                 voice_f0[row : row + 1], noise=noise[row : row + 1])  # fmt: skip
        assert float((alone[0] - both[row]).abs().max()) < 1e-4     # the guidance is scaled row by row
    again, _ = model.convert(takes, voices, take_f0, voice_f0, generator=torch.Generator().manual_seed(3))
    same, _ = model.convert(takes, voices, take_f0, voice_f0, generator=torch.Generator().manual_seed(3))
    assert torch.equal(again, same)
    with pytest.raises(ValueError, match="shorter than 30"):
        model.convert(torch.zeros(1, 30 * SR), voices[:1], torch.zeros(1, 1500), voice_f0[:1])
    assert model.mel(takes).shape == (2, takes.shape[1] // 480, model.config.num_mels)
    assert fit_frames(torch.ones(1, 3, 2), 5)[0, 3:].abs().sum() == 0
    assert fit_frames(torch.ones(1, 7), 4).shape == (1, 4)


def test_the_released_names_load_and_a_file_that_does_not_match_is_refused(tmp_path):
    model, other = Teacher.tiny(seed=1), Teacher.tiny(seed=2)
    names = {"cond_emb.": "cfm_decoder.model.cond_emb.", "estimator.": "cfm_decoder.model.diff_estimator.",
             "mel_basis": "mel.model.mel_basis", "mel_window": "mel.model.hann_window",
             "vocoder.head.window": "vocoder.model.head.istft.window", "vocoder.": "vocoder.model."}  # fmt: skip

    def released(key: str) -> str:
        for mine, theirs in names.items():
            if key.startswith(mine):
                return theirs + key[len(mine) :]
        return key

    state = {released(k): v for k, v in model.state_dict().items() if not k.startswith("content.")}
    assert "cfm_decoder.model.diff_estimator.layers.0.self_attn.q_proj.weight" in state
    other.load_converter(state)
    mine, theirs = other.estimator.layers[0].self_attn, model.estimator.layers[0].self_attn
    assert torch.equal(mine.q_proj.weight, theirs.q_proj.weight)
    assert torch.equal(other.vocoder.head.window, model.vocoder.head.window)
    with pytest.raises(RuntimeError, match="does not match"):
        other.load_converter({k: v for k, v in state.items() if "q_proj" not in k})
    with pytest.raises(RuntimeError, match="does not match"):
        other.load_converter({**state, "something.else": torch.zeros(1)})
    # the other file of weights: a length, a table, the numbers
    tensors = {"model.encoder.a": torch.arange(6, dtype=torch.float32).reshape(2, 3), "model.decoder.b": torch.ones(2)}
    table, blob = {}, b""
    for name, value in tensors.items():
        raw = value.numpy().tobytes()
        table[name] = {"dtype": "F32", "shape": list(value.shape), "data_offsets": [len(blob), len(blob) + len(raw)]}
        blob += raw
    head = json.dumps({"__metadata__": {"format": "pt"}, **table}).encode()
    path = tmp_path / "weights.safetensors"
    path.write_bytes(struct.pack("<Q", len(head)) + head + blob)
    read = read_safetensors(str(path), prefix="model.encoder.")
    assert list(read) == ["a"] and torch.equal(read["a"], tensors["model.encoder.a"])
    assert TeacherConfig().frame_rate == 50.0


def test_the_speaker_judge_has_the_published_shape_and_hears_a_voice_as_a_vector():
    bank = filterbank()
    assert bank.shape == (201, 80) and abs(float(bank.max()) - 1.0) < 0.05 and float(bank.min()) == 0.0
    wave = voice(held(200.0, 1.0))[::3][None] * 1.0                 # a second at 8 kHz, read as 16: only shapes
    feats = features(wave, bank)
    assert feats.shape == (1, wave.shape[1] // 160 + 1, 80)
    assert float(feats.mean(1).abs().max()) < 1e-3                  # each band's mean over the clip is taken off
    model = Voiceprint.tiny()
    a, b = voice(held(180.0, 1.0)), voice(held(260.0, 1.0), seed=4)
    out = model(torch.stack([a, b]), SR)
    assert out.shape == (2, 16) and bool(torch.isfinite(out).all())
    assert float(model.likeness(a[None], a[None])) > 0.999
    names = set(Voiceprint().state_dict())
    for name in ("blocks.0.conv.conv.weight", "blocks.1.res2net_block.blocks.6.norm.norm.running_mean",
                 "blocks.3.se_block.conv2.conv.bias", "mfa.conv.conv.weight", "asp.tdnn.norm.norm.weight",
                 "asp_bn.norm.bias", "fc.conv.weight"):  # fmt: skip
        assert name in names                                        # as the released file names them
    assert sum(p.numel() for p in Voiceprint().parameters()) == 20_767_552


# ---------------------------------------------------------------------------------------- the key --
def test_a_voice_sings_above_where_it_speaks_and_a_short_clip_is_part_of_a_voice():
    speech = torch.cat([torch.linspace(125.0, 100.0, 60), torch.zeros(20), torch.linspace(118.0, 95.0, 60)])
    spoken = voice_range(speech, "spoken")
    middle = float(speech[speech > 0].median())
    assert abs(spoken["middle"] - middle) < 1 and spoken["kind"] == "spoken"
    assert abs(12 * math.log2(spoken["low"] / middle) + 3) < 0.1
    assert abs(12 * math.log2(spoken["high"] / middle) - 16) < 0.1
    sung = voice_range(torch.full((80,), 220.0), "sung")           # one held note is not a range
    assert abs(12 * math.log2(sung["high"] / sung["low"]) - 19) < 0.1 and sung["low"] < 220 < sung["high"]
    wide = voice_range(torch.linspace(150.0, 600.0, 200), "sung")
    assert wide["low"] < 160 and wide["high"] > 600                # two semitones under its fifth percentile
    unknown = voice_range(torch.zeros(50), "sung")
    assert not unknown["known"] and plan_key(torch.full((40,), 300.0), unknown)["semitones"] == 0
    with pytest.raises(ValueError, match="kind"):
        voice_range(speech, "whispered")


def test_a_soprano_line_goes_down_an_octave_for_a_low_spoken_voice_and_nothing_is_squeezed():
    melody = torch.cat([torch.linspace(300.0, 620.0, 150), torch.zeros(30), torch.linspace(600.0, 330.0, 120)])
    speech = torch.cat([torch.linspace(125.0, 100.0, 60), torch.zeros(20), torch.linspace(118.0, 95.0, 60)])
    plan = plan_for_reference(melody, speech, "octave", "spoken")
    assert plan["semitones"] == -12 and "-12 semitones" in plan["how"] and "spoken" in plan["how"]
    free = plan_for_reference(melody, speech, "free", "spoken")
    assert -17 <= free["semitones"] <= -9 and free["after"]["cost"] <= plan["after"]["cost"] + 1e-6
    assert plan_for_reference(melody, speech, "none", "spoken")["semitones"] == 0
    asked = plan_for_reference(melody, speech, -5, "spoken")
    assert asked["semitones"] == -5 and "still above" in asked["how"]   # said, and sung as written
    with pytest.raises(ValueError, match="octave"):
        plan_key(melody, plan["voice"], "sideways")
    down = moved(melody, plan["semitones"])
    assert torch.equal(down == 0, melody == 0)
    both = melody > 0
    assert float((down[both] / melody[both] - 0.5).abs().max()) < 1e-6   # every interval of the tune as it was
    before, after = outside(melody, plan["voice"]), outside(melody, plan["voice"], -12)
    assert before["above"] > 0.5 and after["above"] < before["above"] and after["cost"] < before["cost"]
    same = plan_for_reference(torch.linspace(100.0, 180.0, 100), speech, "octave", "spoken")
    assert same["semitones"] == 0 and "stays where it is" in same["how"]


def _with_pauses(track: torch.Tensor) -> torch.Tensor:
    """A pitch track as speech has it: its voicing stops at consonants and pauses (0.32 s of sound, 0.12 s without,
    at 25 frames a second). Since 2.9.7 a reference whose voiced sound never breaks is read as sung."""
    track = track.clone()
    for i in range(8, track.numel(), 11):
        track[i : i + 3] = 0.0
    return track


def test_a_reference_that_is_not_named_is_read_as_spoken_unless_its_pitch_ranges_wide():
    # measured on 85 real references and four melodies: planning both readings and taking the smaller move left
    # a man's melody where it was for a woman who was heard speaking (21 of 56 spoken references not as told)
    belt = torch.linspace(259.0, 558.0, 200)                        # a woman's belted line
    low_speech = _with_pauses(torch.cat([torch.linspace(100.0, 86.0, 80), torch.linspace(97.0, 84.0, 80)]))
    spoken = plan_for_reference(belt, low_speech, "octave", "spoken")["semitones"]
    sung = plan_for_reference(belt, low_speech, "octave", "sung")["semitones"]
    untold = plan_for_reference(belt, low_speech, "octave", "auto")
    assert (spoken, sung) == (-12, -24)                             # read as sung, speech sits at the voice's bottom
    assert untold["semitones"] == -12 and untold["voice"]["kind"] == "spoken"
    assert "not said" in untold["how"] and "read as spoken" in untold["how"] and "-24" in untold["how"]
    run = torch.linspace(120.0, 250.0, 200)                         # a man's line, for a woman heard speaking
    her_speech = _with_pauses(torch.cat([torch.linspace(230.0, 195.0, 80), torch.linspace(220.0, 185.0, 80)]))
    told = plan_for_reference(run, her_speech, "octave", "spoken")["semitones"]
    as_sung = plan_for_reference(run, her_speech, "octave", "sung")["semitones"]
    assert (told, as_sung) == (12, 0)                               # the smaller move was 0: under her voice
    assert plan_for_reference(run, her_speech, "octave", "auto")["semitones"] == 12
    wide = torch.linspace(130.0, 330.0, 200)                        # sixteen semitones: nobody speaks like that
    assert plan_for_reference(belt, wide, "octave", "auto")["voice"]["kind"] == "sung"
    assert plan_for_reference(belt, wide, "octave", "auto")["semitones"] == -12
    agree = plan_for_reference(torch.linspace(100.0, 180.0, 100), low_speech, "octave", "auto")
    assert agree["semitones"] == 0 and "not said" not in agree["how"]   # both readings leave it: nothing to say
    nothing = plan_for_reference(belt, torch.zeros(50), "octave", "auto")
    assert nothing["semitones"] == 0 and not nothing["voice"]["known"]


def test_an_accompaniment_can_follow_a_move_that_is_not_an_octave():
    wave = voice(held(220.0, 1.5))
    for semitones in (-3, 4):
        out = transpose(wave, semitones, SR)
        assert out.shape == wave.shape
        got = yin_f0(out[None], SR, 50.0)[0]
        assert abs(1200 * math.log2(float(got[got > 0].median()) / (220.0 * 2 ** (semitones / 12)))) < 15
    assert transpose(wave, 0, SR) is wave and transpose(torch.stack([wave, wave]), 2, SR).shape == (2, wave.numel())


# --------------------------------------------------------------------------------------- the lead --
def test_the_lead_is_what_both_channels_have_and_the_rest_is_given_back_whole():
    lead = voice(held(262.0, 1.5))
    left, right = 0.5 * voice(held(330.0, 1.5), seed=1), 0.5 * voice(held(371.0, 1.5), seed=2)
    stem = torch.stack([lead + left, lead + right])

    def share(part: torch.Tensor, of: torch.Tensor) -> float:      # how much of `of` is in `part`, in dB
        return 20 * math.log10(abs(float((part * of).sum() / (of * of).sum())) + 1e-9)

    got, rest, info = split_lead(stem, SR)
    assert info["split"] and -15 < info["width_db"] < -5 and 0.02 < info["rest_share"] < 0.5
    assert share(got, lead) > -3.0 and share(got, left) < -12 and share(got, right) < -12
    assert float((got + rest.mean(0) - stem.mean(0)).abs().max()) < 1e-5
    mono, nothing, told = split_lead(torch.stack([lead, lead]), SR)
    assert not told["split"] and torch.equal(mono, lead) and float(nothing.abs().max()) == 0.0
    assert stereo_width(torch.stack([lead, lead])) < -60
    one, none, plain = split_lead(lead, SR)
    assert torch.equal(one, lead) and none.shape == (2, lead.numel()) and not plain["split"]


def test_a_stereo_song_is_swapped_to_a_mono_mix_of_its_own_length_with_the_key_in_the_report(monkeypatch):
    import helix_lm.music.conversion as conversion

    lead = voice(vibrato(440.0, 30.0, 5.0, 1.2))
    sides = [0.5 * voice(held(554.0, 1.2), seed=1), 0.5 * voice(held(622.0, 1.2), seed=2)]
    band = 0.02 * torch.randn(2, lead.numel())
    song = torch.stack([lead + sides[0], lead + sides[1]]) + band
    reference = voice(held(120.0, 1.0), seed=6)
    seen = {}

    def separate(wave, sample_rate, stereo=False):                 # a separator that is right, to test what follows
        seen["stereo"] = stereo and wave.dim() == 2
        return {"vocals": wave - band, "other": band} if stereo else {"vocals": wave, "other": torch.zeros_like(wave)}

    monkeypatch.setattr(conversion, "try_pretrained", lambda: separate)
    mix, report = swap_voice(song, reference, SR, converter=Converter(), reference_kind="spoken", key="octave")
    assert mix.shape == (song.shape[1],) and bool(torch.isfinite(mix).all()) and seen["stereo"]
    assert report.range_action == "moved -12 semitones" and any("-12 semitones" in note for note in report.notes)
    assert any("lead taken from the middle" in note and "kept as it is" in note for note in report.notes)
    dropped = swap_voice(song, reference, SR, converter=Converter(), reference_kind="spoken", backing="drop")[1]
    assert any("left out" in note for note in dropped.notes)
    free = swap_voice(song, reference, SR, converter=Converter(), reference_kind="spoken", key=-5)[1]
    assert free.range_action == "moved -5 semitones" and any("accompaniment was moved -5" in n for n in free.notes)
    monkeypatch.setattr(conversion, "try_pretrained", lambda: None)
    asked = swap_voice(song.mean(0), reference, SR, converter=Converter(), key=0)[1]
    assert asked.range_action == "as is" and not any("accompaniment was moved" in n for n in asked.notes)
    with pytest.raises(ValueError, match="backing"):
        swap_voice(song, reference, SR, backing="mute")


# ------------------------------------------------------------------------------------ the texture --
def test_the_breath_of_a_conversion_comes_from_the_voice_asked_for():
    torch.manual_seed(0)
    noise = torch.rand(2, 200, 34) * 0.3 + 0.2
    f0 = torch.full((2, 200), 220.0)
    f0[:, :40] = 0
    own = texture_of(noise, f0)
    assert own.shape == (2, 4) and bool(torch.isnan(texture_of(noise, torch.zeros(2, 200))).all())
    new = torch.tensor([[0.3, 0.5, 0.4, 0.6], [float("nan")] * 4])
    out = with_texture(noise, f0, new)
    assert float((texture_of(out, f0)[0] - new[0]).abs().max()) < 1e-5
    assert torch.equal(out[:, :40], noise[:, :40])                  # the consonants and breaths stay where measured
    assert torch.equal(out[1], noise[1]) and torch.equal(out[..., 4:], noise[..., 4:])
    spread = lambda x: x[0, 40:, 0].std()  # noqa: E731
    assert abs(float(spread(out) - spread(noise))) < 1e-5           # what changes from frame to frame is the clip's
    assert with_texture(noise, f0, new, amount=0.0) is noise
    half = with_texture(noise, f0, new, amount=0.5)
    assert abs(float(texture_of(half, f0)[0, 0]) - float((own[0, 0] + new[0, 0]) / 2)) < 1e-5
    assert float(with_texture(noise, f0, torch.full((2, 4), 9.0))[0, 40:, 0].max()) == 1.0


@pytest.fixture(scope="module")
def mel():
    return MelCodec.tiny(64).eval()


@pytest.fixture(scope="module")
def small(mel):
    torch.manual_seed(0)
    config = TriStreamConfig.named(
        "ts-tiny", frame_dim=mel.config.dim, sample_rate=SR, semantic_codebook=mel.config.codebook_size,
        frame_rate=mel.config.frame_rate, noise_input="measured", guide_prompt=True, trunk_block=32,
        lookahead_frames=32, level_peak=0.95, prompt_seconds=0.5,
    )  # fmt: skip
    model = TriStreamForSinging(config).eval()
    return model, SpeakerEncoder(frame_dim=mel.config.dim, embedding_dim=config.speaker_dim).eval()


def test_a_conversion_takes_its_breath_from_the_reference_and_judges_its_tries_by_ear(mel, small):
    model, speaker = small
    converter = Converter(model, mel, speaker)
    converter.candidates, converter.texture = 2, 1.0
    vocal = voice(vibrato(210.0, 30.0, 5.0, 0.8))
    reference = voice(held(320.0, 1.0), noise=0.05, seed=3)
    f0 = yin_f0(vocal[None], SR, RATE, centre=0.5)[0]
    seen = {}
    plain = model.sample
    model.sample = lambda batch, **kw: seen.setdefault("noise", batch["noise"].clone()) is None or plain(batch, **kw)
    try:
        out, how = converter.convert(vocal, f0, converter.embed(reference, SR), SR, steps=2, reference=reference)
        assert out.shape == vocal.shape and "breath and roughness set to the new voice's" in how
        # since 2.9.7 the model's own speaker encoder does not pick the tries (not on the whole try, not on its
        # held notes): the voice is heard by the judge, and the report says when there is none (as in the tests)
        assert "the best of 2 tries by words, pitch and consonants, with the voice not heard" in how
        textured = seen.pop("noise")
        converter.texture = 0.0
        _, how = converter.convert(vocal, f0, converter.embed(reference, SR), SR, steps=2, reference=reference)
        assert "breath" not in how
        assert not torch.equal(textured, seen["noise"])             # the noise stream was told another voice
    finally:
        model.sample = plain
    assert converter._texture is None                               # nothing is carried into the next conversion


def test_a_held_note_is_found_through_its_vibrato_and_a_glide_is_not_one():
    f0 = torch.cat([torch.full((60,), 220.0), torch.zeros(10),
                    220 * 2 ** (torch.sin(torch.arange(80) * 2 * math.pi * 6 / RATE) * 0.8 / 12),
                    torch.linspace(200.0, 400.0, 60)])  # fmt: skip
    mask = held_mask(f0, RATE)
    assert int(mask[:60].sum()) == 60 and int(mask[60:70].sum()) == 0 and int(mask[70:150].sum()) == 80
    assert int(mask[160:].sum()) == 0 and int(held_mask(torch.zeros(50), RATE).sum()) == 0


# ------------------------------------------------------------------------------------- the parity --
def test_a_caller_that_leaves_out_what_training_always_gives_gets_the_plain_values(mel, small):
    model, speaker = small
    torch.manual_seed(1)
    wave = torch.stack([voice(held(200.0, 0.6)), voice(held(260.0, 0.6), seed=1)])
    from helix_lm.music.inputs import clip_inputs

    made = clip_inputs(mel, model.config, wave, SR)
    base = {"source": made["source"], "noise": made["noise"], "frames": made["frames"], "semantic": made["semantic"],
            "phonemes": torch.full((2, 1), -1), "speaker": speaker(made["frames"])}  # fmt: skip
    lyric = torch.zeros(2, 1, model.config.hidden)
    with torch.no_grad():
        bare = model.encode_filter(base, lyric, None, None)
        given = model.encode_filter({**base, "technique": torch.zeros(2, dtype=torch.long),
                                     "accent": torch.zeros(2, dtype=torch.long), "quality": torch.ones(2)},
                                    lyric, None, None)  # fmt: skip
        belted = model.encode_filter({**base, "technique": torch.full((2,), 6)}, lyric, None, None)
        rough = model.encode_filter({**base, "quality": torch.full((2,), 0.6)}, lyric, None, None)
    assert torch.equal(bare, given)                                 # until 2.8 two inputs were simply missing
    assert not torch.equal(bare, belted) and not torch.equal(bare, rough)
    assert ALWAYS_GIVEN == ("technique", "accent")


def test_the_hard_kinds_are_drawn_more_often_and_the_shares_of_speech_and_song_stay():
    tags = [ClipTags(singer=f"s{i}", technique="belt" if i < 2 else "plain") for i in range(10)]
    tags += [ClipTags(singer=f"p{i}", domain="speech") for i in range(10)]
    boost = torch.tensor([2.0 if distill.is_hard(t.technique) and t.domain != "speech" else 1.0 for t in tags])
    plain = mixture_weights(tags, 0.3, range_balance=False, accent_balance=False)
    drawn = mixture_weights(tags, 0.3, range_balance=False, accent_balance=False, boost=boost)
    assert abs(float(drawn[:10].sum()) - 0.7) < 1e-6 and abs(float(drawn[10:].sum()) - 0.3) < 1e-6
    assert abs(float(drawn[0] / drawn[5]) - 2.0) < 1e-5 and torch.allclose(drawn[10:], plain[10:])
    for name in ("belt", "f1_arpeggios_c_fast_forte", "trillo", "vibrato", "messa", "runs"):
        assert distill.is_hard(name)
    assert not distill.is_hard("plain") and not distill.is_hard("") and not distill.is_hard(None)


# -------------------------------------------------------------------------------------- the pairs --
def test_who_sings_whom_puts_the_hard_takes_first_and_never_pairs_a_singer_with_themselves():
    sources = [{"singer": f"s{i % 4}", "technique": "belt" if i < 3 else "plain", "centre": 200.0 + 40 * i}
               for i in range(8)]  # fmt: skip
    voices = [{"singer": f"s{i % 4}", "domain": "singing", "centre": 150.0 + 60 * i} for i in range(8)]
    voices += [{"singer": f"p{i}", "domain": "speech", "centre": 0.0} for i in range(6)]
    pairs = distill.plan_pairs(sources, voices, 40, speech_share=0.35, seed=3)
    assert len(pairs) == 40 and pairs == distill.plan_pairs(sources, voices, 40, speech_share=0.35, seed=3)
    assert pairs != distill.plan_pairs(sources, voices, 40, speech_share=0.35, seed=4)
    assert sorted(a for a, _ in pairs[:3]) == [0, 1, 2]             # the belts first
    assert sorted(a for a, _ in pairs[:8]) == list(range(8))        # every take once before any twice
    assert all(sources[a]["singer"] != voices[b]["singer"] for a, b in pairs)
    spoken = sum(voices[b]["domain"] == "speech" for _, b in pairs) / 40
    assert 0.15 < spoken < 0.6
    assert distill.plan_pairs(sources, [], 5) == [] and distill.plan_pairs([], voices, 5) == []
    only = distill.plan_pairs(sources, [v for v in voices if v["domain"] == "speech"], 6, speech_share=0.0)
    assert len(only) == 6                                           # no sung voice to show: the spoken ones are used
    assert distill.centre_of(100.0, 400.0) == 200.0 and distill.centre_of(0.0, 400.0) == 0.0


def test_the_words_two_voices_share_are_in_how_the_features_move():
    torch.manual_seed(0)
    theirs = torch.randn(2, 120, 16).cumsum(1)
    same = theirs * 0.7 + 3.0 + 0.3 * torch.randn(2, 120, 16)      # another voice: scaled, moved, a little rough
    kept, floor = distill.words_kept(theirs, same)
    assert bool((kept > floor).all()) and bool((kept > 0.8).all())
    other, least = distill.words_kept(theirs, torch.randn(2, 120, 16).cumsum(1))
    assert bool((other < least + 0.4).all()) and bool((other < kept).all())
    short, _ = distill.words_kept(theirs, same[:, :50])
    assert short.shape == (2,)


def test_a_rendition_is_judged_and_the_worst_are_dropped(mel):
    torch.manual_seed(0)
    takes = torch.stack([voice(vibrato(220.0, 40.0, 5.5, 1.5)), voice(vibrato(330.0, 40.0, 5.0, 1.5), seed=1)])
    shown = torch.stack([voice(held(140.0, 1.0), seed=2), voice(held(250.0, 1.0), seed=3)])
    stand_in = distill.StandInTeacher()
    take_f0, voice_f0 = distill.teacher_pitch(takes), distill.teacher_pitch(shown)
    shift = distill.shift_for(take_f0, voice_f0, [True, False], [True, False])
    assert shift.tolist()[0] % 12 == 0                              # the first row by whole octaves
    made, used = stand_in.convert(takes, shown, take_f0, voice_f0, shift=shift)
    assert made.shape == takes.shape and torch.equal(used, shift)
    scores = distill.judge(mel, takes, made, shown, shift, SR)
    assert set(scores) == {"gross", "fine_cents", "voicing", "lag_ms", "words", "words_floor", "voice", "apart",
                           "level", "clipped", "onsets"}  # fmt: skip
    assert all(v.shape == (2,) and bool(torch.isfinite(v).all()) for v in scores.values())
    assert bool((scores["gross"] < 0.1).all()) and bool((scores["fine_cents"] < 50).all())
    assert bool((scores["voicing"] > 0.8).all())
    wrong = distill.judge(mel, takes, made, shown, shift + 5, SR)   # asked for another key than it was sung in
    assert bool((wrong["gross"] > 0.5).all()) and not bool(distill.passes(wrong).any())
    lenient = distill.Limits(1.0, 1e9, 0.0, -9.0, 0.0, 1.0, 0.0)
    assert bool(distill.passes({**scores, "words": scores["words_floor"] + 1}, lenient).all())
    assert bool((distill.merit(scores) > distill.merit(wrong)).all())
    heard = distill.judge(mel, takes, made, shown, shift, SR, voices=lambda wave: distill.timbre(wave))
    assert heard["voice"].shape == (2,) and bool(torch.isfinite(heard["voice"]).all())
    rows = [{"passed": True, "merit": m} for m in (0.9, 0.1, 0.5, 0.7)] + [{"passed": False, "merit": 2.0}]
    assert distill.choose(rows, 0.25) == [True, False, True, True, False]
    assert distill.choose(rows, 0.0) == [True, True, True, True, False] and distill.choose([], 0.25) == []
    assert distill.timbre(takes).shape == (2, 20)


def run_check(tmp_path, monkeypatch, *more) -> str:
    monkeypatch.setenv("HELIX_SESSION_HOURS", "0")
    monkeypatch.setenv("HELIX_REHEARSAL_SECONDS", "1")
    monkeypatch.setenv("HELIX_FORCE_BF16", "1")
    monkeypatch.setenv("HELIX_SKIP_DISK_CHECK", "1")
    said = []
    monkeypatch.setattr(molab, "log", lambda *parts: said.append(" ".join(map(str, parts))))
    code = molab.main(["--root", str(tmp_path), "--hf-repo", "", "--emilia-hours", "0", "--skip", "vocalset",
                       "slakh2100", "--size", "ts-tiny", "--batch", "4", "--loader-mode", "thread",
                       "--loader-workers", "2", "--clip-seconds", "3", "--stage", "check", *more])  # fmt: skip
    text = "\n".join(said)
    assert code == 0, text[-4000:]
    return text


def test_the_rehearsal_makes_pairs_with_the_teacher_and_teaches_from_them(tmp_path, monkeypatch):
    assert os.environ.get("HELIX_TINY_PRETRAINED") == "1"           # conftest: stand-ins, nothing downloaded
    text = run_check(tmp_path, monkeypatch, "--backend", "pretrained", "--teacher-hours", "0.01")
    assert "check: the teacher is fetched and converts here" in text
    assert "rehearsal: teacher" in text and "4 pairs made, 4 within every limit, 4 kept" in text
    assert "4 pairs from the teacher; 0.1% of the conversion batches are pairs (40% once there are 2,000" in text
    assert "the first lesson on pairs from the teacher" in text
    assert "singers also read their words; 50% of their sung clips are taught with the spoken take" in text
    assert "clips of the hard kinds of singing are drawn 2 times as often" in text
    assert "every training stage ran, saved and resumed" in text
    assert "breath and roughness set to the new voice's" in text    # the conversion at the end, as in use
    assert "rehearsal: evaluation (two clips, the benchmark left out)" in text
    assert "eval, belting: 2 clips; the model's own singing passed the gates on" in text and "[bench]" not in text


def test_without_teacher_hours_the_stage_has_nothing_to_do_and_a_failing_teacher_stops_nothing(tmp_path, monkeypatch):
    text = run_check(tmp_path, monkeypatch, "--backend", "pretrained")
    assert "teacher stage skipped (--teacher-hours 0)" in text and "pairs from the teacher" not in text
    assert "check: the teacher is fetched" not in text
    args = molab.argparse.Namespace(teacher_hours=0.0, root=str(tmp_path))
    assert not molab.teacher_on(args) and molab.complete(tmp_path, "teacher", args) is False   # no marker yet
    said = []
    monkeypatch.setattr(molab, "log", lambda *parts: said.append(" ".join(map(str, parts))))
    molab.stage_teacher(args)
    assert molab.complete(tmp_path, "teacher", args) and "skipped" in said[-1]
    assert molab.kept_pairs(tmp_path) == []
    asked = molab.argparse.Namespace(teacher_hours=0.5, root=str(tmp_path))
    assert molab.teacher_on(asked) and not molab.complete(tmp_path, "teacher", asked)   # hours asked, no pairs here
    (tmp_path / "teacher").mkdir()
    (tmp_path / "teacher" / "manifest.json").write_text(json.dumps({"pairs": [{"file": "pairs/0.wav"}]}))
    (tmp_path / "teacher" / "state.json").write_text(json.dumps({"hours": 0.2, "exhausted": False}))
    assert not molab.complete(tmp_path, "teacher", asked)           # stopped at 0.2 h of 0.5: it goes on
    (tmp_path / "teacher" / "state.json").write_text(json.dumps({"hours": 0.2, "exhausted": True}))
    assert molab.complete(tmp_path, "teacher", asked)               # nothing left to make
    assert molab.kept_pairs(tmp_path) == []                         # a pair whose file is not here is not a lesson
    assert "teacher" in molab.STAGES and molab.STAGES.index("teacher") < molab.STAGES.index("train")


def test_a_stage_of_the_rehearsal_goes_on_until_it_has_taken_a_step(tmp_path):
    # the rehearsal gives a stage a second or two. When the guard skipped the one step that fitted (a loss that
    # is not a number), the stage read as one that cannot train, and the whole check failed on a healthy machine
    quick = molab.argparse.Namespace(every_lesson=True)
    assert molab.one_more(quick, 0, tmp_path) and not molab.one_more(quick, 1, tmp_path)
    assert molab.one_more(quick, 3, tmp_path, least=4) and not molab.one_more(quick, 4, tmp_path, least=4)
    assert not molab.one_more(molab.argparse.Namespace(), 0, tmp_path)   # a paid run ends when its hours do
    (tmp_path / "stop").write_text("")
    assert not molab.one_more(quick, 0, tmp_path)                        # and a stop that was asked for is a stop


def test_a_singers_spoken_take_counts_as_speech_whatever_set_it_came_in(tmp_path):
    # VocalSet's singers also read the words of their songs. Those takes were prepared as singing, drawn as
    # singing and given to the teacher to "sing"; they are the one place a voice speaks and sings in the same set
    assert molab.spoken_take("raw/vocalset/FULL/female1/excerpts/spoken/f1_row_spoken.wav")
    assert molab.spoken_take(tmp_path / "anywhere" / "m3_caro_spoken.wav")
    assert not molab.spoken_take("raw/vocalset/FULL/female1/arpeggios/belt/f1_arpeggios_belt_c_a.wav")
    assert not molab.spoken_take("raw/emilia-yodas/extracted/EN-B000000/EN_B00000_S00001_W000000.wav")
    tags = {"singer": "vocalset/f1", "technique": "plain", "domain": "singing"}
    clips = [
        {"path": "FULL/female1/excerpts/spoken/f1_row_spoken.wav", "accepted": True, "tags": dict(tags)},
        {"path": "FULL/female1/arpeggios/belt/f1_arpeggios_belt_c_a.wav", "accepted": True,
         "tags": {**tags, "technique": "belting"}},
        {"path": "FULL/female1/excerpts/spoken/f1_dona_spoken.wav", "accepted": False, "tags": None},
    ]  # fmt: skip
    folder = tmp_path / "prepared" / "raw_vocalset"
    folder.mkdir(parents=True)
    (folder / "manifest.json").write_text(json.dumps({"clips": clips}))
    for clip in clips[:2]:  # an accepted clip has its vocal and its pitch on the disk
        stem = Path(clip["path"]).stem
        (folder / f"{stem}.vocal.wav").write_bytes(b"\0" * 100)
        (folder / f"{stem}.f0.pt").write_bytes(b"\0" * 10)
    records = molab.prepared_records(tmp_path)
    assert [r["tags"]["domain"] for r in records] == ["speech", "singing"]      # the rejected take is left out
    assert records[0]["dir"] == str(folder) and records[1]["tags"]["technique"] == "belting"
    assert json.loads((folder / "manifest.json").read_text())["clips"][0]["tags"]["domain"] == "singing"  # as it was


class FolderHub:
    """A repo in a folder: what the calls of the pairs' mirror leave on the Hub, and what a pull finds there."""

    def __init__(self, folder):
        self.folder, self.uploads = folder, []

    def _put(self, name, what):
        target = self.folder / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(what, bytes):
            target.write_bytes(what)
        else:
            shutil.copy2(what, target)

    def create_commit(self, repo_id, operations, commit_message=None):
        for operation in operations:
            self._put(operation.path_in_repo, operation.path_or_fileobj)
            if operation.path_in_repo.endswith(".tar"):
                self.uploads.append(operation.path_in_repo)

    def files(self):
        return {str(p.relative_to(self.folder)) for p in self.folder.rglob("*") if p.is_file()}

    def list_repo_files(self, repo_id):
        return sorted(self.files())

    def hf_hub_download(self, repo_id, filename, local_dir=None, **unused):
        to = Path(local_dir) / filename
        to.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(self.folder / filename, to)
        return str(to)

    def fetch(self, cache):
        def get(name):
            to = cache / name
            to.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(self.folder / name, to)
            return str(to)

        return get


def pairs_on_disk(root, count, hours=0.4):
    folder = root / "teacher"
    (folder / "pairs").mkdir(parents=True, exist_ok=True)
    rows = [{"key": f"take{n}|voice{n % 3}", "file": f"pairs/{n:06d}.wav"} for n in range(count)]
    for n, row in enumerate(rows):
        (folder / row["file"]).write_bytes(bytes([n]) * 100)
    (folder / "pairs.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows) + '{"key": "cut o')
    (folder / "state.json").write_text(json.dumps({"hours": hours, "exhausted": False}))
    return rows


def test_the_teachers_pairs_go_to_a_private_repo_once_and_come_back_on_a_new_machine(tmp_path, monkeypatch):
    # a session ends and the next one starts on another machine. Without this the stage made its pairs again
    # there, with all of its hours, in every session of the run
    said = []
    hub = FolderHub(tmp_path / "hub")
    monkeypatch.setattr(molab, "PAIRS_PER_SHARD", 2)
    monkeypatch.setattr(molab, "token", lambda: "a-token")
    monkeypatch.setattr(molab, "hub_api", lambda: hub)
    monkeypatch.setattr(molab, "log", lambda *parts: said.append(" ".join(map(str, parts))))
    first = tmp_path / "first"
    rows = pairs_on_disk(first, 5)
    here = molab.argparse.Namespace(hf_repo="someone/run", public=False, teacher_hours=1.0, root=str(first))
    assert len(molab.pair_rows(first / "teacher")) == 5 and molab.pair_number(rows[4]) == 4   # no cut-off line
    assert molab.push_pairs(here, first, finished_only=True)
    assert hub.uploads == ["teacher/pairs-00000.tar", "teacher/pairs-00001.tar"]     # the fifth: a tar still filling
    assert json.loads((hub.folder / "teacher" / "index.json").read_text())["rows"] == 4
    assert molab.push_pairs(here, first) and hub.uploads[2:] == ["teacher/pairs-00002.tar"]
    assert molab.push_pairs(here, first) and len(hub.uploads) == 3                   # nothing is sent twice
    assert not list((first / "teacher").glob("*.tar"))                               # and no tar is left on the disk

    second = tmp_path / "second"
    there = molab.argparse.Namespace(hf_repo="someone/run", public=False, teacher_hours=1.0, root=str(second))
    assert molab.pull_pairs(there, second, hub.files(), hub.fetch(second / "hf" / "pull")) == 5
    assert [row["key"] for row in molab.pair_rows(second / "teacher")] == [row["key"] for row in rows]
    assert (second / "teacher" / "pairs" / "000003.wav").read_bytes() == bytes([3]) * 100
    assert molab.teacher_state(second)["hours"] == 0.4                               # the hours spent come along
    assert molab.push_pairs(there, second) and len(hub.uploads) == 3                 # what came from there stays
    assert molab.pull_pairs(there, second, hub.files(), hub.fetch(second / "hf" / "pull")) == 5   # nor pulled twice
    assert sum("pairs of the teacher pulled" in line for line in said) == 1
    (second / "teacher" / "pairs" / "000005.wav").write_bytes(b"\x05" * 100)         # the stage goes on there
    assert (second / "teacher" / "pairs.jsonl").read_text().endswith('{"key": "cut o')   # half a line came along
    assert len(molab.pair_rows(second / "teacher", mend=True)) == 5                  # the stage starts by mending it
    with (second / "teacher" / "pairs.jsonl").open("a") as handle:
        handle.write(json.dumps({"key": "take5|voice2", "file": "pairs/000005.wav"}) + "\n")
    assert molab.push_pairs(there, second) and hub.uploads[3:] == ["teacher/pairs-00002.tar"]   # the tar that grew
    assert json.loads((hub.folder / "teacher" / "index.json").read_text())["rows"] == 6

    third = tmp_path / "third"
    off = molab.argparse.Namespace(hf_repo="someone/run", public=False, teacher_hours=0.0, root=str(third))
    assert molab.pull_pairs(off, third, hub.files(), hub.fetch(tmp_path / "cache")) == 0    # no teacher asked for
    open_repo = molab.argparse.Namespace(hf_repo="someone/run", public=True, teacher_hours=1.0, root=str(first))
    assert not molab.push_pairs(open_repo, first) and len(hub.uploads) == 4          # a rendition is a real voice
    assert "not sent to a public repo" in said[-1]
    no_repo = molab.argparse.Namespace(hf_repo="", public=False, teacher_hours=1.0, root=str(first))
    assert not molab.push_pairs(no_repo, first)

    def broken():
        raise OSError("no route to the Hub")

    monkeypatch.setattr(molab, "hub_api", broken)
    (first / "teacher" / "sent.json").unlink()
    assert not molab.push_pairs(here, first) and "were not sent (OSError" in said[-1]   # a help, never a stop


def test_a_tar_from_the_hub_is_not_trusted_with_where_it_writes(tmp_path, monkeypatch):
    import io
    import tarfile

    monkeypatch.setattr(molab, "log", lambda *parts: None)
    hub = FolderHub(tmp_path / "hub")
    (hub.folder / "teacher").mkdir(parents=True)
    with tarfile.open(hub.folder / "teacher" / "pairs-00000.tar", "w") as tar:
        for name in ("pairs/000000.wav", "../outside.wav", "pairs/../../outside.wav", "pairs/notes.txt",
                     "/tmp/outside.wav"):  # fmt: skip
            member = tarfile.TarInfo(name)
            member.size = 4
            tar.addfile(member, io.BytesIO(b"RIFF"))
    index = {"per_shard": 2000, "rows": 1, "shards": {"pairs-00000.tar": 1, "../../else.tar": 1}}
    (hub.folder / "teacher" / "index.json").write_text(json.dumps(index))
    (hub.folder / "teacher" / "pairs.jsonl").write_text(json.dumps({"key": "a|b", "file": "pairs/000000.wav"}) + "\n")
    root = tmp_path / "run" / "deep"
    args = molab.argparse.Namespace(hf_repo="someone/run", public=False, teacher_hours=1.0, root=str(root))
    assert molab.pull_pairs(args, root, hub.files(), hub.fetch(tmp_path / "cache")) == 1
    written = sorted(str(p.relative_to(tmp_path / "run")) for p in (tmp_path / "run").rglob("*") if p.is_file())
    assert written == ["deep/teacher/pairs.jsonl", "deep/teacher/pairs/000000.wav", "deep/teacher/sent.json"]
    assert not list(tmp_path.glob("outside.wav")) and not (tmp_path / "run" / "outside.wav").exists()


def test_evaluation_takes_its_clips_in_turn_from_every_kind_and_singer():
    # the first fifty clips in the order of the files were one singer's arpeggios: a model that slips on a
    # belt or on a fast run was scored on neither
    names = ("belting", "vibrato", "trillo", "trill", "fast_forte", "fast_piano", "messa", "plain", "", "breathy")
    kinds = [distill.kind_of(name) for name in names]
    assert kinds == ["belting", "vibrato", "trills", "trills", "fast runs", "fast runs", "swells", "other", "other",
                     "other"]  # fmt: skip
    assert all(distill.is_hard(name) == (kind != "other") for name, kind in zip(names, kinds, strict=True))
    clips = [("belt", 1), ("belt", 2), ("belt", 3), ("run", 1), ("plain", 1), ("plain", 2)]
    assert molab.spread_over(clips, lambda clip: clip[0], 4) == [("belt", 1), ("run", 1), ("plain", 1), ("belt", 2)]
    assert molab.spread_over(clips, lambda clip: clip[0], 99) == [("belt", 1), ("run", 1), ("plain", 1), ("belt", 2),
                                                                  ("plain", 2), ("belt", 3)]  # fmt: skip
    assert molab.spread_over([], len, 3) == [] and molab.spread_over(clips, lambda clip: clip[0], 0) == []


def test_a_pair_names_its_clips_and_not_where_they_were_on_the_machine_that_made_it(tmp_path):
    # a row held "/workspace/run/prepared/raw_vocalset" and the path of the raw file: on the next machine, or
    # under another root, every lesson on pairs would have failed to find its take
    old = {"dir": "/somewhere/else/prepared/raw_vocalset", "path": "/somewhere/else/raw/vocalset/f1/f1_belt_a.wav"}
    new = {"dir": "raw_vocalset", "path": "f1_belt_a.wav"}
    want = tmp_path / "prepared" / "raw_vocalset" / "f1_belt_a.vocal.wav"
    assert molab.prepared_file(tmp_path, old) == want == molab.prepared_file(tmp_path, new)
    voice = {"dir": "raw_vocalset", "path": "m2_row_spoken.wav", "singer": "vocalset/m2", "domain": "singing"}
    rows = [{"file": f"pairs/{n:06d}.wav", "source": dict(new), "voice": dict(voice), "forward": True}
            for n in range(2)]  # fmt: skip
    rows[1]["source"]["path"] = "f1_gone.wav"                      # a take that was not prepared on this machine
    (tmp_path / "teacher" / "pairs").mkdir(parents=True)
    (tmp_path / "teacher" / "manifest.json").write_text(json.dumps({"pairs": rows}))
    for row in rows:
        (tmp_path / "teacher" / row["file"]).write_bytes(b"RIFF")
    assert molab.kept_pairs(tmp_path) == []                         # no take here yet: nothing to teach from
    want.parent.mkdir(parents=True)
    want.write_bytes(b"RIFF")
    kept = molab.kept_pairs(tmp_path)
    assert [row["file"] for row in kept] == ["pairs/000000.wav"] and kept[0]["forward"] is False   # no voice clip
    (want.parent / "m2_row_spoken.vocal.wav").write_bytes(b"RIFF")
    assert molab.kept_pairs(tmp_path)[0]["forward"] is True


def test_a_renditions_notes_are_judged_where_they_line_up_with_the_take():
    # on real takes the teacher sang the right notes 8 to 16 ms early or late. Frame against frame a fast run
    # then read 62 to 66 cents wrong, and the takes the pairs are made for were the ones turned away
    scale = [0, 2, 4, 5, 7, 9, 11, 12, 11, 9, 7, 5, 4, 2]
    per = int(0.1 * RATE)
    asked = 330.0 * 2 ** (torch.tensor([scale[(i // per) % len(scale)] for i in range(400)]).float() / 12)
    asked[50:60] = 0.0                                              # a breath
    early = torch.roll(asked, -1)                                   # the same notes, a frame early
    kept = distill.melody_kept(asked[None], early[None], RATE)
    assert float(kept["fine_cents"]) < 1 and float(kept["gross"]) == 0
    assert float(kept["lag_ms"]) == pytest.approx(-10.67, abs=0.1)
    plain = distill.melody_kept(asked[None], early[None], RATE, reach_seconds=0.0)
    assert float(plain["fine_cents"]) > 40 and float(plain["lag_ms"]) == 0     # frame against frame: "out of tune"
    sharp = distill.melody_kept(asked[None], (asked * 2 ** (60 / 1200))[None], RATE)
    assert float(sharp["fine_cents"]) == pytest.approx(60, abs=1) and float(sharp["lag_ms"]) == 0   # no lag helps
    other = distill.melody_kept(asked[None], (asked * 2 ** (7 / 12))[None], RATE)
    assert float(other["gross"]) > 0.9                              # other notes are other notes at any lag
    both = distill.melody_kept(torch.stack([asked, asked]), torch.stack([early, asked]), RATE)
    assert both["lag_ms"].tolist() == pytest.approx([-10.67, 0.0], abs=0.1)    # each row at its own lag
    assert int(0.022 * 25.0) == 0                                   # frames of 40 ms: nothing is slid


def test_the_command_line_swap_takes_a_stereo_song_a_key_and_what_the_reference_is(tmp_path, capsys, monkeypatch):
    soundfile = pytest.importorskip("soundfile")
    import helix_lm.music.conversion as conversion
    from helix_lm.cli import main

    lead = voice(vibrato(440.0, 30.0, 5.0, 1.2))
    band = 0.02 * torch.randn(2, lead.numel())
    song = torch.stack([lead + 0.5 * voice(held(554.0, 1.2), seed=1), lead + 0.5 * voice(held(622.0, 1.2), seed=2)])
    soundfile.write(str(tmp_path / "song.wav"), (song + band).T.numpy(), SR)
    soundfile.write(str(tmp_path / "voice.wav"), voice(held(120.0, 1.0), seed=6).numpy(), SR)
    seen = {}

    def separate(wave, sample_rate, stereo=False):
        seen["stereo"] = stereo and wave.dim() == 2
        return {"vocals": wave, "other": torch.zeros_like(wave)}

    monkeypatch.setattr(conversion, "try_pretrained", lambda: separate)
    out = tmp_path / "out.wav"
    base = ["music", "swap", str(tmp_path / "song.wav"), str(tmp_path / "voice.wav"), "--sample-rate", str(SR),
            "--out", str(out)]  # fmt: skip
    assert main([*base, "--reference-kind", "spoken", "--backing", "drop"]) == 0 and out.exists()
    said = capsys.readouterr().out
    assert seen["stereo"] and "moved -12 semitones" in said and "left out" in said      # both channels were read
    assert main([*base, "--key", "-5"]) == 0 and "moved -5 semitones" in capsys.readouterr().out
    assert main([*base, "--key", "none"]) == 0 and "as is" in capsys.readouterr().out


def test_the_teacher_converts_under_the_casts_a_gpu_makes():
    # on a GPU the conversion runs in half precision, and nothing here has run on one. The same kind of casts
    # on the CPU: every part that cannot take them (the transforms, the vocoder's way back to sound) has to be
    # in full precision already, and the sound has to stay what it was
    teacher = Teacher.tiny(0)
    t = torch.arange(2 * SR) / SR
    source = (0.3 * torch.sin(2 * math.pi * 220 * t))[None].repeat(2, 1)
    prompt = (0.3 * torch.sin(2 * math.pi * 150 * t[:SR]))[None].repeat(2, 1)
    take_f0, voice_f0 = distill.teacher_pitch(source), distill.teacher_pitch(prompt)
    noise = torch.randn(2, take_f0.shape[1], teacher.config.num_mels, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        plain, _ = teacher.convert(source, prompt, take_f0, voice_f0, shift=0, steps=4, noise=noise)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            cast, _ = teacher.convert(source, prompt, take_f0, voice_f0, shift=0, steps=4, noise=noise)
    assert cast.dtype == torch.float32 and cast.shape == plain.shape and bool(torch.isfinite(cast).all())
    assert float((plain - cast).abs().max()) < 0.05 * float(plain.abs().max())


def test_a_stop_asked_for_during_the_benchmark_ends_it_at_its_next_line():
    # found when a run was stopped here: the benchmark does not look at the stop flag, and the stop was answered
    # only when the benchmark was over. Its log now ends it
    lines = []
    say = molab.stops(lambda *parts: lines.append(" ".join(map(str, parts))))
    say("[bench] a task", 12, "rows")
    assert lines == ["[bench] a task 12 rows"]
    molab.STOP.set()
    try:
        with pytest.raises(KeyboardInterrupt, match="stopped as asked"):
            say("[bench] the next task")
    finally:
        molab.STOP.clear()
    assert lines[-1] == "[bench] the next task"                     # the line is said first: it is on record


def test_with_the_codec_of_this_package_no_pairs_are_made_and_the_hours_go_to_training(monkeypatch):
    # a rendition's words are checked with the pretrained content model's features. The codec trained in the
    # run gives codes only, and codes know the singer: its pairs would go unchecked, so none are made
    said = []
    monkeypatch.setattr(molab, "log", lambda *parts: said.append(" ".join(map(str, parts))))
    args = molab.argparse.Namespace(backend="own", root="/nowhere", codec_hours=4.0, refiner_hours=1.0,
                                    train_hours=5.0, teacher_hours=1.5)  # fmt: skip
    assert molab.settle_backend(args) == "own"
    assert (args.teacher_hours, args.train_hours, args.codec_hours) == (0.0, 6.5, 4.0)
    assert not molab.teacher_on(args) and "none are made" in said[-1]
    kept = molab.argparse.Namespace(backend="pretrained", root="/nowhere", codec_hours=4.0, refiner_hours=1.0,
                                    train_hours=5.0, teacher_hours=1.5)  # fmt: skip
    assert molab.settle_backend(kept) == "pretrained"
    assert (kept.teacher_hours, kept.train_hours, kept.codec_hours) == (1.5, 10.0, 0.0)
