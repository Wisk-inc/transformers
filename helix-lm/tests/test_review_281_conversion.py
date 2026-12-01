# Copyright 2026 Nathan. Licensed under the Apache License, Version 2.0.
"""What the 2.8.1 review found in song conversion. Each of these failed on 2.8.0; nothing is downloaded."""

import math

import pytest
import torch

from helix_lm.audio import MelCodec, SpeakerEncoder
from helix_lm.music.tristream import TriStreamConfig, TriStreamForSinging

SR = 24000
RATE = 93.75


def voice(f0: torch.Tensor, odd: float = 1.0, noise: float = 0.002, seed: int = 0) -> torch.Tensor:
    """A harmonic voice with two formants whose pitch is ``f0 (N,)`` Hz at every sample (as in the frontier tests)."""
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


@pytest.fixture(scope="module")
def mel():
    return MelCodec.tiny(64).eval()


def small_model(mel, **more):
    torch.manual_seed(0)
    config = TriStreamConfig.named(
        "ts-tiny", frame_dim=mel.config.dim, sample_rate=SR, semantic_codebook=mel.config.codebook_size,
        frame_rate=mel.config.frame_rate, noise_input="measured", guide_prompt=True, trunk_block=32,
        lookahead_frames=32, level_peak=0.95, prompt_seconds=0.5, **more,
    )  # fmt: skip
    model = TriStreamForSinging(config).eval()
    return model, SpeakerEncoder(frame_dim=mel.config.dim, embedding_dim=config.speaker_dim).eval()


# ------------------------------------------------------------------------------------- long tracks --
def test_a_chunk_edge_that_snaps_to_a_later_turn_of_the_song_does_not_recurse_without_end(mel):
    from helix_lm.music.conversion import Converter, chunk_for

    model, speaker = small_model(mel, clip_seconds=4.0)
    converter = Converter(model, mel, speaker)
    converter.chunk_seconds = chunk_for(model.config)               # 4 s: 375 frames
    converter.anchors = torch.tensor([400])                         # the song turns 0.27 s after the first chunk ends
    lengths = []
    real = converter._convert

    def chunk(seg, *args, **kwargs):
        lengths.append(seg.shape[-1])
        return real(seg, *args, **kwargs)

    converter._convert = chunk
    vocal = voice(vibrato(330.0, 30.0, 5.0, 6.0))
    out, how = converter.convert(vocal, torch.full((562,), 330.0), converter.embed(vocal, SR), SR, steps=1)
    assert out.shape == vocal.shape and "chunks on one grid" in how  # 2.8.0: RecursionError
    assert max(lengths[1:]) <= 4.0 * SR                              # no chunk longer than a training clip


def test_short_chunks_still_move_on_by_most_of_a_chunk():
    from helix_lm.music.conversion import Converter

    converter = Converter()
    converter.chunk_seconds = 2.0                                   # a model trained on clips of 2 s
    calls = []

    def chunk(seg, f0, *args, **kwargs):
        calls.append(seg.numel())
        return torch.zeros_like(seg), "a chunk"

    converter._convert = chunk
    vocal = 0.1 * torch.randn(int(4.5 * SR))
    out, _ = converter._convert_long(vocal, torch.full((421,), 220.0), torch.zeros(1, 16), SR, 2, None, 256)
    assert out.shape == vocal.shape and len(calls) <= 4             # 2.8.0: 235 chunks, one a frame


# ---------------------------------------------------------------------------------------- the band --
def test_an_upward_move_of_the_band_keeps_its_length_and_its_level_to_the_last_sample():
    from helix_lm.music.key import transpose

    for n, semitones in ((240100, 5), (240100, 11), (5000, 11), (1500, 7)):
        t = torch.arange(n) / SR
        band = 0.3 * torch.sin(2 * math.pi * 220 * t)
        out = transpose(band, semitones, SR)                        # 2.8.0: istft refused, or the end burst
        assert out.shape == band.shape and float(out[-2048:].abs().max()) < 0.4


def test_a_clean_song_with_a_held_chord_reaches_the_separator_as_it_is(monkeypatch):
    import helix_lm.music.conversion as conversion

    n = 4 * SR
    t = torch.arange(n) / SR
    lead = voice(vibrato(440.0, 30.0, 5.0, 4.0))
    organ = sum(0.06 * torch.sin(2 * math.pi * f * t) for f in (130.8, 164.8, 196.0))
    seen = {}

    def separate(wave, sample_rate, stereo=False):
        seen["mix"] = wave.clone()
        return {"vocals": wave - organ, "other": organ.clone()}

    monkeypatch.setattr(conversion, "try_pretrained", lambda *a, **k: separate)
    song = lead + organ
    _, report = conversion.swap_voice(song, voice(held(150.0, 2.0), seed=3), SR, converter=conversion.Converter())
    assert torch.equal(seen["mix"], song)                           # 2.8.0: denoised first, the organ 14 dB down
    assert not any(note.startswith("song intake") for note in report.notes)


def test_a_song_with_no_voice_does_not_get_the_separators_residue_raised_over_the_band(monkeypatch):
    import helix_lm.music.conversion as conversion
    from helix_lm.music.analysis import synthetic_song

    n = 6 * SR
    t = torch.arange(n) / SR
    band = 0.5 * synthetic_song(6.0, SR, seed=0)[:n]
    residue = 0.01 * float(band.pow(2).mean().sqrt()) * math.sqrt(2) * torch.sin(2 * math.pi * 3000 * t)  # -40 dB

    def separate(wave, sample_rate, stereo=False):
        return {"vocals": residue.clone(), "other": band.clone()}

    monkeypatch.setattr(conversion, "try_pretrained", lambda *a, **k: separate)
    mix, _ = conversion.swap_voice(band + residue, voice(held(150.0, 2.0), seed=3), SR,
                                   converter=conversion.Converter())  # fmt: skip
    tone = 2 / n * abs(complex(float((mix * torch.cos(2 * math.pi * 3000 * t)).sum()),
                               float((mix * torch.sin(2 * math.pi * 3000 * t)).sum()))) / math.sqrt(2)  # fmt: skip
    assert 20 * math.log10(tone / float(mix.pow(2).mean().sqrt())) < -20   # 2.8.0: +2 dB over the band


# ------------------------------------------------------------------------------------ the fail-safe --
def test_a_conversion_that_hands_back_the_take_says_so(mel):
    from helix_lm.music.conversion import Converter
    from helix_lm.music.inputs import gates_for

    model, speaker = small_model(mel)
    reference = voice(held(150.0, 1.0), seed=3)
    for chunk, seconds in ((30.0, 1.5), (1.0, 2.5)):                 # one chunk, then a long track
        converter = Converter(model, mel, speaker)
        converter.chunk_seconds = chunk
        # the gates stage_swap sets, made short (one round of one step, no sketch rung): the tiny model fails them
        converter.gates = gates_for(model.config, steps=1, max_rounds=1, use_sketch_fallback=False)
        vocal = voice(vibrato(330.0, 30.0, 5.0, seconds))
        out, how = converter.convert(vocal, torch.full((int(seconds * RATE),), 330.0), converter.embed(reference, SR),
                                     SR, reference=reference)  # fmt: skip
        assert converter.last_report.final.get("fallback") == "source"    # the tiny model fails its gates
        # 2.9.2: and it says where, so the swap neither puts the lead's colour on it twice nor leaves it in the old
        # key against a moved accompaniment
        from helix_lm.music.vocal_fx import source_mask

        covered = source_mask(converter.source_spans, vocal.shape[-1], SR)
        assert covered is not None and float(covered.min()) > 0.99
        assert "unconverted" in how                                 # 2.8.0: "converted with TriStream-2 ..." only


# ---------------------------------------------------------------------------------------- the key --
def test_a_hard_tuned_line_moved_by_a_fourth_is_retuned_in_its_own_key(monkeypatch):
    import helix_lm.music.conversion as conversion

    per, line = 0.8, [72, 74, 76, 77, 79, 81, 83, 84]                # C5 to C6 in C major, held 20 frames each
    n = int(len(line) * per * SR)
    t = torch.arange(n) / SR
    hz = torch.tensor([440.0 * 2 ** ((m - 69) / 12) for m in line]).repeat_interleave(int(per * SR))[:n]
    band = torch.zeros(n)
    for i, chord in enumerate([(48, 52, 55), (53, 57, 60), (55, 59, 62), (48, 52, 55)]):
        a, b = i * n // 4, (i + 1) * n // 4
        for m in chord:
            fade = torch.exp(-(t[a:b] - t[a]) / 2)
            band[a:b] += 0.05 * torch.sin(2 * math.pi * 440 * 2 ** ((m - 69) / 12) * t[a:b]) * fade
    vocal = voice(hz, noise=0.003, seed=1)
    asked = {}

    class Spy(conversion.Converter):
        def convert(self, vocal, f0_hz, *args, **kwargs):
            asked["f0"] = f0_hz.clone()
            return super().convert(vocal, f0_hz, *args, **kwargs)

    monkeypatch.setattr(conversion, "try_pretrained", lambda *a, **k: lambda w, sr, stereo=False: {"vocals": w - band,
                                                                                                  "other": band})
    _, report = conversion.swap_voice(vocal + band, voice(vibrato(150.0, 30.0, 5.0, 3.0), seed=3), SR, converter=Spy(),
                                      key=-5, reference_kind="sung")  # fmt: skip
    assert report.captured["autotuned"] and report.analysis.key[:2] == (0, "major")
    seventh = asked["f0"][6 * 20 + 8: 7 * 20]                       # B5 moved down a fourth: F#5, MIDI 78
    midi = 69 + 12 * math.log2(float(seventh[seventh > 0].median()) / 440.0)
    assert abs(midi - 78) < 0.3                                     # 2.8.0: 78.85, pulled to G by C major


def test_a_fractional_move_is_reported_as_the_move_made():
    from helix_lm.music.conversion import Converter, swap_voice

    song = voice(vibrato(440.0, 30.0, 5.0, 2.0), seed=1)
    reference = voice(vibrato(130.0, 40.0, 5.0, 2.0), seed=3)
    for key, said in ((-5.5, "-5.5"), (0.5, "+0.5")):
        _, report = swap_voice(song, reference, SR, converter=Converter(), key=key)
        assert report.range_action == f"moved {said} semitones"     # 2.8.0: "moved -6", "moved +0"
        assert any(f"moved {said} semitones" in note for note in report.notes)


def test_a_key_that_is_not_a_finite_number_is_refused():
    from helix_lm.music.conversion import Converter, swap_voice
    from helix_lm.music.key import plan_key, voice_range

    melody, singer = torch.full((40,), 300.0), voice_range(torch.full((40,), 200.0), "sung")
    for key in (float("inf"), float("nan"), -float("inf"), 1e9):
        with pytest.raises(ValueError, match="key"):
            plan_key(melody, singer, key)                           # 2.8.0: "moved +inf semitones", NaN audio
    with pytest.raises(ValueError, match="key"):
        swap_voice(voice(held(300.0, 1.0)), voice(held(150.0, 1.0), seed=3), SR, converter=Converter(),
                   key=float("inf"))
    with pytest.raises(ValueError, match="key"):                    # 2.8.0: taken as 0 when the voice is unknown
        plan_key(melody, voice_range(torch.zeros(50), "sung"), "nonsense")


# --------------------------------------------------------------------------------------- the lead --
def test_a_lead_panned_to_one_side_is_converted_and_not_left_in_the_backing():
    from helix_lm.music.lead import split_lead

    lead = voice(held(262.0, 1.5))

    def share(part: torch.Tensor, of: torch.Tensor) -> float:
        return 20 * math.log10(abs(float((part * of).sum() / (of * of).sum())) + 1e-9)

    stem = torch.stack([lead, torch.zeros_like(lead)])  # a lead hard left, as on many early stereo records
    got, rest, info = split_lead(stem, SR)
    mono = stem.mean(0)
    assert share(got, mono) > -3 and share(rest.mean(0), mono) < -12   # 2.8.0: -180 dB, and all of it in the rest
    stack = torch.stack([lead + 0.5 * voice(held(330.0, 1.5), seed=1), lead + 0.5 * voice(held(371.0, 1.5), seed=2)])
    assert split_lead(stack, SR)[2]["split"]                        # a stack around a centred lead is still split


# ----------------------------------------------------------------------------------- the prompt --
def test_a_reference_refilled_in_place_gets_its_own_voice_prompt(mel):
    from helix_lm.music.conversion import Converter

    model, speaker = small_model(mel)
    converter = Converter(model, mel, speaker)
    reference = voice(held(120.0, 1.0), seed=3)
    first = converter.voice_prompt(reference, SR)["prompt_frames"]
    assert converter.voice_prompt(reference, SR)["prompt_frames"] is first    # kept for the next chunk
    reference.copy_(voice(held(400.0, 1.0), seed=5))                # the same buffer, another voice
    assert not torch.equal(converter.voice_prompt(reference, SR)["prompt_frames"], first)   # 2.8.0: the old one


# --------------------------------------------------------------------------------- the separation --
def test_the_band_split_path_gates_every_frame_with_its_own_pitch():
    from helix_lm.music.conversion import Converter, swap_voice
    from helix_lm.music.separation import BandSplitSeparator, SeparatorConfig

    n = 8 * SR
    notes = torch.tensor([262.0, 330.0, 392.0, 494.0, 440.0, 349.0, 294.0, 523.0]).repeat_interleave(SR)[:n]
    vocal = voice(notes, noise=0.0, seed=1)
    t = torch.arange(n) / SR
    band = sum(0.05 * torch.sin(2 * math.pi * f * t) for f in (65.4, 98.0))
    given = {}

    class Exact(BandSplitSeparator):                               # its stft and istft, with stems that are right
        def forward(self, mix, speaker=None):
            return torch.stack([vocal, band])[None]

    class Spy(Converter):
        def convert(self, vocal_in, *args, **kwargs):
            given["vocal"] = vocal_in.clone()
            return super().convert(vocal_in, *args, **kwargs)

    config = SeparatorConfig(sample_rate=SR, n_fft=1024, hop=256, num_bands=6, dim=16, layers=1,
                             stems=("vocals", "other"))
    swap_voice(vocal + band, voice(vibrato(150.0, 30.0, 5.0, 3.0), seed=3), SR, converter=Spy(),
               separator=Exact(config).eval(), key="none")  # fmt: skip
    kept = [10 * math.log10(float(given["vocal"][i * SR:(i + 1) * SR].pow(2).mean()
                              / vocal[i * SR:(i + 1) * SR].pow(2).mean()))
            for i in range(8)]  # fmt: skip
    assert min(kept) > -4.5 and max(kept) - min(kept) < 3.5        # 2.8.0: -10.3 dB in the 2nd second, 0 after the 3rd


# -------------------------------------------------------------------------------------- the files --
def test_a_file_at_44_1_or_48_khz_is_read_without_folding_its_top_octave_back(tmp_path):
    soundfile = pytest.importorskip("soundfile")
    from helix_lm.audio.data import read_channels, read_wave

    for rate in (44100, 48000):
        t = torch.arange(2 * rate) / rate
        tone = 0.5 * torch.sin(2 * math.pi * 1000 * t) + 0.5 * torch.sin(2 * math.pi * 15000 * t)
        soundfile.write(str(tmp_path / f"{rate}.wav"), torch.stack([tone, tone], 1).numpy(), rate, subtype="FLOAT")
        for got in (read_wave(tmp_path / f"{rate}.wav", SR), read_channels(tmp_path / f"{rate}.wav", SR)[0]):
            assert got.numel() == 2 * SR
            mid = got[SR // 4: -SR // 4]
            mag = torch.fft.rfft(mid * torch.hann_window(mid.numel())).abs()
            freqs = torch.fft.rfftfreq(mid.numel(), 1 / SR)
            alias = float(mag[(freqs - 9000).abs() < 20].max()) / float(mag[(freqs - 1000).abs() < 20].max())
            assert 20 * math.log10(alias) < -30                     # 2.8.0: -3.4 dB (44.1 kHz), -5.1 dB (48 kHz)


def test_the_command_line_swap_analyses_the_song_once(tmp_path, monkeypatch):
    soundfile = pytest.importorskip("soundfile")
    import helix_lm.music.analysis as analysis
    import helix_lm.music.conversion as conversion
    from helix_lm.cli import main

    soundfile.write(str(tmp_path / "song.wav"), voice(vibrato(440.0, 30.0, 5.0, 2.0), seed=1).numpy(), SR)
    soundfile.write(str(tmp_path / "voice.wav"), voice(held(150.0, 1.0), seed=3).numpy(), SR)
    calls = []
    real = analysis.analyze

    def counting(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(analysis, "analyze", counting)
    monkeypatch.setattr(conversion, "analyze", counting)
    assert main(["music", "swap", str(tmp_path / "song.wav"), str(tmp_path / "voice.wav"), "--out",
                 str(tmp_path / "out.wav")]) == 0  # fmt: skip
    assert len(calls) == 1                                          # 2.8.0: twice, once in the command line itself
