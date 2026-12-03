# Copyright 2026 Nathan. Licensed under the Apache License, Version 2.0.
"""The voice controls the person converting a song can set (helix_lm.music.style, 2.9.4): each one in its range,
each one reaching what the model is given or how its sound is drawn, in both the direct path and the fail-safe
loop, and none of them adding up when a second style is set."""

import math

import pytest
import torch

from helix_lm.music.conversion import Converter
from helix_lm.music.inputs import vibrato_depth
from helix_lm.music.style import RANGES, VoiceStyle

RATE = 93.75


def loaded() -> Converter:
    """A converter with the settings converter_from_state gives a model taught for guidance."""
    conv = Converter()
    conv.guidance, conv.temperature, conv.finish_at, conv.texture = 2.0, 0.6, 0.7, 1.0
    return conv


def test_every_control_is_checked_against_its_range():
    VoiceStyle().checked()
    for name, (lo, hi) in RANGES.items():
        VoiceStyle(**{name: lo}).checked()
        VoiceStyle(**{name: hi}).checked()
        with pytest.raises(ValueError, match=name):
            VoiceStyle(**{name: hi + 1}).checked()
    with pytest.raises(ValueError, match="strength"):
        VoiceStyle(strength=math.nan).checked()
    with pytest.raises(ValueError, match="depth"):
        VoiceStyle(depth=True).checked()  # a switch is not a number


def test_a_style_sets_the_converter_from_how_it_was_loaded_and_never_adds_up():
    conv = loaded()
    VoiceStyle(strength=2.0, liveliness=1.0, breath=0.5, depth=-0.5, vibrato=0.0, tune=1.0, steady=False).apply(conv)
    assert conv.guidance == pytest.approx(3.0) and conv.strength == 2.0
    assert conv.temperature == pytest.approx(0.9) and conv.finish_at == pytest.approx(1.0)
    assert conv.texture == pytest.approx(0.5) and conv.depth == -0.5 and conv.vibrato == 0.0
    assert conv.tune == 1.0 and conv.steady is False
    VoiceStyle(strength=2.0).apply(conv)  # a second style starts from the loaded settings again
    assert conv.guidance == pytest.approx(3.0) and conv.temperature == pytest.approx(0.6)
    VoiceStyle().apply(conv)  # the defaults are how it was loaded
    assert (conv.guidance, conv.temperature, conv.finish_at, conv.texture) == pytest.approx((2.0, 0.6, 0.7, 1.0))
    assert conv.depth == 0.0 and conv.vibrato == 1.0 and conv.tune == 0.0 and conv.steady is True
    VoiceStyle(strength=0.0, liveliness=0.0).apply(conv)  # no push at all; the steadiest sampler, kept in range
    assert conv.guidance == pytest.approx(1.0) and conv.temperature == pytest.approx(0.3)
    assert conv.finish_at == pytest.approx(0.55)
    assert VoiceStyle(depth=0.5, tune=0.3).said() == "depth 0.5, tune 0.3" and VoiceStyle().said() == "as is"


def test_vibrato_depth_scales_what_moves_around_the_note_and_keeps_the_note():
    t = torch.arange(400) / RATE
    vib = 50 * torch.sin(2 * math.pi * 5.5 * t)  # cents
    f0 = (220 * 2 ** (vib / 1200))[None]
    f0[0, 300:310] = 0.0  # a breath: stays unvoiced
    cents = lambda f: 1200 * torch.log2(f[0, 20:280] / 220)  # noqa: E731  (inside the first run, off its edges)
    assert torch.equal(vibrato_depth(f0, RATE, 1.0), f0)
    none, double = vibrato_depth(f0, RATE, 0.0), vibrato_depth(f0, RATE, 2.0)
    assert float(cents(none).std()) < 0.15 * float(cents(f0).std())
    assert 1.7 < float(cents(double).std() / cents(f0).std()) < 2.3
    assert abs(float(cents(double).mean() - cents(f0).mean())) < 3  # the note itself stays where it was
    assert bool((none[0, 300:310] == 0).all())


def tiny_converter():
    from helix_lm.audio import MelCodec, SpeakerEncoder
    from helix_lm.music.conversion import converter_from_state
    from helix_lm.music.tristream import TriStreamConfig, TriStreamForSinging

    torch.manual_seed(0)
    codec = MelCodec.tiny(64)
    cfg = TriStreamConfig.named("ts-tiny", frame_dim=codec.config.dim, semantic_codebook=64,
                                frame_rate=float(codec.config.frame_rate))  # fmt: skip
    model = TriStreamForSinging(cfg)
    speaker = SpeakerEncoder(frame_dim=codec.config.dim, embedding_dim=cfg.speaker_dim)
    conv = converter_from_state({"model": model.state_dict(), "speaker": speaker.state_dict(), "config": vars(cfg)},
                                codec, "cpu")  # fmt: skip
    conv.candidates, conv.hide_voice = 1, False
    return conv


def test_tune_and_vibrato_reach_the_melody_the_model_is_given_and_depth_the_voice_it_hears(monkeypatch):
    from helix_lm.audio.data import synthetic_voice

    sr = 24000
    conv = tiny_converter()
    rate = float(conv.codec.config.frame_rate)
    given = {}
    plain = conv.model.sample

    def sample(batch, **kw):
        given["source"] = batch["source"].clone()
        return plain(batch, **kw)

    monkeypatch.setattr(conv.model, "sample", sample)
    vocal = 0.5 * synthetic_voice(1.5, sr, f0=230.0)  # a held note 74 cents above A3, with vibrato
    n = int(1.5 * rate)
    f0 = torch.full((n,), 230.0) * 2 ** (40 * torch.sin(2 * math.pi * 5.5 * torch.arange(n) / rate) / 1200)
    reference = 0.5 * synthetic_voice(2.0, sr, f0=180.0, seed=3)

    def melody() -> torch.Tensor:
        src = given["source"][0]
        voiced = src[:, 1] > 0.5
        hz = torch.exp(2.0 * src[:, 0] + 5.0)
        return hz[voiced][10:-10]

    VoiceStyle().apply(conv)
    conv.convert(vocal, f0, conv.embed(reference, sr), sr, reference=reference)
    as_sung = melody()
    VoiceStyle(tune=1.0, tune_speed_ms=0.0, vibrato=0.0).apply(conv)
    conv.convert(vocal, f0, conv.embed(reference, sr), sr, reference=reference)
    tuned = melody()
    off = lambda hz: (1200 * torch.log2(hz / 440.0)) % 100  # noqa: E731  (cents above the semitone below)
    to_grid = lambda hz: torch.minimum(off(hz), 100 - off(hz))  # noqa: E731
    assert float(to_grid(tuned).mean()) < 5 < float(to_grid(as_sung).mean())  # snapped to the semitones
    # depth: the voice sample is heard bigger (played slower, so longer) and the voice read from it again
    heard = []
    monkeypatch.setattr(conv, "embed", lambda wave, rate_, robust=True: heard.append(wave.shape[-1]) or
                        torch.zeros(1, conv.model.config.speaker_dim))  # fmt: skip
    VoiceStyle(depth=1.0).apply(conv)
    conv.convert(vocal, f0, torch.zeros(1, conv.model.config.speaker_dim), sr, reference=reference)
    assert heard and heard[-1] > 1.15 * reference.shape[-1]


def test_the_fail_safe_loop_samples_as_the_style_and_best_pt_ask(monkeypatch):
    import helix_lm.music.failsafe as failsafe
    from helix_lm.audio.data import synthetic_voice
    from helix_lm.music.inputs import gates_for

    sr = 24000
    conv = tiny_converter()
    conv.gates = gates_for(conv.model.config)
    seen = {}

    def gated(model, codec, batch, sample_rate, f0_hz, **kw):
        seen["gates"] = kw["gates"]
        return torch.zeros(int(1.0 * sample_rate)), failsafe.FailsafeReport(ok=True)

    monkeypatch.setattr(failsafe, "synthesize_with_gates", gated)
    vocal = 0.5 * synthetic_voice(1.0, sr, f0=220.0)
    f0 = torch.full((int(float(conv.codec.config.frame_rate)),), 220.0)
    VoiceStyle(strength=2.0, liveliness=1.0).apply(conv)
    conv.convert(vocal, f0, torch.zeros(1, conv.model.config.speaker_dim), sr)
    gates = seen["gates"]
    assert gates.temperature == pytest.approx(conv.temperature) and gates.finish_at == pytest.approx(conv.finish_at)
    assert gates.guidance == pytest.approx(1.0 + (conv.gates.guidance - 1.0) * 2.0)  # the loop's own, scaled
    assert conv.gates.guidance == failsafe.Gates().guidance  # and the converter's gates are left as they were


def test_the_swap_command_says_a_control_out_of_range_before_anything_long_starts(tmp_path, monkeypatch):
    import helix_lm.scripts.tristream_molab as molab
    from helix_lm.audio.data import synthetic_voice, write_wave

    said = []
    monkeypatch.setattr(molab, "log", lambda *parts: said.append(" ".join(map(str, parts))))
    song, voice = tmp_path / "song.wav", tmp_path / "voice.wav"
    write_wave(song, 0.5 * synthetic_voice(1.0, 24000), 24000)
    write_wave(voice, 0.5 * synthetic_voice(1.0, 24000, f0=150.0), 24000)
    code = molab.main(["--root", str(tmp_path / "run"), "--stage", "swap", "--hf-repo", "", "--no-pull", "--song",
                       str(song), "--reference", str(voice), "--strength", "3"])  # fmt: skip
    assert code == 0 and any("!! swap: strength is from 0 to 2, not 3" in line for line in said), "\n".join(said)


# ------------------------------------------------------------------------------- the vowels, the top band, tries --
def test_calm_warble_takes_the_wavering_down_to_the_takes_own_and_keeps_the_rest():
    from helix_lm.music.postfilter import _cosines, _waver_power, calm_warble

    torch.manual_seed(0)
    t, d, bands = 600, 100, 69
    rate = 93.75
    time = torch.arange(t) / rate
    vowel = torch.randn(1, d).repeat(t, 1)  # a held vowel's envelope
    comb = 0.3 * torch.sin(torch.arange(d) * 2.1)[None].repeat(t, 1)  # harmonics on it: fine across the bands
    shape = _cosines(bands, 12)[:, 2]  # one smooth envelope shape, moving
    take = vowel + comb
    take[:, :bands] += 0.2 * torch.sin(2 * math.pi * 6 * time)[:, None] * shape  # the take's own vibrato
    wavering = take.clone()
    wavering[:, :bands] += 0.4 * torch.sin(2 * math.pi * 4 * time)[:, None] * shape  # and the model's warble
    calmed = calm_warble(wavering, take, rate, bands)

    def middle(x):  # the power of the moving envelope shape between 2 and 13 Hz
        return _waver_power(x[:, :bands] @ torch.linalg.pinv(_cosines(bands, 12)).T, rate, 2.0, 13.0)[2][2]

    assert float(middle(calmed)) == pytest.approx(float(middle(take)), rel=0.02)  # down to the take's
    assert float(middle(wavering)) > 4.0 * float(middle(take))
    assert torch.equal(calmed[:, bands:], wavering[:, bands:])  # the top band is not touched
    rest = lambda x: x[:, :bands] - x[:, :bands] @ torch.linalg.pinv(_cosines(bands, 12)).T @ _cosines(bands, 12).T  # noqa: E731
    assert torch.allclose(rest(calmed), rest(wavering), atol=1e-4)  # nor the harmonics on the envelope
    assert torch.allclose(calm_warble(take, wavering, rate, bands), take, atol=1e-4)  # never more wavering
    assert torch.equal(calm_warble(wavering[:50], take, rate, bands), wavering[:50])  # too short: as it is


def test_the_top_band_starts_warmer_than_the_notes_on_the_mel_backend_only():
    from helix_lm.audio import MelCodec
    from helix_lm.music.inputs import band_temperature, bands_below

    codec = MelCodec.tiny(64)
    t = band_temperature(codec, 0.6, 0.85)
    low, top = bands_below(codec, 1500.0), bands_below(codec, 4000.0)
    assert torch.allclose(t[:low], torch.full((low,), 0.6))
    assert torch.allclose(t[top:], torch.full((len(t) - top,), 0.85))
    assert bool((t[1:] >= t[:-1] - 1e-6).all())  # rising, never falling, from the notes to the air
    assert band_temperature(codec, 0.6, 0.6) == 0.6

    class Learned:
        backend = "own"

    assert band_temperature(Learned(), 0.6, 0.85) == 0.6
    conv = loaded()
    conv.temperature = t
    VoiceStyle(liveliness=1.0).apply(conv)  # liveliness moves every band's start, kept in range
    assert torch.allclose(conv.temperature, (t + LIVELY).clamp(0.3, 1.0))


LIVELY = 0.3


def test_the_fail_safe_loop_keeps_the_best_of_its_first_tries(monkeypatch):
    from helix_lm.audio.data import synthetic_voice
    from helix_lm.music.inputs import gates_for

    sr = 24000
    conv = tiny_converter()
    conv.gates = gates_for(conv.model.config)
    conv.candidates = 3
    drawn = []
    plain = conv.model.sample

    def sample(batch, **kw):
        drawn.append(kw.get("generator").initial_seed())
        return plain(batch, **kw)

    monkeypatch.setattr(conv.model, "sample", sample)

    class Judge:
        name = "a judge that likes the second try"
        calls = 0

        def similarity(self, a, b, rate):
            Judge.calls += 1
            return 1.0 if Judge.calls == 2 else 0.0

    conv.judge = Judge()
    vocal = 0.5 * synthetic_voice(1.0, sr, f0=220.0)
    f0 = torch.full((int(float(conv.codec.config.frame_rate)),), 220.0)
    reference = 0.5 * synthetic_voice(1.5, sr, f0=180.0, seed=2)
    conv.convert(vocal, f0, conv.embed(reference, sr), sr, reference=reference)
    assert drawn[:3] == [0, 1000, 2000]  # three tries in the first round, each from its own noise
    assert Judge.calls >= 3 and "the best of 3 tries" in conv.last_report.applied
