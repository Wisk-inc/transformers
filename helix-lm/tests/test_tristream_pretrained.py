# Copyright 2026 Nathan. Licensed under the Apache License, Version 2.0.
"""The pretrained backend of 2.7 and what came with it: mel frames with a published vocoder and a published
speech model's units behind the codec's calls, one place that makes the model's inputs, a noise stream that
reads measurements, guidance that hides the voice prompt, a reader of units and pitch, the lesson in another
voice, a score on held-out singers with ``best.pt``, and the program's choice between the two backends.

Everything here runs on small random stand-ins (``MelCodec.tiny``): nothing is downloaded. The published
weights are checked by ``test_the_published_weights_load_and_agree_with_the_reference`` when
``HELIX_NETWORK_TESTS=1`` is set."""

import json
import math
import os
from types import SimpleNamespace

import pytest
import torch

import helix_lm.scripts.tristream_molab as molab
from helix_lm.audio import AudioCodec, CodecConfig, MelCodec, SpeakerEncoder, codec_from_state
from helix_lm.audio.codec import semantic_logits
from helix_lm.audio.content import (
    ContentConfig,
    ContentEncoder,
    FrameReader,
    fit_units,
    fold_position_weight,
    nearest_units,
)
from helix_lm.audio.vocoder import BigVGAN, VocoderConfig, fold_weight_norm, log_mel, slaney_mel_basis
from helix_lm.music.conversion import Converter, fit_to, load_reader, model_file
from helix_lm.music.inputs import at_level, clip_inputs, gates_for, pitch_track, prompt_inputs
from helix_lm.music.tristream import (
    TriStreamConfig,
    TriStreamForSinging,
    measured_noise,
    noise_features,
    resample_pitch,
    source_features,
)

SR = 24000
TINY_CONTENT = ContentConfig(conv_dim=24, hidden=32, heads=4, mlp=64, layers=2, pos_kernel=16, pos_groups=4)


def tone(seconds: float, hz: float = 220.0, level: float = 0.3) -> torch.Tensor:
    t = torch.arange(int(seconds * SR)) / SR
    return level * (torch.sin(2 * math.pi * hz * t) + 0.5 * torch.sin(4 * math.pi * hz * t))


@pytest.fixture(scope="module")
def mel():
    return MelCodec.tiny(64).eval()


@pytest.fixture(scope="module")
def new_model(mel):
    torch.manual_seed(0)
    config = TriStreamConfig.named(
        "ts-tiny", frame_dim=mel.config.dim, sample_rate=SR, semantic_codebook=mel.config.codebook_size,
        frame_rate=mel.config.frame_rate, noise_input="measured", guide_prompt=True, trunk_block=32,
        lookahead_frames=32, level_peak=0.95, prompt_seconds=0.5,
    )  # fmt: skip
    model = TriStreamForSinging(config).eval()
    speaker = SpeakerEncoder(frame_dim=mel.config.dim, embedding_dim=config.speaker_dim).eval()
    return model, speaker


# ------------------------------------------------------------------------------- the content model --
def test_the_content_model_gives_one_frame_every_320_samples_and_counts_them_right():
    model = ContentEncoder(TINY_CONTENT).eval()
    assert TINY_CONTENT.hop == 320 and TINY_CONTENT.receptive == 400
    for samples in (400, 719, 720, 16000, 16001):
        out = model.features(torch.randn(2, samples))
        assert out.shape == (2, TINY_CONTENT.frames(samples), 32) and bool(torch.isfinite(out).all())
    assert model.features(torch.randn(1, 100)).shape[1] == 1      # shorter than one frame: filled, not an error


def test_the_content_model_does_not_care_how_loud_the_input_is():
    model = ContentEncoder(TINY_CONTENT).eval()
    wave = torch.randn(1, 8000)
    assert torch.allclose(model.features(wave), model.features(0.01 * wave + 0.5), atol=1e-4)


def test_the_released_weight_names_load_with_the_positional_weight_multiplied_out():
    model = ContentEncoder(TINY_CONTENT)
    state = model.state_dict()
    weight = state.pop("encoder.pos_conv_embed.conv.weight")
    length = weight.norm(dim=(0, 1), keepdim=True)
    name = "encoder.pos_conv_embed.conv"
    released = {**state, f"{name}.weight_g": length, f"{name}.weight_v": 3.0 * weight,
                "masked_spec_embed": torch.zeros(32)}  # fmt: skip
    folded = fold_position_weight(released)
    assert torch.allclose(folded["encoder.pos_conv_embed.conv.weight"], weight, atol=1e-6)
    ContentEncoder(TINY_CONTENT).load_state_dict({k: v for k, v in folded.items() if k in model.state_dict()})
    newer = {"encoder.pos_conv_embed.conv.parametrizations.weight.original0": length,
             "encoder.pos_conv_embed.conv.parametrizations.weight.original1": weight}  # fmt: skip
    assert torch.allclose(fold_position_weight(newer)["encoder.pos_conv_embed.conv.weight"], weight, atol=1e-6)


def test_the_units_find_the_groups_and_no_centre_stays_empty():
    torch.manual_seed(0)
    centres = 6.0 * torch.randn(8, 16)
    points = (centres[:, None] + 0.1 * torch.randn(8, 200, 16)).reshape(-1, 16)
    found, report = fit_units(points, 8, iterations=30)
    codes = nearest_units(points, found).reshape(8, 200)
    assert all(len(set(row.tolist())) == 1 for row in codes)       # every group has one unit of its own
    assert len({int(row[0]) for row in codes}) == 8 and report["used"] == 1.0 and report["distance"] < 0.5
    more, report = fit_units(points, 64, iterations=20)             # more units than groups: still none empty
    assert report["used"] == 1.0 and more.shape == (64, 16)
    assert fit_units(points[:5], 64)[0].shape[0] == 5               # never more units than points


def test_the_nearest_unit_is_found_in_full_precision_whatever_the_caller_casts_to():
    torch.manual_seed(0)
    centres = torch.nn.functional.normalize(torch.randn(512, 32), dim=-1) * 20
    points = centres[torch.randint(0, 512, (300,))] + 0.01 * torch.randn(300, 32)
    exact = nearest_units(points, centres)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        cast = nearest_units(points.to(torch.bfloat16), centres, chunk=64)
    assert torch.equal(exact, cast)
    assert nearest_units(points.reshape(3, 100, 32), centres).shape == (3, 100)


def test_the_reader_reads_units_and_pitch_and_its_gradient_reaches_the_frames():
    reader = FrameReader(100, 64, 257, dim=32)
    frames = torch.randn(2, 40, 100, requires_grad=True)
    content, pitch = reader(frames)
    assert content.shape == (2, 40, 64) and pitch.shape == (2, 40, 257)
    content.logsumexp(-1).sum().backward()
    assert float(frames.grad.abs().sum()) > 0


# ------------------------------------------------------------------------------------ the vocoder --
def test_the_mel_frames_are_one_every_hop_and_the_filters_cover_the_band():
    config = VocoderConfig()
    basis = slaney_mel_basis(SR, config.n_fft, config.num_mels, 0.0, SR / 2)
    assert basis.shape == (100, 513) and bool((basis >= 0).all()) and bool((basis.sum(1) > 0).all())
    for samples in (256 * 10, 256 * 10 + 255, 256 * 37):
        assert log_mel(torch.randn(2, samples) * 0.1, config).shape == (2, 100, samples // 256)
    assert float(log_mel(torch.zeros(1, 2560), config).max()) == pytest.approx(math.log(1e-5), abs=1e-4)


def test_the_generator_writes_hop_samples_a_frame_and_folded_weights_equal_weight_norm():
    config = VocoderConfig(initial_channels=64, block_kernels=(3,), block_dilations=((1, 3),))
    with torch.no_grad():
        out = BigVGAN(config).eval()(torch.randn(2, 100, 7))
    assert out.shape == (2, 1, 7 * 256) and float(out.abs().max()) <= 1.0
    conv = torch.nn.utils.weight_norm(torch.nn.Conv1d(4, 6, 3))
    folded = fold_weight_norm({"c.weight_g": conv.weight_g.detach(), "c.weight_v": conv.weight_v.detach(),
                               "c.bias": conv.bias.detach()})  # fmt: skip
    assert torch.allclose(folded["c.weight"], conv.weight.detach(), atol=1e-6)
    assert set(folded) == {"c.weight", "c.bias"}


# ---------------------------------------------------------------------------------- the adapter --
def test_the_pretrained_backend_answers_the_calls_a_codec_answers(mel):
    wave = torch.stack([tone(1.0, 220.0), tone(1.0, 330.0)])
    frames = mel.listen(wave)
    count = wave.shape[-1] // 256
    assert frames.shape == (2, count, 100) and mel.config.dim == 100 and mel.config.frame_rate == 93.75
    assert mel.listen(wave[:, None]).shape == frames.shape         # (B, 1, N) as well
    codes = mel.content(wave, frames)
    assert codes.shape == (2, count) and codes.dtype == torch.long and int(codes.max()) < 64
    assert torch.equal(mel.encode(wave)[:, 0], codes)
    assert mel.decode_frames(frames).shape == (2, 1, count * 256)
    assert mel.content_of_frames(frames).shape == (2, count)
    content, pitch = mel.read(frames)
    assert content.shape == (2, count, 64) and pitch.shape == (2, count, 257)
    energy = mel.energy(frames)
    assert energy.shape == (2, count) and bool((energy > 0).all())
    quiet = mel.energy(mel.listen(0.1 * wave))
    assert float((energy / quiet).median()) == pytest.approx(100.0, rel=0.15)   # ten times the level, 20 dB


def test_each_mel_frame_takes_the_content_frame_nearest_in_time(mel):
    index = mel.frame_index(937, 499, "cpu")                        # ten seconds: 937 mel frames, 499 of content
    assert int(index[0]) == 0 and int(index[-1]) == 498 and bool((index[1:] >= index[:-1]).all())
    away = ((index * 320 + 200) / 16000 - (torch.arange(937) + 0.5) * 256 / SR).abs()
    assert float(away[:-3].max()) <= 0.0101                         # never further than half a content frame
    assert float(away.max()) <= 0.02                                # the content model's last window ends 15 ms early
    assert int(mel.frame_index(940, 499, "cpu")[-1]) == 498         # frames past the end take the last one


def test_the_codec_file_holds_everything_and_comes_back_the_same(mel, tmp_path):
    wave = tone(0.8)[None]
    torch.save(mel.state(), tmp_path / "codec.pt")
    back = codec_from_state(torch.load(tmp_path / "codec.pt"))
    assert isinstance(back, MelCodec) and back.config.codebook_size == 64
    assert torch.equal(back.listen(wave), mel.listen(wave)) and torch.equal(back.content(wave), mel.content(wave))
    assert torch.allclose(back.decode_frames(mel.listen(wave)), mel.decode_frames(mel.listen(wave)), atol=1e-6)
    assert "reader" not in mel.state()                              # the reader belongs to the trained model
    own = AudioCodec(CodecConfig.at_frame_rate(25, sample_rate=SR))
    old_file = {"codec": own.state_dict(), "config": own.config.__dict__}   # as 2.6 wrote it: no mark
    assert isinstance(codec_from_state(old_file), AudioCodec)


def test_fitted_units_resize_the_reader_and_carry_the_measured_level():
    codec = MelCodec.tiny(64)
    codec.set_units(torch.randn(20, 32), mel_mean=-5.0, mel_std=2.0)
    assert codec.config.codebook_size == 20 and codec.reader.content.out_features == 20
    assert codec.config.mel_mean == -5.0 and codec.units.shape == (20, 32)
    assert codec.read(torch.randn(1, 10, 100))[0].shape[-1] == 20


def test_the_reader_is_the_only_part_that_trains(mel):
    codec = MelCodec.tiny(64)
    codec.train()
    assert codec.reader.training and not codec.vocoder.training and not codec.content_encoder.training
    assert not any(p.requires_grad for p in codec.vocoder.parameters())
    assert not any(p.requires_grad for p in codec.content_encoder.parameters())


def test_the_own_codec_answers_the_same_calls_with_what_it_did_before():
    torch.manual_seed(0)
    codec = AudioCodec(CodecConfig.at_frame_rate(25, sample_rate=SR)).eval()
    wave = 0.1 * torch.randn(2, 960 * 20)
    frames = codec.listen(wave)
    assert torch.equal(codec.content(wave, frames), codec.quantizer.semantic(frames)[1])
    assert torch.equal(codec.content(wave), codec.encode(wave)[:, 0])
    assert torch.equal(codec.content_of_frames(frames), codec.quantizer.semantic(frames)[1])
    assert torch.equal(codec.energy(frames), frames.pow(2).mean(-1))
    content, pitch = codec.read(frames)
    assert pitch is None and torch.equal(content, semantic_logits(codec, frames))


# ------------------------------------------------------------------------------------ the inputs --
def test_a_clip_is_brought_to_a_peak_and_back_and_silence_is_left_alone():
    wave = torch.stack([tone(0.2, level=0.05), torch.zeros(4800), tone(0.2, level=0.9)])
    out, gain = at_level(wave, 0.5)
    assert out.abs().amax(-1).tolist() == pytest.approx([0.5, 0.0, 0.5], abs=1e-4)
    assert float(gain[1]) == 1.0 and torch.allclose(out / gain, wave, atol=1e-6)
    each, _ = at_level(wave, torch.tensor([[0.2], [0.9], [0.7]]))
    assert each.abs().amax(-1).tolist() == pytest.approx([0.2, 0.0, 0.7], abs=1e-4)
    one, gain = at_level(tone(0.2, level=0.1), 0.6)                 # a single clip, as the converter passes it
    assert one.shape == (4800,) and float(one.abs().max()) == pytest.approx(0.6, abs=1e-4)


def test_the_pitch_is_tracked_on_the_codecs_frames_and_silence_is_not_called_periodic():
    wave = torch.cat([tone(0.5, 220.0), torch.zeros(SR // 4)])[None]
    f0, rough = pitch_track(wave, SR, 93.75, frames=wave.shape[-1] // 256)
    assert f0.shape == rough.shape == (1, wave.shape[-1] // 256)
    sung = f0[0, 5:40]
    assert bool((sung > 0).all()) and float((1200 * torch.log2(sung / 220.0)).abs().max()) < 20
    assert float(rough[0, 5:40].max()) < 0.2                        # a steady tone is periodic
    assert bool((f0[0, -15:] == 0).all()) and float(rough[0, -15:].min()) == 1.0   # silence: unvoiced, not periodic
    long, _ = pitch_track(wave, SR, 93.75, frames=100)
    assert long.shape == (1, 100) and float(long[0, -1]) == 0.0     # filled to the frames asked for
    many, _ = pitch_track(wave.expand(5, -1), SR, 93.75, chunk=2)   # in chunks: the same
    assert torch.allclose(many[0], pitch_track(wave, SR, 93.75)[0][0])


def test_the_noise_measurements_tell_a_tone_a_hiss_and_silence_apart():
    torch.manual_seed(0)
    frames = SR // 256
    hiss = 0.1 * torch.randn(1, SR)
    sung = tone(1.0)[None]
    for hop in (256, 960):
        n = SR // hop
        m_tone = measured_noise(sung, SR, hop, n, pitch_track(sung, SR, SR / hop, n)[1])
        m_hiss = measured_noise(hiss, SR, hop, n, pitch_track(hiss, SR, SR / hop, n)[1])
        m_none = measured_noise(torch.zeros(1, SR), SR, hop, n, pitch_track(torch.zeros(1, SR), SR, SR / hop, n)[1])
        assert m_tone.shape == (1, n, 34) and float(m_tone[..., 4:].abs().max()) == 0.0   # four channels are used
        mid = slice(2, n - 2)
        assert float(m_tone[0, mid, 0].mean()) < 0.1 < 0.6 < float(m_hiss[0, mid, 0].mean())    # away from periodic
        assert float(m_tone[0, mid, 1].mean()) < 0.3 < 0.8 < float(m_hiss[0, mid, 1].mean())    # power above 4 kHz
        assert float(m_tone[0, mid, 2].mean()) < float(m_hiss[0, mid, 2].mean()) - 0.3            # flatness
        assert float(m_none[0, mid, 3].max()) < float(m_tone[0, mid, 3].min())                    # level up there
        assert bool(torch.isfinite(m_none).all())
    assert measured_noise(sung, SR, 256, frames + 9).shape[1] == frames + 9   # filled past the end of the clip


def test_a_pitch_track_brought_to_other_frames_has_no_notes_nobody_sang():
    f0 = torch.tensor([0.0, 0.0, 220.0, 220.0, 230.0, 0.0, 0.0, 440.0, 440.0, 0.0])
    fine = resample_pitch(f0, 40)
    voiced = fine[fine > 0]
    assert fine.shape == (40,) and float(voiced.min()) >= 219.9 and float(voiced.max()) <= 440.1
    assert not bool(((voiced > 231) & (voiced < 439)).any())        # nothing between the two notes
    plain = torch.nn.functional.interpolate(f0[None, None], size=40, mode="linear")[0, 0]
    assert bool(((plain > 1) & (plain < 219)).any())                # what a plain interpolation would have sung
    assert torch.equal(resample_pitch(f0, 10), f0) and float(resample_pitch(torch.zeros(7), 20).max()) == 0.0
    assert resample_pitch(torch.stack([f0, f0]), 25).shape == (2, 25)


def test_the_inputs_of_a_clip_and_of_a_prompt_line_up_for_either_backend(mel, new_model):
    model, _ = new_model
    own = AudioCodec(CodecConfig.at_frame_rate(25, sample_rate=SR)).eval()
    old = TriStreamConfig.named("ts-tiny", frame_dim=own.config.dim, semantic_codebook=own.config.codebook_size)
    wave = torch.stack([tone(1.0, 200.0), tone(1.0, 300.0)])
    for codec, config, rate in ((mel, model.config, 93.75), (own, old, 25.0)):
        made = clip_inputs(codec, config, wave, SR)
        t = made["frames"].shape[1]
        assert t == round(rate) or t == int(rate)
        for name, shape in (("f0", (2, t)), ("energy", (2, t)), ("semantic", (2, t)), ("source", (2, t, 11)),
                            ("noise", (2, t, 34))):  # fmt: skip
            assert made[name].shape == shape, name
        lead = prompt_inputs(codec, config, wave[:, : SR // 2], SR)
        assert set(lead) == {"prompt_frames", "prompt_f0", "prompt_semantic", "prompt_energy", "prompt_noise"}
        assert lead["prompt_noise"].shape[:2] == lead["prompt_frames"].shape[:2] == lead["prompt_f0"].shape
    # a model of 2.6 is given exactly what 2.6 gave it
    made = clip_inputs(own, old, wave, SR)
    assert torch.equal(made["noise"], noise_features(made["frames"]))
    assert torch.equal(made["source"], source_features(made["f0"], made["frames"].pow(2).mean(-1)))
    # a melody from elsewhere is brought to the codec's frames
    given = clip_inputs(mel, model.config, wave, SR, f0=torch.full((2, 25), 250.0))
    assert given["f0"].shape == made["f0"].shape[:1] + (93,) and float(given["f0"].min()) == pytest.approx(250.0)


def test_the_gates_get_a_fine_rate_that_is_a_whole_multiple_of_the_frame_rate():
    for rate, fine in ((25.0, 100.0), (50.0, 100.0), (75.0, 75.0), (93.75, 93.75)):
        gates = gates_for(SimpleNamespace(frame_rate=rate, flow_steps=16), min_similarity=None)
        assert gates.frame_rate == rate and gates.fine_rate == fine and gates.min_similarity is None


# ------------------------------------------------------------------------------------- the model --
def batch_for(mel, model, speaker, clips: int = 2, seconds: float = 0.6, seed: int = 0) -> dict:
    torch.manual_seed(seed)
    wave = torch.stack([tone(seconds, 200.0 + 60 * i) for i in range(clips)])
    shown = torch.stack([tone(0.4, 260.0 + 45 * i) + 0.02 * torch.randn(int(0.4 * SR)) for i in range(clips)])
    made = clip_inputs(mel, model.config, wave, SR)
    return {
        "source": made["source"], "noise": made["noise"], "frames": made["frames"], "semantic": made["semantic"],
        "phonemes": torch.full((clips, 1), -1), "speaker": speaker(mel.listen(shown)), "f0_hz": made["f0"],
        **prompt_inputs(mel, model.config, shown, SR),
    }  # fmt: skip


def test_hiding_the_prompt_takes_all_of_the_voice_away_for_the_rows_named(mel, new_model):
    model, speaker = new_model
    batch = batch_for(mel, model, speaker)
    grown, mask, lead = model._with_prompt(dict(batch), torch.ones(2, batch["frames"].shape[1], dtype=torch.bool))
    assert lead == batch["prompt_frames"].shape[1] and grown["noise"].shape[1] == mask.shape[1]
    hidden = model._hide_prompt(grown, torch.tensor([True, False]), lead)
    assert bool(hidden["_hide"][0, :lead].all()) and not bool(hidden["_hide"][0, lead:].any())
    assert not bool(hidden["_hide"][1].any())
    assert float(hidden["source"][0, :lead].abs().max()) == 0.0
    assert float(hidden["noise"][0, :lead].abs().max()) == 0.0
    assert bool((hidden["semantic"][0, :lead] == model.config.semantic_codebook).all())
    assert float(hidden["f0_hz"][0, :lead].max()) == 0.0
    for name in ("source", "noise", "semantic", "f0_hz"):           # the other row and the clip are as they were
        assert torch.equal(hidden[name][1], grown[name][1])
        assert torch.equal(hidden[name][0, lead:], grown[name][0, lead:])
    assert model._hide_prompt(grown, torch.tensor([False, False]), lead) is grown


def test_guidance_compares_with_a_branch_that_cannot_tell_which_voice_was_shown(mel, new_model, monkeypatch):
    model, speaker = new_model
    seen = []
    plain = model.velocity

    def spy(noisy, t, hidden, sketch):
        seen.append(hidden.detach().clone())
        return plain(noisy, t, hidden, sketch)

    monkeypatch.setattr(model, "velocity", spy)
    first, second = batch_for(mel, model, speaker, seed=0), batch_for(mel, model, speaker, seed=1)
    for name in ("source", "noise", "frames", "semantic", "f0_hz"):  # the same clip, another voice shown
        second[name] = first[name]
    lead = first["prompt_frames"].shape[1]
    out = {}
    for name, batch in (("first", first), ("second", second)):
        seen.clear()
        model.sample(batch, steps=1, guidance=2.0, generator=torch.Generator().manual_seed(3))
        out[name] = [h[:, lead:] for h in seen]                      # [with the voice, without it]
    assert not torch.allclose(out["first"][0], out["second"][0], atol=1e-4)   # with the voice: they differ
    assert torch.allclose(out["first"][1], out["second"][1], atol=1e-5)       # without it: the same
    # a model of 2.6 kept the prompt in that branch, so its guidance could not sharpen what the prompt gives
    old = TriStreamForSinging(TriStreamConfig(**{**model.config.__dict__, "guide_prompt": False})).eval()
    old.load_state_dict(model.state_dict())
    old_plain = old.velocity

    def old_spy(noisy, t, hidden, sketch):
        seen.append(hidden.detach().clone())
        return old_plain(noisy, t, hidden, sketch)

    monkeypatch.setattr(old, "velocity", old_spy)
    kept = {}
    for name, batch in (("first", first), ("second", second)):
        seen.clear()
        old.sample(batch, steps=1, guidance=2.0, generator=torch.Generator().manual_seed(3))
        kept[name] = seen[1][:, lead:]
    assert not torch.allclose(kept["first"], kept["second"], atol=1e-4)


def test_a_training_step_with_the_voice_taken_away_from_some_rows_runs_and_learns(mel, new_model):
    model, speaker = new_model
    trained = TriStreamForSinging(TriStreamConfig(**{**model.config.__dict__, "cfg_dropout": 0.5})).train()
    batch = batch_for(mel, trained, speaker, clips=4)
    batch.update(target_frames=batch["frames"], mask_all=True, singer=torch.arange(4),
                 accent=torch.zeros(4, dtype=torch.long))  # fmt: skip
    torch.manual_seed(1)
    losses = trained(batch)
    assert bool(torch.isfinite(losses["total"]))
    assert float(losses["mask_fraction"]) < 1.0                     # the prompt is given, never asked for
    losses["total"].backward()
    assert all(bool(torch.isfinite(p.grad).all()) for p in trained.parameters() if p.grad is not None)


def test_the_trunk_block_follows_the_frame_rate():
    assert TriStreamConfig().trunk_block == 8 and TriStreamConfig().anansi().block_size == 8
    assert TriStreamConfig(trunk_block=32).anansi().block_size == 32
    old = {k: v for k, v in TriStreamConfig().__dict__.items()
           if k not in ("noise_input", "guide_prompt", "trunk_block", "level_peak", "clip_seconds")}  # fmt: skip
    config = TriStreamConfig(**old)                                 # a checkpoint of 2.6 has none of the new fields
    assert (config.noise_input, config.guide_prompt) == ("frames", False)
    assert (config.trunk_block, config.level_peak) == (8, 0.0)


# ---------------------------------------------------------------------------------- the converter --
def test_a_conversion_through_the_pretrained_backend_keeps_length_and_level(mel, new_model):
    model, speaker = new_model
    converter = Converter(model, mel, speaker)
    converter.candidates, converter.guidance = 2, 2.0
    vocal = torch.cat([tone(0.7, 210.0, level=0.02), torch.zeros(100)])     # quiet, and not a whole number of frames
    reference = tone(1.0, 320.0, level=0.6) + 0.01 * torch.randn(SR)
    f0 = torch.full((int(0.7 * 25) + 1,), 210.0)                             # a melody at 25 frames a second
    who = converter.embed(reference, SR)
    assert who.shape == (1, model.config.speaker_dim)
    out, how = converter.convert(vocal, f0, who, SR, steps=2, reference=reference)
    assert out.shape == vocal.shape and bool(torch.isfinite(out).all())
    assert "best of 2" in how and "voice prompt" in how and "guidance 2" in how
    assert float(out.abs().max()) < 0.2                             # given back at the vocal's own level, not at 0.67
    prompt = converter.voice_prompt(reference, SR)
    assert prompt["prompt_frames"].shape[1] == int(0.5 * 93.75) and "prompt_noise" in prompt
    assert converter.voice_prompt(reference, SR) is prompt          # kept across the chunks of a long track
    assert fit_to(torch.ones(5), 8).tolist() == [1.0] * 5 + [0.0] * 3 and fit_to(torch.ones(9), 4).shape == (4,)


def test_a_long_track_is_converted_in_chunks_at_one_level(mel, new_model):
    model, speaker = new_model
    converter = Converter(model, mel, speaker)
    converter.chunk_seconds = 1.0
    vocal = torch.cat([tone(1.2, 200.0, level=0.3), tone(1.3, 250.0, level=0.05)])
    seen = []
    plain = converter._convert

    def spy(seg, *rest, **more):
        seen.append(float(seg.abs().max()))
        return plain(seg, *rest, **more)

    converter._convert = spy
    out, how = converter.convert(vocal, torch.full((60,), 220.0), converter.embed(vocal, SR), SR, steps=1)
    assert out.shape == vocal.shape and "chunks on one grid" in how
    assert max(seen) == pytest.approx(0.7 * 0.95, rel=0.02)         # the whole track was brought to the level once
    assert min(seen[1:]) < 0.3                                      # so its quiet part stays the quiet part


def test_the_checkpoint_used_is_the_one_that_scored_best(tmp_path, mel):
    run = tmp_path / "runs" / "ts-tiny"
    run.mkdir(parents=True)
    assert model_file(tmp_path, "ts-tiny") is None
    (run / "latest.pt").write_bytes(b"x")
    (run / "latest.json").write_text(json.dumps({"step": 40}))
    assert model_file(tmp_path, "ts-tiny") == run / "latest.pt"
    (run / "best.pt").write_bytes(b"x")
    (run / "best.json").write_text(json.dumps({"step": 30}))
    assert model_file(tmp_path, "ts-tiny") == run / "best.pt"
    (run / "best.json").write_text(json.dumps({"step": 900}))      # left behind by another run: not this model
    assert model_file(tmp_path, "ts-tiny") == run / "latest.pt"
    codec = MelCodec.tiny(64)
    other = FrameReader(100, 64, 257, dim=32)
    load_reader(codec, {"reader": FrameReader(100, 64, 257, dim=32).state_dict(), "ema_reader": other.state_dict()})
    assert torch.equal(codec.reader.content.weight, other.content.weight)   # the averaged one when there is one
    load_reader(AudioCodec(CodecConfig.at_frame_rate(25)), {"reader": other.state_dict()})   # no reader: nothing to do


# ------------------------------------------------------------------------------------ the program --
def program_args(root, **more) -> SimpleNamespace:
    return SimpleNamespace(root=str(root), codec_hours=10.0, refiner_hours=2.0, train_hours=8.0, **more)


def test_a_codec_file_of_the_run_decides_the_backend_before_any_flag(tmp_path, monkeypatch):
    monkeypatch.setattr(molab, "log", lambda *_: None)
    assert molab.backend_of(program_args(tmp_path, backend="pretrained")) == "pretrained"
    assert molab.backend_of(program_args(tmp_path, backend="own")) == "own"
    assert molab.backend_of(program_args(tmp_path)) == "own"        # a caller that says nothing gets the codec of 2.6
    monkeypatch.setattr(molab, "pretrained_problem", lambda: None)
    assert molab.backend_of(program_args(tmp_path, backend="auto")) == "pretrained"
    monkeypatch.setattr(molab, "pretrained_problem", lambda: "OSError: no route")
    assert molab.backend_of(program_args(tmp_path, backend="auto")) == "own"
    molab.save_checkpoint({**MelCodec.tiny(64).state(), "step": 1, "hours": 0.0}, tmp_path / "codec" / "codec.pt")
    assert json.loads((tmp_path / "codec" / "codec.json").read_text())["backend"] == "pretrained"
    assert molab.backend_of(program_args(tmp_path, backend="own")) == "pretrained"   # the run goes on as it began
    (tmp_path / "codec" / "codec.json").unlink()                   # no sidecar: the file itself is asked
    assert molab.backend_of(program_args(tmp_path, backend="auto")) == "pretrained"
    own = AudioCodec(CodecConfig.at_frame_rate(25))
    torch.save({"codec": own.state_dict(), "config": own.config.__dict__}, tmp_path / "codec" / "codec.pt")
    assert molab.backend_of(program_args(tmp_path, backend="pretrained")) == "own"   # a codec file of 2.6


def test_the_hours_of_the_codec_and_the_refiner_go_to_the_model_once(tmp_path, monkeypatch):
    monkeypatch.setattr(molab, "log", lambda *_: None)
    args = program_args(tmp_path, backend="pretrained")
    assert molab.settle_backend(args) == "pretrained"
    assert (args.codec_hours, args.refiner_hours, args.train_hours) == (0.0, 0.0, 20.0)
    molab.settle_backend(args)
    assert args.train_hours == 20.0                                 # not moved twice
    args = program_args(tmp_path, backend="own")
    molab.settle_backend(args)
    assert (args.codec_hours, args.refiner_hours, args.train_hours) == (10.0, 2.0, 8.0)


def test_with_the_pretrained_backend_the_codec_stage_is_done_when_its_file_is_there(tmp_path, monkeypatch):
    monkeypatch.setattr(molab, "log", lambda *_: None)
    args = program_args(tmp_path, backend="pretrained", size="ts-tiny")
    molab.settle_backend(args)
    assert not molab.complete(tmp_path, "codec", args)              # no marker yet
    molab.mark(tmp_path, "codec")
    molab.mark(tmp_path, "refiner")
    assert not molab.complete(tmp_path, "codec", args)              # a marker without the file is not done
    assert molab.complete(tmp_path, "refiner", args)
    molab.save_checkpoint({**MelCodec.tiny(64).state(), "step": 1, "hours": 0.0}, tmp_path / "codec" / "codec.pt")
    assert molab.complete(tmp_path, "codec", args)


def test_the_best_checkpoint_is_pushed_and_has_no_backup_of_its_own(tmp_path):
    files = {remote: local for local, remote in molab.checkpoint_files(tmp_path, "ts-tiny")}
    assert files["checkpoints/runs/ts-tiny/best.pt"] == tmp_path / "runs" / "ts-tiny" / "best.pt"
    assert "checkpoints/runs/ts-tiny/best.backup.pt" not in files
    assert "checkpoints/runs/ts-tiny/latest.backup.pt" in files
    # (2.9.7) and so is voice.pt, the averaged weights whose scores are locked: a kept copy too
    assert files["checkpoints/runs/ts-tiny/voice.pt"] == tmp_path / "runs" / "ts-tiny" / "voice.pt"
    assert "checkpoints/runs/ts-tiny/voice.backup.pt" not in files
    # (2.9.8) and contender.pt, the best weights the lock turned away: kept for a person to choose
    assert files["checkpoints/runs/ts-tiny/contender.pt"] == tmp_path / "runs" / "ts-tiny" / "contender.pt"
    assert "checkpoints/runs/ts-tiny/contender.backup.pt" not in files
    assert len(molab.checkpoint_files(tmp_path, "ts-tiny", backups=False)) == 7
    best = tmp_path / "runs" / "ts-tiny" / "best.pt"
    for step in (1, 2):
        molab.save_checkpoint({"step": step, "hours": 5.0 * step}, best, backup=False)
    assert not molab.backup_of(best).exists() and json.loads(best.with_suffix(".json").read_text())["step"] == 2
    latest = tmp_path / "runs" / "ts-tiny" / "latest.pt"
    for step in (1, 2):
        molab.save_checkpoint({"step": step, "hours": 5.0 * step}, latest)
    assert molab.backup_of(latest).exists()                         # every other checkpoint keeps one


def run_check(tmp_path, monkeypatch, *more) -> str:
    monkeypatch.setenv("HELIX_SESSION_HOURS", "0")
    monkeypatch.setenv("HELIX_REHEARSAL_SECONDS", "1")
    monkeypatch.setenv("HELIX_FORCE_BF16", "1")                    # the casts a GPU run makes, made on the CPU
    monkeypatch.setenv("HELIX_SKIP_DISK_CHECK", "1")
    said = []
    monkeypatch.setattr(molab, "log", lambda *parts: said.append(" ".join(map(str, parts))))
    code = molab.main(["--root", str(tmp_path), "--hf-repo", "", "--emilia-hours", "0", "--skip", "vocalset",
                       "slakh2100", "--size", "ts-tiny", "--batch", "4", "--loader-mode", "thread",
                       "--loader-workers", "2", "--clip-seconds", "3", "--stage", "check", *more])  # fmt: skip
    text = "\n".join(said)
    assert code == 0, text[-4000:]
    return text


def test_the_rehearsal_of_the_pretrained_backend_fits_units_trains_scores_and_converts(tmp_path, monkeypatch):
    assert os.environ.get("HELIX_TINY_PRETRAINED") == "1"           # conftest: stand-ins, nothing downloaded
    text = run_check(tmp_path, monkeypatch, "--backend", "pretrained")
    assert "No codec and no refiner are trained" in text
    assert "the pretrained parts are fetched and run here" in text
    assert "units from" in text and "Saved with the vocoder and the content model" in text
    assert "refiner: no work with the pretrained backend" in text
    assert "frames 100 wide at 93.75 a second from the pretrained backend" in text
    assert "noise stream reads measured; guidance hides the prompt: True" in text
    assert "the first lesson in another voice" in text             # the averaged model sang, and was heard
    assert "kept as best.pt" in text and "resumed at step" in text
    assert "rehearsal: converted with TriStream-2 in 2 flow steps" in text and "guidance 2" in text
    assert "every training stage ran, saved and resumed" in text
    assert (tmp_path / "markers" / "check").exists() and not (tmp_path / "rehearsal").exists()


def test_the_rehearsal_of_the_own_backend_still_trains_its_codec_and_refiner(tmp_path, monkeypatch):
    text = run_check(tmp_path, monkeypatch, "--backend", "own", "--teacher", "none")
    assert "backend: own" in text and "codec: no teacher" in text
    assert "frames 256 wide at 25 a second from the codec of this run" in text
    assert "rehearsal: converted with TriStream-2" in text and "every training stage ran, saved and resumed" in text


@pytest.mark.skipif(os.environ.get("HELIX_NETWORK_TESTS") != "1", reason="fetches 0.8 GB of published weights")
def test_the_published_weights_load_and_agree_with_the_reference(monkeypatch):
    monkeypatch.delenv("HELIX_TINY_PRETRAINED", raising=False)
    codec = molab.new_pretrained("cpu", 64)
    assert sum(p.numel() for p in codec.vocoder.parameters()) > 100e6
    wave = tone(1.0)[None]
    frames = codec.listen(wave[:, : SR // 256 * 256])
    back = codec.listen(codec.decode_frames(frames)[:, 0])
    assert float(((back - frames) * codec.config.mel_std).abs().mean()) < 0.35    # copy-synthesis is close in log-mel
    transformers = pytest.importorskip("transformers")
    reference = transformers.HubertModel.from_pretrained("facebook/hubert-base-ls960").eval()
    from helix_lm.audio.pretrained import _resample

    w16 = _resample(wave, 16000)
    normal = (w16 - w16.mean(-1, keepdim=True)) / w16.std(-1, keepdim=True)
    with torch.no_grad():
        want = reference(normal, output_hidden_states=True).hidden_states[9]
    got = codec.content_encoder.features(w16)
    assert float((got - want).norm() / want.norm()) < 1e-4


def test_an_octave_slip_of_the_tracker_is_put_back_and_a_real_leap_stays():
    from helix_lm.music.inputs import mend_octaves

    f0 = torch.full((1, 40), 220.0)
    f0[0, 10] = 440.0                                               # one frame at double
    f0[0, 20:22] = 110.0                                            # two frames at half
    f0[0, 30:] = 440.0                                              # a real leap of an octave, and it stays there
    f0[0, 3:5] = 0.0                                                # a breath
    mended = mend_octaves(f0)
    assert float(mended[0, 10]) == pytest.approx(220.0) and mended[0, 20:22].tolist() == pytest.approx([220.0] * 2)
    assert bool((mended[0, 30:] == 440.0).all()) and bool((mended[0, 22:30] == 220.0).all())
    assert bool((mended[0, 3:5] == 0.0).all())                      # unvoiced frames stay unvoiced
    vibrato = 220.0 * 2 ** (0.5 * torch.sin(torch.arange(60) / 3.0) / 12)[None]
    assert torch.equal(mend_octaves(vibrato), vibrato)              # half a semitone of vibrato is not a slip
    assert mend_octaves(torch.tensor([[220.0, 440.0]])).tolist() == [[220.0, 440.0]]   # too short to judge


def test_a_stage_that_ended_early_by_its_own_choice_is_done_until_more_hours_are_asked_for(tmp_path, monkeypatch):
    monkeypatch.setattr(molab, "log", lambda *_: None)
    args = SimpleNamespace(root=str(tmp_path), size="ts-tiny", train_hours=30.0, backend="pretrained")
    molab.mark(tmp_path, "train")
    latest = tmp_path / "runs" / "ts-tiny" / "latest.pt"
    molab.save_checkpoint({"step": 9, "hours": 18.0}, latest)
    assert not molab.complete(tmp_path, "train", args)              # 18 of 30 hours: it goes on
    molab.save_checkpoint({"step": 9, "hours": 18.0, "finished_at": 30.0}, latest)
    assert json.loads(latest.with_suffix(".json").read_text())["finished_at"] == 30.0
    assert molab.complete(tmp_path, "train", args)                  # it stopped itself with 30 asked for: done
    args.train_hours = 45.0
    assert not molab.complete(tmp_path, "train", args)              # more hours asked for: it trains again


def test_the_stage_ends_early_when_the_score_stays_past_its_best(tmp_path, monkeypatch):
    monkeypatch.setattr(molab, "SAVE_SECONDS", 0.0)                 # a checkpoint and a score after every step
    text = run_check(tmp_path, monkeypatch, "--backend", "pretrained", "--patience-hours", "1e-9",
                     "--patience-margin", "-1", "--patience-after", "0")  # fmt: skip
    assert "More steps are not helping: the stage ends" in text and "best.pt is the model" in text
    assert "every training stage ran, saved and resumed" in text    # an early end is an ordinary end


def test_a_move_of_the_melody_is_carried_through_the_gaps_onto_a_finer_track():
    from helix_lm.music.tristream import stretch_known

    ratio = torch.tensor([0.0, 0.0, 0.5, 0.5, 0.0, 0.0, 0.5, 0.0])  # an octave down wherever the track is voiced
    fine = stretch_known(ratio, ratio > 0, 30)
    assert fine.shape == (30,) and torch.allclose(fine, torch.full((30,), 0.5), atol=1e-5)   # also at the edges
    assert torch.allclose(stretch_known(torch.zeros(6), torch.zeros(6, dtype=torch.bool), 9), torch.ones(9))
    rising = stretch_known(torch.tensor([1.0, 0.0, 0.0, 2.0]), torch.tensor([True, False, False, True]), 4)
    assert rising.tolist() == pytest.approx([1.0, 1.0, 2.0, 2.0])   # a gap takes the nearer side, not a blend


# ------------------------------------------------------------------------------------- the gates --
def test_the_pitch_gate_counts_the_slips_of_the_tracker_apart_from_the_fine_error():
    from helix_lm.music.failsafe import Gates, f0_error_cents, pitch_errors

    wave = tone(2.0, 220.0)
    asked = torch.full((int(2.0 * 93.75),), 220.0)
    exact = pitch_errors(wave, asked, SR, 93.75)
    assert exact["rmse_cents"] < 10 and exact["gross"] == 0.0 and exact["frames"] > 150
    slipped = asked.clone()
    slipped[40:44] = 110.0                                           # the curve an octave off on four frames
    some = pitch_errors(wave, slipped, SR, 93.75)
    assert some["rmse_cents"] < 10 and some["gross"] == pytest.approx(4 / some["frames"], rel=0.05)
    assert some["gross"] < Gates().max_f0_gross                     # a few slips do not fail a take
    plain = float((1200 * torch.log2(asked / slipped)).pow(2).mean().sqrt())
    assert plain > Gates().max_f0_rmse_cents                        # the one number of 2.6 would have failed it
    flat = pitch_errors(wave, asked * 2 ** (100 / 1200), SR, 93.75)   # a semitone flat everywhere: out of tune
    assert flat["rmse_cents"] == pytest.approx(100.0, abs=10) and flat["rmse_cents"] > Gates().max_f0_rmse_cents
    wrong = pitch_errors(wave, asked * 2, SR, 93.75)                # an octave off everywhere: the wrong notes
    assert wrong["gross"] == 1.0 and wrong["gross"] > Gates().max_f0_gross
    assert f0_error_cents(wave, slipped, SR, 93.75) == pytest.approx(some["rmse_cents"])
    assert exact["missing"] < 0.05 and wrong["missing"] < 0.05        # every frame asked for has a pitch
    silent = pitch_errors(torch.zeros(SR), asked, SR, 93.75)
    assert silent == {"rmse_cents": 0.0, "gross": 0.0, "frames": 0, "missing": 1.0}
    assert silent["missing"] > Gates().max_f0_missing               # 2.8: a sound without its pitch does not pass
    hiss = pitch_errors(0.1 * torch.randn(2 * SR, generator=torch.Generator().manual_seed(0)), asked, SR, 93.75)
    assert hiss["missing"] > Gates().max_f0_missing                 # nor does noise where a note was asked for
    half = asked.clone()
    half[: half.numel() // 2] = 0.0                                 # no pitch asked for in the first half
    assert pitch_errors(wave, half, SR, 93.75)["missing"] < 0.05    # frames that are asked nothing miss nothing


def test_an_output_is_not_held_to_more_than_the_take_it_comes_from():
    from helix_lm.music.artifacts import artifact_report, as_bad, own_report

    torch.manual_seed(0)
    f0 = torch.full((187,), 220.0)
    rough = 0.2 * torch.randn(2 * SR)                               # no harmonics at all: fails "coherence"
    clean = tone(2.0, 220.0)
    kw = {"f0_hz": f0, "frame_rate": 93.75}
    assert not own_report(rough, SR, **kw)["coherence"]["ok"] and own_report(clean, SR, **kw)["coherence"]["ok"]
    same = artifact_report(rough, SR, ref=rough, **kw)              # the take is rough, and so is its copy
    assert "coherence" in same["excused"] and "coherence" not in same["failed"]
    worse = artifact_report(rough, SR, ref=clean, **kw)             # the take is clean and the output is not
    assert "coherence" in worse["failed"] and worse["excused"] == []
    alone = artifact_report(rough, SR, **kw)                        # nothing to hold it against: judged as before
    assert "coherence" in alone["failed"] and alone["excused"] == []
    given = artifact_report(rough, SR, ref=rough, ref_report=own_report(rough, SR, **kw), **kw)
    assert given["excused"] == same["excused"]                      # the reference's report, measured once
    assert not as_bad("coherence", {"hnr_db": 1.0, "flicker_db": 2.0, "ok": False}, None)
    assert not as_bad("coherence", {"hnr_db": 1.0, "flicker_db": 2.0}, {"hnr_db": 9.0, "flicker_db": 2.0, "ok": False})
    assert as_bad("buzz", {"buzz_db": 10.0}, {"buzz_db": 9.0, "ok": False})


def test_a_singer_at_the_frame_rate_is_not_called_buzz_and_a_real_buzz_still_is():
    from helix_lm.music.artifacts import frame_rate_buzz

    t = torch.arange(3 * SR) / SR
    baritone = tone(3.0, 93.75)
    as_before = frame_rate_buzz(baritone, SR, 93.75)
    assert not as_before["ok"]                                      # his own pitch, read as buzz
    told = frame_rate_buzz(baritone, SR, 93.75, f0_hz=torch.full((280,), 93.75))
    assert told["ok"] and told["measured"] is False
    buzzing = tone(3.0, 220.0) * (1.0 + 0.5 * torch.sin(2 * math.pi * 93.75 * t))   # a frame-rate beat on a soprano
    assert not frame_rate_buzz(buzzing, SR, 93.75, f0_hz=torch.full((280,), 220.0))["ok"]
    assert frame_rate_buzz(tone(3.0, 220.0), SR, 93.75, f0_hz=torch.full((280,), 220.0))["ok"]


def test_a_long_track_is_never_cut_into_chunks_longer_than_the_training_clips(tmp_path):
    from helix_lm.music.conversion import chunk_for, load_converter

    assert chunk_for(SimpleNamespace(clip_seconds=8.0)) == 8.0
    assert chunk_for(SimpleNamespace(clip_seconds=0.0)) == 12.0     # a checkpoint of 2.6: the default of its day
    assert chunk_for(SimpleNamespace()) == 12.0 and chunk_for(SimpleNamespace(clip_seconds=90.0)) == 30.0
    assert Converter().chunk_seconds == 30.0                        # no model: nothing to be longer than
    codec = MelCodec.tiny(64)
    config = TriStreamConfig.named("ts-tiny", frame_dim=100, semantic_codebook=64, frame_rate=93.75, clip_seconds=5.0)
    model = TriStreamForSinging(config)
    speaker = SpeakerEncoder(frame_dim=100, embedding_dim=config.speaker_dim)
    molab.save_checkpoint({**codec.state(), "step": 1, "hours": 0.0}, tmp_path / "codec" / "codec.pt")
    molab.save_checkpoint({"model": model.state_dict(), "speaker": speaker.state_dict(), "step": 3, "hours": 0.1,
                           "config": config.__dict__}, tmp_path / "runs" / "ts-tiny" / "latest.pt")  # fmt: skip
    converter = load_converter(tmp_path, "ts-tiny", "cpu")
    assert converter.model is not None and converter.chunk_seconds == 5.0 and converter.guidance == 1.0
