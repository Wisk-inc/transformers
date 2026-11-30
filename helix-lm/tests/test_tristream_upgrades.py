# Copyright 2026 Nathan. Licensed under the Apache License, Version 2.0.
"""What 2.6.2 asks of each training step to make up for little data: a voice prompt before the clip, checks of the
content and the voice of what a step would produce, a contrast lesson for the speaker encoder, transposition into
other registers, a codec that counts onsets and reads the same content from another voice, a learning rate that
falls with the hours, averaged weights, and a quantizer that is exact under bf16."""

import math
from types import SimpleNamespace

import pytest
import torch

import helix_lm.scripts.tristream_molab as molab
from helix_lm.audio import AudioCodec, CodecConfig, SpeakerEncoder
from helix_lm.audio.codec import VectorQuantizer, onset_loss, semantic_logits
from helix_lm.music.conversion import Converter
from helix_lm.music.regularize import (
    augment_batch,
    fit_length,
    music_bleed,
    resample_to,
    shift_pitch_track,
    shift_timbre,
)
from helix_lm.music.tristream import TriStreamConfig, TriStreamForSinging, noise_features, source_features

SR = 24000


@pytest.fixture(scope="module")
def parts():
    torch.manual_seed(0)
    codec = AudioCodec(CodecConfig.at_frame_rate(25, sample_rate=SR)).eval()
    config = TriStreamConfig.named("ts-tiny", frame_dim=codec.config.dim, sample_rate=SR,
                                   semantic_codebook=codec.config.codebook_size, frame_rate=25.0)  # fmt: skip
    model = TriStreamForSinging(config)
    speaker = SpeakerEncoder(frame_dim=codec.config.dim, embedding_dim=config.speaker_dim).eval()
    return codec, model, speaker


def a_batch(codec, speaker, clips: int = 3, frames: int = 50, lead: int = 20) -> dict:
    wave, shown = 0.1 * torch.randn(clips, frames * 960), 0.1 * torch.randn(clips, lead * 960)
    with torch.no_grad():
        heard, voice = codec.listen(wave), codec.listen(shown)
        codes, voice_codes = codec.quantizer.semantic(heard)[1], codec.quantizer.semantic(voice)[1]
        who = speaker(voice)
    f0 = 200 + 50 * torch.rand(clips, frames)
    return {
        "source": source_features(f0, heard.pow(2).mean(-1)), "noise": noise_features(heard), "frames": heard,
        "target_frames": heard, "semantic": codes, "phonemes": torch.full((clips, 1), -1), "speaker": who,
        "singer": torch.arange(clips), "accent": torch.zeros(clips, dtype=torch.long), "f0_hz": f0,
        "weights": torch.ones(clips), "mask_all": True, "prompt_frames": voice,
        "prompt_f0": 180 + 40 * torch.rand(clips, lead), "prompt_semantic": voice_codes,
    }  # fmt: skip


def test_a_voice_prompt_goes_before_the_clip_unmasked_and_is_cut_off_again(parts):
    codec, model, speaker = parts
    batch = a_batch(codec, speaker)
    seen = {}

    def checks(estimate, flow_time, masked):
        seen["shapes"] = (tuple(estimate.shape), tuple(flow_time.shape), tuple(masked.shape))
        return {"content_check": estimate.float().pow(2).mean() * 0.01}

    losses = model({**batch, "aux_losses": checks, "frame_weights": torch.ones(3, 50)})
    assert abs(float(losses["mask_fraction"]) - 50 / 70) < 1e-6    # the 20 prompt frames are never masked
    assert seen["shapes"] == ((3, 50, codec.config.dim), (3,), (3, 50))   # the hook sees the clip, not the prompt
    assert "content_check" in losses and torch.isfinite(losses["total"])
    losses["total"].backward()
    plain = {k: v for k, v in batch.items() if not k.startswith("prompt_")}
    assert float(model(plain)["mask_fraction"]) == 1.0
    out = model.sample({k: v for k, v in batch.items() if k != "target_frames"}, steps=2)
    assert out.shape == (3, 50, codec.config.dim)                  # the prompt is not part of what comes back
    span = torch.zeros(3, 50, dtype=torch.bool)
    span[:, 10:30] = True
    edit = model.sample({k: v for k, v in batch.items() if k != "target_frames"}, steps=2, mask=span)
    assert torch.equal(edit[:, :10], batch["frames"][:, :10]) and torch.equal(edit[:, 30:], batch["frames"][:, 30:])
    held = model({**plain, "mask": span})                          # a mask can be given outright
    assert abs(float(held["mask_fraction"]) - 0.4) < 1e-6


def test_flow_times_are_drawn_near_the_middle_of_the_path():
    assert TriStreamConfig().time_sampling == "logit_normal" and TriStreamConfig().prompt_seconds == 0.0
    torch.manual_seed(0)
    drawn = torch.sigmoid(torch.randn(20000))
    assert float(((drawn > 0.25) & (drawn < 0.75)).float().mean()) > 0.7   # a uniform draw gives 0.5


def test_the_quantizer_is_exact_and_restarts_dead_codes_under_bf16():
    torch.manual_seed(0)
    vq = VectorQuantizer(dim=32, code_dim=8, size=64, decay=0.9, dead_threshold=1.0)
    vq.ema_size.zero_()                                            # every code is dead: all are restarted
    x = torch.randn(4, 25, 32)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out, codes, commitment = vq(x.to(torch.bfloat16))          # until 2.6.2: a dtype error at the restart
    assert out.dtype == torch.float32 and codes.shape == (4, 25) and torch.isfinite(commitment)
    assert vq.codebook.dtype == torch.float32 and bool(torch.isfinite(vq.codebook).all())
    vq.eval()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        cast = vq(x.to(torch.bfloat16))[1]
    exact = vq(x.to(torch.bfloat16).float())[1]
    assert torch.equal(cast, exact)                                # the same codes whatever the caller casts to


def test_content_logits_name_the_code_the_quantizer_picks(parts):
    codec, _, _ = parts
    frames = codec.listen(0.1 * torch.randn(2, 9600))
    logits = semantic_logits(codec, frames)
    assert logits.shape == (2, frames.shape[1], codec.config.codebook_size)
    assert torch.equal(logits.argmax(-1), codec.quantizer.semantic(frames)[1])
    frames.requires_grad_(True)
    semantic_logits(codec, frames).logsumexp(-1).sum().backward()
    assert frames.grad is not None and bool(torch.isfinite(frames.grad).all())


def test_the_onset_loss_counts_a_smeared_attack_more_than_a_quieter_hold():
    t = torch.arange(SR) / SR
    tone = 0.3 * torch.sin(2 * math.pi * 300 * t)
    hits = torch.zeros(SR)
    for start in range(2400, SR - 2400, 4800):                     # five sharp attacks
        hits[start : start + 1200] = tone[:1200]
    target = hits[None, None]
    smeared = torch.nn.functional.avg_pool1d(target, 241, 1, 120)  # the attacks spread over 10 ms
    assert float(onset_loss(target, target)) == 0.0
    assert float(onset_loss(smeared, target)) > float(onset_loss(0.9 * target, target)) > 0.0


def test_a_clip_is_played_into_another_register_exactly():
    t = torch.arange(SR) / SR
    tone = torch.sin(2 * math.pi * 440 * t)[None]
    up = shift_timbre(tone, 1.2)
    peak = float(torch.fft.rfft(up[0]).abs().argmax()) * SR / up.shape[-1]
    assert up.shape[-1] == 19968 and abs(peak - 528) < 2            # 1.2 times faster: 1.2 times higher
    assert float((resample_to(resample_to(tone, 30000), SR) - tone).abs().max()) < 1e-4   # nothing lost on the way
    assert shift_timbre(tone, 1.0) is tone
    track = torch.tensor([[0.0, 0.0, 200.0, 200.0, 210.0, 0.0, 220.0, 220.0, 0.0, 0.0]])
    moved = shift_pitch_track(track, 1.25)
    assert moved.shape == (1, 8) and moved[0, 2] == 250.0 and moved[0, 0] == 0.0   # unvoiced stays unvoiced
    assert fit_length(track, 12).shape == (1, 12) and fit_length(track, 4).tolist() == [[0.0, 0.0, 200.0, 200.0]]


def test_leftovers_of_a_backing_track_are_made_from_nothing():
    torch.manual_seed(1)
    voice = 0.2 * torch.randn(6, SR)
    residue = music_bleed(voice, SR, torch.rand(6, 4))
    below = 20 * torch.log10(residue.pow(2).mean(-1).sqrt() / voice.pow(2).mean(-1).sqrt())
    assert residue.shape == voice.shape and bool(torch.isfinite(residue).all())
    assert float(below.max()) < -7.5 and float(below.min()) > -22.5   # 8 to 22 dB under the voice
    mixed = augment_batch(voice.repeat(6, 1), SR, prob=1.0, generator=torch.Generator().manual_seed(4))
    assert mixed.shape == (36, SR) and bool(torch.isfinite(mixed).all())


def test_the_speaker_lesson_pulls_takes_of_one_singer_together():
    torch.manual_seed(0)
    voices = torch.nn.functional.normalize(torch.randn(6, 16), dim=-1)
    near = torch.nn.functional.normalize(voices + 0.05 * torch.randn(6, 16), dim=-1)
    singers = torch.arange(6)
    right = float(molab.voice_contrast(voices, near, singers))
    wrong = float(molab.voice_contrast(voices, near.roll(1, 0), singers))
    assert right < wrong
    twins = torch.tensor([0, 0, 2, 3, 4, 5])                       # two rows are the same singer: both are right
    assert float(molab.voice_contrast(voices, near, twins)) <= right + 1e-6
    assert torch.isfinite(molab.voice_contrast(voices, near, torch.zeros(6, dtype=torch.long)))


def test_the_learning_rate_warms_up_falls_with_the_hours_and_survives_a_resume():
    assert molab.cosine_rate(0, 0.0, 1000, 0.1) == pytest.approx(0.001)
    assert molab.cosine_rate(5000, 0.0, 1000, 0.1) == pytest.approx(1.0)
    assert molab.cosine_rate(5000, 0.5, 1000, 0.1) == pytest.approx(0.55)
    assert molab.cosine_rate(5000, 1.0, 1000, 0.1) == pytest.approx(0.1)
    assert molab.cosine_rate(5000, 7.0, 1000, 0.1) == pytest.approx(0.1)   # past its hours: the floor, not below
    assert molab.cosine_rate(5000, 0.7, 1000, 1.0) == pytest.approx(1.0)   # a floor of 1 is a constant rate
    from helix_lm.optim import build_optimizer

    net = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 2))
    optimizer = build_optimizer(net, "muon", lr=3e-4, weight_decay=0.05)
    full = molab.full_rates((optimizer,))
    optimizer.load_state_dict(optimizer.state_dict())              # a resume replaces every optimizer's groups
    molab.set_rates((optimizer,), full, 0.5)
    from helix_lm.optim.muon import unwrap_optimizers

    real = [g["lr"] for o in unwrap_optimizers(optimizer) for g in o.param_groups]
    assert real == pytest.approx([r * 0.5 for rates in full for r in rates])
    assert [g["lr"] for g in optimizer.param_groups] == real       # the joined list names the new groups


def test_averaged_weights_follow_slowly_are_saved_and_are_the_ones_used():
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(3, 3), torch.nn.BatchNorm1d(3))
    average = molab.Average({"model": net}, decay=0.99, every=1)
    start = net[0].weight.detach().clone()
    with torch.no_grad():
        net[0].weight.add_(1.0)
        net[1].running_mean.fill_(5.0)
    for step in range(1, 4):
        average.update(step)
    kept = average.copies["model"]
    moved = float((kept[0].weight - start).mean())
    assert 0.0 < moved < 1.0                                        # on the way, not there yet
    assert float(kept[1].running_mean.mean()) == 5.0                # running statistics are copied, not averaged
    state = {"model": net.state_dict(), "speaker": {"w": 1}, **average.state()}
    assert set(average.state()) == {"ema_model", "ema_updates"} and average.updates == 3
    again = molab.Average({"model": net}, decay=0.99)
    again.load(state)
    assert torch.equal(again.copies["model"][0].weight, kept[0].weight) and again.updates == 3
    assert molab.trained_weights(state)[0] is state["ema_model"]    # the average when a checkpoint has one
    assert molab.trained_weights({"model": 1, "speaker": 2}) == (1, 2)


def test_a_batch_doubling_has_to_pay_for_the_steps_it_costs(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(molab.time, "time", lambda: now[0])
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (1, 2), raising=False)

    def run(sizer, rates: dict) -> int:
        for _ in range(400):
            if sizer.done:
                break
            now[0] += sizer.size / rates.get(sizer.size, 1.0)
            sizer.tick(sizer.size)
        return sizer.size

    rates = {64: 100.0, 128: 120.0, 256: 130.0}                   # each doubling is 20 %, then 8 % faster
    gpu = SimpleNamespace(type="cuda")
    assert run(molab.BatchSizer(64, "t", gpu, log=lambda *_: None), rates) >= 128          # 8 % was enough before
    assert run(molab.BatchSizer(64, "t", gpu, log=lambda *_: None, gain=1.3), rates) == 64  # now it must be 30 %


def test_the_converter_shows_the_model_the_most_sung_stretch_and_keeps_the_best_try(parts):
    codec, model, speaker = parts
    converter = Converter(model, codec, speaker)
    quiet, sung = torch.zeros(2 * SR), 0.3 * torch.sin(2 * math.pi * 220 * torch.arange(3 * SR) / SR)
    reference = torch.cat([quiet, sung, quiet])
    assert converter.voice_prompt(reference, SR) == {}             # a model trained without a prompt gets none
    model.config.prompt_seconds = 2.0
    try:
        prompt = converter.voice_prompt(reference, SR)
        assert {v.shape[1] for v in prompt.values()} == {50}        # two seconds of frames, pitch and codes
        assert float((prompt["prompt_f0"] > 0).float().mean()) > 0.9   # the sung part, not the silence round it
        assert converter.voice_prompt(reference, SR) is prompt     # kept for the next chunk of the same reference
        batch = a_batch(codec, speaker, clips=1)
        converter.candidates = 3
        best = converter.best_of({k: v for k, v in batch.items() if k != "target_frames"}, 2, batch["speaker"])
        assert best.shape == (1, 50, codec.config.dim)
        wave, how = converter.convert(0.1 * torch.randn(SR), 200 + torch.zeros(25), batch["speaker"], SR, steps=2,
                                      reference=reference)  # fmt: skip
        assert wave.shape == (SR,) and "voice prompt" in how and "best of 3" in how
    finally:
        model.config.prompt_seconds = 0.0
