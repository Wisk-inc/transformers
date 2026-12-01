# Copyright 2026 Nathan. Licensed under the Apache License, Version 2.0.
"""What the 2.9.2 review (18 reviewers, before the first paid run) found. Each test failed on 2.9.1; nothing is
downloaded and everything runs on the CPU, with the GPU's behaviour stood in for where it differs."""

import torch
import torch.nn.functional as F

from helix_lm.music.tristream import TriStreamConfig, TriStreamForSinging


def kernel_without_safe_softmax(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, **kw):
    """Scaled dot-product attention as CUDA's memory-efficient kernel answers it: a row whose keys are all masked
    comes out NaN (the CPU's own kernel has given 0 there since torch 2.5, so the CPU never showed it). Under
    autocast a float mask is cast to the autocast type first, as the real wrapper does."""
    if attn_mask is not None and attn_mask.dtype != torch.bool and torch.is_autocast_enabled("cpu"):
        attn_mask = attn_mask.to(torch.get_autocast_dtype("cpu"))
    if attn_mask is not None and attn_mask.dtype == torch.bool:
        attn_mask = torch.zeros(attn_mask.shape, dtype=q.dtype).masked_fill(~attn_mask, float("-inf"))
    if kw.get("enable_gqa") and k.shape[-3] != q.shape[-3]:
        k = k.repeat_interleave(q.shape[-3] // k.shape[-3], dim=-3)
        v = v.repeat_interleave(q.shape[-3] // v.shape[-3], dim=-3)
    s = (q.float() @ k.float().transpose(-1, -2)) * (scale or q.shape[-1] ** -0.5)
    if is_causal:
        s = s.masked_fill(torch.ones(s.shape[-2:], dtype=torch.bool).triu(1), float("-inf"))
    if attn_mask is not None:
        s = s + attn_mask.float()
    return (torch.softmax(s, -1) @ v.float()).to(q.dtype)


def test_no_attention_row_reaches_the_kernel_with_every_key_masked(monkeypatch):
    # the trunk's index attention: its first block of frames has no earlier block to read. 2.9.1 sent that row to
    # SDPA with every key masked, trusting a finite minimum; on the card the kernel answers NaN, bf16 autocast turns
    # the minimum into -inf anyway, and NaN times the zero that was meant to hide the row is NaN: the first
    # training step of the paid run would have gone NaN, and every one after it
    import helix_lm.model as hm

    torch.manual_seed(0)
    config = TriStreamConfig.named("ts-tiny", trunk_streams=2, trunk_block=8, lookahead_frames=8, dropout=0.0,
                                   cfg_dropout=0.0, formant_invariance_weight=0.0)  # fmt: skip
    model = TriStreamForSinging(config).train()
    b, t = 2, 48
    batch = {"source": torch.randn(b, t, config.source_dim) * 0.3, "noise": torch.randn(b, t, 34) * 0.3,
             "frames": torch.randn(b, t, config.frame_dim), "phonemes": torch.full((b, 1), -1),
             "speaker": torch.randn(b, config.speaker_dim), "mask_all": True}  # fmt: skip
    dead = []
    real = hm.HelixBraid._blocked_attention

    def counting(self, query_blocks, keys, values, valid, head_mask, logit_bias):
        dead.append(int((~valid.any(-1)).sum()))
        return real(self, query_blocks, keys, values, valid, head_mask, logit_bias)

    monkeypatch.setattr(hm.HelixBraid, "_blocked_attention", counting)
    monkeypatch.setattr(F, "scaled_dot_product_attention", kernel_without_safe_softmax)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss = model(dict(batch))["total"]
    loss.backward()
    assert sum(dead) == 0 and len(dead) > 0
    assert bool(torch.isfinite(loss))
    assert all(bool(torch.isfinite(p.grad).all()) for p in model.parameters() if p.grad is not None)


# ------------------------------------------------------------------------------- the 2.9 code on the card --
# 2.9 added the joins (seams), the glitch repair built on them and the production lessons, and none of it was ever
# run through the simulated card of test_gpu_paths: the repair made its counts on the CPU and would have stopped
# the evaluation on the first clip with a click, after the 32 hours of training
def _voice_with_a_hole():
    from helix_lm.audio.data import synthetic_voice

    x = 0.5 * synthetic_voice(1.0, 24000, f0=220.0, seed=3)
    x[12000:12360] = 0.0                                        # a 15 ms dropout
    x[6000] += 0.8                                              # and a click
    return x


def test_the_glitch_repair_runs_on_the_card():
    from test_gpu_paths import DeviceCheck, OnGpu

    from helix_lm.music.effects import detect_glitches, repair_glitches

    x = _voice_with_a_hole().as_subclass(OnGpu)
    with DeviceCheck() as check:
        found = detect_glitches(x, 24000)
        out = repair_glitches(x, 24000, found)
    assert not check.found, check.found
    assert out.shape == x.shape and bool(torch.isfinite(out.as_subclass(torch.Tensor)).all())


def test_a_bridge_next_to_the_clip_edge_keeps_its_length():
    # a stretch shorter than a period of the shortest pitch gave fewer samples than asked, and the crossfade then
    # failed on the sizes: a glitch 4 to 5 ms from either end of a render ended its repair
    from helix_lm.music.effects import detect_glitches, repair_glitches
    from helix_lm.music.seams import bridge

    x = _voice_with_a_hole()
    for a, b in ((70, 80), (90, 100), (x.numel() - 100, x.numel() - 90)):
        out = bridge(x, a, b, 24000)
        assert out.shape == x.shape and bool(torch.isfinite(out).all())
    for at in (110, x.numel() - 110):
        y = x.clone()
        y[at] += 0.9
        assert repair_glitches(y, 24000, detect_glitches(y, 24000)).shape == y.shape


def test_the_production_lessons_run_on_the_card():
    from test_gpu_paths import DeviceCheck, OnGpu

    from helix_lm.audio.data import synthetic_voice
    from helix_lm.music.vocal_fx import production_batch, tuned_batch

    torch.manual_seed(0)
    waves = torch.stack([0.5 * synthetic_voice(1.0, 24000, f0=110 * 1.4**k, seed=k) for k in range(4)])
    for seed in range(3):                                       # every clip chosen; three draws reach the branches
        with DeviceCheck() as check:
            gen = torch.Generator().manual_seed(seed)
            out = production_batch(waves.as_subclass(OnGpu), 24000, 1.0, generator=gen, frame_rate=93.75)
            tuned = tuned_batch(waves.as_subclass(OnGpu), 24000, 1.0, generator=gen, frame_rate=93.75)
        assert not check.found, check.found
        assert bool(torch.isfinite(out.as_subclass(torch.Tensor)).all())
        assert bool(torch.isfinite(tuned.as_subclass(torch.Tensor)).all())
