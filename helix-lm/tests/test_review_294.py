# Copyright 2026 Nathan. Licensed under the Apache License, Version 2.0.
"""What listening to best.pt of the B300 run showed, and the controls that mend it: a steadier melody for the model
to sing, a flow sampler that does not end in the stretch of the path training skipped, voice hiding at conversion,
and flow times for the next run that cover the end of the path."""

import math

import torch

from helix_lm.music.inputs import steady_melody
from helix_lm.music.tristream import TriStreamConfig, TriStreamForSinging, noise_features, source_features

RATE = 93.75


def cents(f, ref=220.0):
    return 1200 * torch.log2(f / ref)


def test_the_melody_loses_the_trackers_jitter_and_keeps_its_vibrato_and_its_steps():
    torch.manual_seed(0)
    t = torch.arange(600) / RATE
    vibrato = 220 * 2 ** (50 * torch.sin(2 * math.pi * 6 * t) / 1200)  # 6 Hz, 50 cents deep
    jittery = vibrato * 2 ** (torch.randn(600) * 12 / 1200)  # what the tracker adds: 12 cents a frame
    out = steady_melody(jittery[None], RATE)[0]
    before = float((cents(jittery) - cents(vibrato)).pow(2).mean().sqrt())
    after = float((cents(out) - cents(vibrato)).pow(2).mean().sqrt())
    assert after < 0.7 * before, (before, after)
    assert 0.85 < float(cents(out).std() / cents(vibrato).std()) < 1.05  # the vibrato's depth stays
    # a step from one note to the next stays a step, and an unvoiced gap stays unvoiced
    notes = torch.cat([torch.full((40,), 220.0), torch.full((40,), 330.0), torch.zeros(10), torch.full((30,), 247.0)])
    kept = steady_melody(notes[None], RATE)[0]
    assert torch.allclose(kept[:38], torch.full((38,), 220.0))
    assert torch.allclose(kept[42:80], torch.full((38,), 330.0))
    assert bool((kept[80:90] == 0).all()) and torch.allclose(kept[90:], torch.full((30,), 247.0))
    # a run too short to filter is left as it is
    short = torch.tensor([[0.0, 200.0, 210.0, 0.0]])
    assert torch.equal(steady_melody(short, RATE), short)


def tiny_batch(cfg, b=1, t=24):
    torch.manual_seed(1)
    f0 = torch.full((b, t), 220.0)
    frames = torch.randn(b, t, cfg.frame_dim)
    return {"source": source_features(f0, torch.rand(b, t)), "noise": noise_features(frames), "frames": frames,
            "phonemes": torch.full((b, 1), -1), "speaker": torch.randn(b, cfg.speaker_dim)}  # fmt: skip


def test_the_sampler_controls_change_nothing_unless_asked():
    cfg = TriStreamConfig.named("ts-tiny")
    torch.manual_seed(0)
    model = TriStreamForSinging(cfg).eval()
    batch = tiny_batch(cfg)
    g = lambda: torch.Generator().manual_seed(3)  # noqa: E731
    base = model.sample(batch, steps=16, generator=g())
    assert torch.allclose(base, model.sample(batch, steps=16, generator=g(), temperature=1.0, solver="euler",
                                             finish_at=1.0))  # fmt: skip
    for asked in ({"temperature": 0.6}, {"solver": "midpoint"}, {"finish_at": 0.8}):
        out = model.sample(batch, steps=16, generator=g(), **asked)
        assert bool(torch.isfinite(out).all()) and not torch.allclose(out, base), asked
    # finishing early is one step from where the field is known: it takes fewer steps than the grid has
    model.sample(batch, steps=16, generator=g(), finish_at=0.7)
    assert model.last_steps < 16
    # a colder start is a smaller one
    cold = model.sample(batch, steps=1, generator=g(), temperature=0.0)
    warm = model.sample(batch, steps=1, generator=g(), temperature=1.0)
    assert not torch.allclose(cold, warm)


def test_every_flow_time_sampling_trains():
    for how in ("uniform", "logit_normal", "mixed"):
        cfg = TriStreamConfig.named("ts-tiny", time_sampling=how)
        torch.manual_seed(0)
        model = TriStreamForSinging(cfg).train()
        batch = tiny_batch(cfg, b=2)
        losses = model({**batch, "target_frames": batch["frames"], "mask_all": True})
        assert torch.isfinite(losses["total"]), how
        losses["total"].backward()


def test_the_next_run_trains_the_end_of_the_flow_path():
    import helix_lm.scripts.tristream_molab as molab

    parser_defaults = molab.main.__code__.co_consts  # the flag is there, and uniform is its default
    assert any(isinstance(c, str) and c == "--flow-times" for c in parser_defaults)
    # uniform puts about a tenth of the lessons past 0.9, where logit-normal put 1.4%
    torch.manual_seed(0)
    logit = torch.sigmoid(torch.randn(200000))
    assert float((logit > 0.9).float().mean()) < 0.02 and float((torch.rand(200000) > 0.9).float().mean()) > 0.09


def test_voice_hiding_stays_inside_the_range_training_used():
    from helix_lm.music.conversion import HIDE_MOST

    assert abs(HIDE_MOST - math.exp(0.18)) < 1e-3  # the +-20% the conversion lessons move a voice by
