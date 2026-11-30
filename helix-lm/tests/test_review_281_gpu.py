# Copyright 2026 Nathan. Licensed under the Apache License, Version 2.0.
"""What the 2.8.1 review found that only a GPU run would show, shown on the CPU. Each of these failed on 2.8.0."""

import math
import os

import torch
from torch.overrides import TorchFunctionMode

os.environ.setdefault("HELIX_TINY_PRETRAINED", "1")
os.environ.setdefault("HELIX_ALLOW_CPU", "1")

from helix_lm.audio.data import synthetic_voice  # noqa: E402
from helix_lm.audio.teacher import Teacher  # noqa: E402
from helix_lm.music import distill, longform, regularize  # noqa: E402

SR = 24000


class AsOnAGpu(torch.autocast):
    """``torch.autocast("cuda", float16, enabled=source.is_cuda)`` in Teacher.convert, as a GPU runs it."""

    def __init__(self, device_type, dtype=None, enabled=True, cache_enabled=None):
        if device_type == "cuda":
            device_type, enabled = "cpu", True
        super().__init__(device_type, dtype=dtype, enabled=enabled, cache_enabled=cache_enabled)


class Syncs(TorchFunctionMode):
    """Counts what is a host-device sync when the tensor is on a GPU."""

    def __init__(self):
        super().__init__()
        self.count = 0

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if getattr(func, "__name__", "") in ("__bool__", "__float__", "__int__", "item", "tolist", "nonzero"):
            self.count += 1
        return func(*args, **(kwargs or {}))


def test_a_silent_voice_clip_does_not_turn_the_teachers_rendition_into_nan_under_a_gpus_casts(monkeypatch):
    # On a GPU the teacher converts under float16 autocast (teacher.py:526-527). whisper_features' mel matmul then
    # runs in float16, where clamp(min=1e-10) is clamp(min=0): a voice clip (or take) of digital silence reads as
    # log10(0) = -inf, its words and its rendition as nan, and stage_teacher (tristream_molab.py:3381-3382) raises
    # "the teacher gave a sound that is not a number", which ends the stage for the rest of the run
    teacher = Teacher.tiny(0)
    t = torch.arange(3 * SR) / SR
    source = (0.3 * torch.sin(2 * math.pi * 220 * t))[None].repeat(2, 1)
    prompt = (0.3 * torch.sin(2 * math.pi * 150 * t[: 2 * SR]))[None].repeat(2, 1)
    prompt[1] = 0.0
    take_f0, voice_f0 = distill.teacher_pitch(source), distill.teacher_pitch(prompt)
    noise = torch.randn(2, take_f0.shape[1], teacher.config.num_mels, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        plain, _ = teacher.convert(source, prompt, take_f0, voice_f0, shift=0, steps=2, noise=noise)
        monkeypatch.setattr(torch, "autocast", AsOnAGpu)
        cast, _ = teacher.convert(source, prompt, take_f0, voice_f0, shift=0, steps=2, noise=noise)
    assert bool(torch.isfinite(plain).all())                       # the CPU path: fine
    assert bool(torch.isfinite(cast).all())                        # the GPU path: nan in the silent row
    assert float((plain - cast).abs().max()) < 0.05 * float(plain.abs().max())


def test_breath_events_reads_a_clip_with_a_bounded_number_of_syncs():
    # prepare measures every clip on the GPU (measure_clip, data.py:309-314). breath_events walks the frames in
    # Python with two bool() a frame on the GPU tensor: 64 million waits for 310 hours of audio
    wave = 0.5 * synthetic_voice(10.0, SR, f0=220.0, seed=1)
    counter = Syncs()
    with counter:
        regularize.breath_events(wave, SR)
    assert counter.count < 50, f"{counter.count} syncs for 250 frames"


def test_a_chunk_edge_snaps_to_an_anchor_without_making_the_chunk_longer_than_a_chunk():
    # _convert_long converts each span with _convert, which sends anything longer than chunk_seconds back to
    # _convert_long: a span that grew past chunk_frames to reach an anchor recurses until RecursionError (swap)
    spans = longform.plan_chunks(1000, 281, 187, anchors=torch.tensor([301]))
    assert max(end - start for start, end in spans) <= 281
    assert spans[0][0] == 0 and spans[-1][1] == 1000
