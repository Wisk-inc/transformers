# Copyright 2026 Nathan. Licensed under the Apache License, Version 2.0.
"""
How a sound becomes what the singing model is given, in one place.

Training, evaluation and conversion each built the model's inputs themselves until 2.7, and twice they drifted
apart: conversion gave the model content codes that training had never shown it (fixed in 2.6.1), and a pitch
track prepared at 25 frames a second was read as if it were at the codec's rate. Everything that turns a
waveform into inputs is here now, and the three callers use it:

* :func:`at_level` brings a clip to a set peak (a model taught on clips at their own level learns which corpus a
  clip is from by how loud it is);
* :func:`pitch_track` is the pitch, and how far each frame is from periodic, on the codec's own time line,
  computed where the audio is (the GPU in training);
* :func:`clip_inputs` and :func:`prompt_inputs` are the model's inputs for a clip and for a voice prompt, by
  the recipe the model's configuration names (``noise_input``, ``level_peak``).

``codec`` is either backend: the codec of this package or :class:`helix_lm.audio.pretrained.MelCodec`.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ..audio.yin import VOICED, yin_f0
from .tristream import measured_noise, noise_features, resample_pitch, source_features


def measured(config) -> bool:
    """True when the model was taught with the noise stream reading measurements of the sound."""
    return getattr(config, "noise_input", "frames") == "measured"


def level_of(config) -> float:
    """The peak clips are brought to for this model; 0 when it reads them as they are."""
    return float(getattr(config, "level_peak", 0.0) or 0.0)


def at_level(wave: torch.Tensor, peak) -> tuple[torch.Tensor, torch.Tensor]:
    """``wave (..., N)`` with each row's highest sample at ``peak`` (a number, or one value per row), and the
    gain that did it (``(..., 1)``; divide by it to go back). A row that is silence is left alone."""
    top = wave.abs().amax(-1, keepdim=True)
    peak = torch.as_tensor(peak, dtype=wave.dtype, device=wave.device)
    if peak.dim() > 0:
        peak = peak.reshape(*top.shape)
    gain = torch.where(top > 1e-4, peak / top.clamp(min=1e-4), torch.ones_like(top))
    return wave * gain, gain


def hop_of(codec, sample_rate: int) -> int:
    return int(round(sample_rate / codec.config.frame_rate))


def mend_octaves(f0: torch.Tensor, window: int = 5) -> torch.Tensor:
    """A pitch track ``(B, T)`` with its octave slips put back: a voiced frame most of an octave away from the
    middle value of the voiced frames around it (``window`` wide) takes that middle value. A tracker slips to
    half or double the pitch for a frame or two on a breathy or creaky note; a singer's own octave leap lasts
    longer than that and is the middle value itself from its first frame, so it stays."""
    if f0.shape[-1] < window:
        return f0
    half = window // 2
    nothing = float("nan")
    log = torch.where(f0 > 0, torch.log2(f0.clamp(min=1.0)), torch.full_like(f0, nothing))
    around = F.pad(log[:, None], (half, half), value=nothing)[:, 0].unfold(-1, window, 1)
    middle = around.nanmedian(-1).values
    slipped = (f0 > 0) & torch.isfinite(middle) & ((log - middle).abs() > 0.8)
    return torch.where(slipped, torch.pow(2.0, middle), f0)


@torch.no_grad()
def pitch_track(
    wave: torch.Tensor, sample_rate: int, frame_rate: float, frames: int | None = None, chunk: int = 32,
    centre: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``wave (B, N)`` -> ``(f0 (B, T) in Hz with 0 where unvoiced, aperiodicity (B, T) from 0 to 1)``, frame
    ``i`` centred on the middle of codec frame ``i`` (``centre=0`` puts it at the frame's start), cut or filled
    to ``frames``. ``chunk`` clips at a time: the tracker holds a window of samples for every frame, which for a
    whole batch at once is gigabytes."""
    f0s, rough = [], []
    for part in wave.reshape(-1, wave.shape[-1]).split(chunk):
        f0, confidence = yin_f0(part, sample_rate, frame_rate, return_confidence=True, centre=centre)
        f0s.append(f0)
        away = 1.0 - confidence
        # silence has no period and no noise either: the tracker's difference is 0 there, which would read as
        # perfectly periodic. An unvoiced frame is never nearer to periodic than the voicing line allows
        rough.append(torch.where((f0 <= 0) & (away < VOICED), torch.ones_like(away), away))
    f0, aperiodicity = mend_octaves(torch.cat(f0s)), torch.cat(rough)
    if frames is not None:
        f0 = f0[:, :frames]
        aperiodicity = aperiodicity[:, :frames]
        if f0.shape[1] < frames:
            f0 = F.pad(f0, (0, frames - f0.shape[1]))
            aperiodicity = F.pad(aperiodicity, (0, frames - aperiodicity.shape[1]), value=1.0)
    return f0, aperiodicity


@torch.no_grad()
def noise_input(config, wave: torch.Tensor, sample_rate: int, frames: torch.Tensor, hop: int,
                aperiodicity: torch.Tensor | None = None) -> torch.Tensor:  # fmt: skip
    """The noise stream's input for ``frames (B, T, D)`` of ``wave (B, N)``, by the model's recipe."""
    if not measured(config):
        return noise_features(frames)
    if aperiodicity is None:
        aperiodicity = pitch_track(wave, sample_rate, sample_rate / hop, frames.shape[1])[1]
    return measured_noise(wave, sample_rate, hop, frames.shape[1], aperiodicity)


@torch.no_grad()
def clip_inputs(codec, config, wave: torch.Tensor, sample_rate: int, f0: torch.Tensor | None = None) -> dict:
    """
    The inputs of ``wave (B, N)`` (already at the model's level, see :func:`at_level`): ``frames``, ``f0``,
    ``energy``, ``source``, ``noise`` and ``semantic``, all on the codec's time line. ``f0 (B, T')`` is the pitch
    to sing when the caller has one (a moved or corrected melody); it is brought to the codec's frames. Without
    it the pitch of the clip itself is tracked.
    """
    frames = codec.listen(wave)
    t = frames.shape[1]
    hop = hop_of(codec, sample_rate)
    tracked, aperiodicity = pitch_track(wave, sample_rate, codec.config.frame_rate, t)
    f0 = tracked if f0 is None else resample_pitch(f0.to(wave.device).float().reshape(wave.shape[0], -1), t)
    energy = codec.energy(frames)
    return {
        "frames": frames,
        "f0": f0,
        "energy": energy,
        "source": source_features(f0, energy),
        "noise": noise_input(config, wave, sample_rate, frames, hop, aperiodicity),
        "semantic": codec.content(wave, frames),
    }


@torch.no_grad()
def prompt_inputs(codec, config, wave: torch.Tensor, sample_rate: int, frames: torch.Tensor | None = None) -> dict:
    """The voice prompt made of ``wave (B, n)``: the keys :meth:`TriStreamForSinging._with_prompt` reads
    (``prompt_frames``, ``prompt_f0``, ``prompt_semantic``, ``prompt_energy``, ``prompt_noise``)."""
    if frames is None:
        frames = codec.listen(wave)
    t = frames.shape[1]
    hop = hop_of(codec, sample_rate)
    f0, aperiodicity = pitch_track(wave, sample_rate, codec.config.frame_rate, t)
    return {
        "prompt_frames": frames,
        "prompt_f0": f0,
        "prompt_semantic": codec.content(wave, frames),
        "prompt_energy": codec.energy(frames),
        "prompt_noise": noise_input(config, wave, sample_rate, frames, hop, aperiodicity),
    }


def gates_for(config, **overrides):
    """The fail-safe loop's gates for a model: its frame rate, and a fine rate that is a whole multiple of it
    (100 a second for a codec at 25 or 50; the frame rate itself for one at 75 or 93.75, where rounding the
    ratio to 1 would misplace the fine curve by a few percent)."""
    from .failsafe import Gates

    rate = float(config.frame_rate)
    fine = rate * max(1, round(100.0 / rate))
    return Gates(**{"steps": config.flow_steps, "frame_rate": rate, "fine_rate": fine, **overrides})


__all__ = [
    "at_level",
    "clip_inputs",
    "gates_for",
    "hop_of",
    "level_of",
    "measured",
    "mend_octaves",
    "noise_input",
    "pitch_track",
    "prompt_inputs",
]
