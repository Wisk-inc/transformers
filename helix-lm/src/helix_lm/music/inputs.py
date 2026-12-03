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
  the recipe the model's configuration names (``noise_input``, ``level_peak``);
* :func:`texture_of` and :func:`with_texture` take how breathy or rough a voice is from the voice that is
  asked for, and leave the clip only the say in where the breaths and consonants fall (2.8).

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


def steady_melody(f0: torch.Tensor, frame_rate: float, median_ms: float = 30.0, mean_ms: float = 30.0) -> torch.Tensor:
    """A pitch track ``(B, T)`` with the tracker's frame-to-frame jitter taken off, one voiced run at a time and in
    log frequency: the middle value over ``median_ms`` (a step from one note to the next stays a step), then the
    mean over ``mean_ms``. On a 6 Hz vibrato with 12 cents of jitter on it, 40% of the jitter goes and nine
    tenths of the vibrato's depth stays (0.93 of it at 5 Hz, 0.89 at 7 Hz).

    The tracker hands the model 13 to 21 cents of jitter from one frame to the next on a held note (the 90th
    percentile, more on a low voice), and the model sings what it is given: a held note came out shaking."""
    f0 = f0.float()
    out = f0.clone()
    med = max(1, int(round(median_ms / 1000.0 * frame_rate)) | 1)
    box = max(1, int(round(mean_ms / 1000.0 * frame_rate)) | 1)
    for row in range(f0.shape[0]):
        voiced = (f0[row] > 0).int()
        edges = torch.diff(F.pad(voiced, (1, 1))).nonzero().flatten().tolist()
        for start, end in zip(edges[::2], edges[1::2], strict=True):
            if end - start < 3:
                continue
            log = torch.log2(f0[row, start:end])
            k = min(med, (end - start) | 1 if (end - start) % 2 else end - start - 1)
            if k > 1:
                padded = F.pad(log[None, None], (k // 2, k // 2), mode="replicate")[0, 0]
                log = padded.unfold(0, k, 1).median(-1).values
            b = min(box, k)
            if b > 1:
                log = F.avg_pool1d(log[None, None], b, 1, b // 2, count_include_pad=False)[0, 0][: end - start]
            out[row, start:end] = torch.pow(2.0, log)
    return out


def bands_below(codec, hz: float) -> int:
    """How many of the codec's frame bands lie below ``hz`` (by their mel band's centre), for the pretrained
    backend; 0 for this package's own codec, whose frames are not bands of a spectrum."""
    basis = getattr(codec, "mel_basis", None)
    if basis is None or getattr(codec, "backend", "own") != "pretrained":
        return 0
    basis = basis.float().cpu()
    freqs = torch.arange(basis.shape[1], dtype=torch.float32) * float(codec.config.sample_rate) / (
        2 * (basis.shape[1] - 1))
    centres = (basis * freqs).sum(1) / basis.sum(1).clamp(min=1e-9)
    return int((centres < hz).sum())


def band_temperature(codec, low: float, top: float, start_hz: float = 1500.0, full_hz: float = 4000.0):
    """The flow's starting noise per frame band (TriStream.sample's ``temperature``): ``low`` below ``start_hz``,
    rising to ``top`` at ``full_hz`` and above, by each mel band's centre (the pretrained backend). A plain number
    for this package's own codec, whose frames are not bands of a spectrum, or when the two are the same."""
    basis = getattr(codec, "mel_basis", None)
    if abs(top - low) < 1e-9 or basis is None or getattr(codec, "backend", "own") != "pretrained":
        return float(low)
    basis = basis.float().cpu()
    freqs = torch.arange(basis.shape[1], dtype=torch.float32) * float(codec.config.sample_rate) / (
        2 * (basis.shape[1] - 1))
    centres = (basis * freqs).sum(1) / basis.sum(1).clamp(min=1e-9)
    ramp = ((centres - start_hz) / (full_hz - start_hz)).clamp(0.0, 1.0)
    return float(low) + (float(top) - float(low)) * ramp


def vibrato_depth(f0: torch.Tensor, frame_rate: float, amount: float, period_ms: float = 180.0) -> torch.Tensor:
    """A pitch track ``(B, T)`` with its vibrato ``amount`` times as deep: 0 takes it off, 1 leaves the track as it
    is, 2 doubles it. One voiced run at a time and in log frequency, the track is split into its slow line (the
    mean over one vibrato period, ``period_ms``: 5.5 Hz) and what moves around it; only the second is scaled.
    Scoops into a note and falls at its end move with it, as a singer's do when they sing with more vibrato."""
    if abs(amount - 1.0) < 1e-6:
        return f0
    f0 = f0.float()
    out = f0.clone()
    width = max(3, int(round(period_ms / 1000.0 * frame_rate)) | 1)
    for row in range(f0.shape[0]):
        voiced = (f0[row] > 0).int()
        edges = torch.diff(F.pad(voiced, (1, 1))).nonzero().flatten().tolist()
        for start, end in zip(edges[::2], edges[1::2], strict=True):
            if end - start < width:  # too short to hold a vibrato: left as it is
                continue
            log = torch.log2(f0[row, start:end])
            slow = F.avg_pool1d(F.pad(log[None, None], (width // 2, width // 2), mode="replicate"), width, 1)[0, 0]
            out[row, start:end] = torch.pow(2.0, slow + float(amount) * (log - slow))
    return out


@torch.no_grad()
def pitch_track(
    wave: torch.Tensor, sample_rate: int, frame_rate: float, frames: int | None = None, chunk: int = 32,
    centre: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``wave (B, N)`` -> ``(f0 (B, T) in Hz with 0 where unvoiced, aperiodicity (B, T) from 0 to 1)``, frame
    ``i`` centred on the middle of codec frame ``i`` (``centre=0`` puts it at the frame's start), cut or filled
    to ``frames``. ``chunk`` clips at a time: the tracker holds a window of samples for every frame, which for a
    whole batch at once is gigabytes."""
    flat = wave.reshape(-1, wave.shape[-1])
    if flat.shape[0] == 0 or flat.shape[-1] == 0:  # no rows, or no sound: no pitch, and nothing periodic
        count = frames if frames is not None else 0
        return flat.new_zeros(flat.shape[0], count), flat.new_ones(flat.shape[0], count)
    f0s, rough = [], []
    for part in flat.split(chunk):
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


#: the channels of the measured noise stream (``tristream.measured_noise``) and the range each lives in
TEXTURE_CHANNELS = 4
_TEXTURE_TOP = (1.0, 1.0, 1.0, 1.5)


def texture_of(noise: torch.Tensor, f0: torch.Tensor, least: int = 8) -> torch.Tensor:
    """The texture of a voice: the middle value of each measured channel of ``noise (B, T, C)`` over its voiced
    frames (``f0 (B, T) > 0``), ``(B, 4)``. How far from periodic the voice is while it sings, how much of it
    is above 4 kHz, how flat its spectrum is. A row with fewer than ``least`` voiced frames gives nan: nothing
    is known of its voice."""
    t = min(noise.shape[1], f0.shape[1])
    voiced = f0[:, :t] > 0
    values = noise[:, :t, :TEXTURE_CHANNELS].float()
    values = torch.where(voiced[..., None], values, torch.full_like(values, float("nan")))
    middle = values.nanmedian(dim=1).values
    return torch.where((voiced.sum(1) >= least)[:, None], middle, torch.full_like(middle, float("nan")))


def with_texture(noise: torch.Tensor, f0: torch.Tensor, of_voice: torch.Tensor, own: torch.Tensor | None = None,
                 amount: float = 1.0) -> torch.Tensor:  # fmt: skip
    """
    ``noise (B, T, C)`` with the texture of another voice: its voiced frames are moved, channel by channel, by
    the distance between that voice's texture ``of_voice (B, 4)`` and the clip's ``own`` (measured on the clip
    when not given). The clip keeps what changes from frame to frame (a breathy onset, a note that roughens),
    and the level all of it sits at comes from the voice that is asked for. Unvoiced frames, where the
    consonants and the breaths are, stay as they were measured. ``amount`` is how much of the move is made.

    The noise stream measures the sound of the clip, and an airy singer measures airy on every note. In
    training that is the right answer, because the clip and the voice asked for are the same singer. In a
    conversion they are not, and the airy measurements told the model to sing the new voice airy: the old
    singer with a new colour. Where a voice is unknown (nan in either texture) nothing is moved.
    """
    if amount <= 0:
        return noise
    t = min(noise.shape[1], f0.shape[1])
    if own is None:
        own = texture_of(noise, f0)
    shift = amount * (of_voice.to(noise.device).float() - own.to(noise.device).float())
    shift = torch.where(torch.isfinite(shift), shift, torch.zeros_like(shift))
    top = torch.tensor(_TEXTURE_TOP, device=noise.device)
    out = noise.clone()
    voiced = (f0[:, :t] > 0)[..., None]
    part = noise[:, :t, :TEXTURE_CHANNELS].float()
    part = torch.where(voiced, torch.minimum((part + shift[:, None]).clamp(min=0.0), top), part)
    out[:, :t, :TEXTURE_CHANNELS] = part.to(noise.dtype)
    return out


@torch.no_grad()
def texture_of_wave(config, wave: torch.Tensor, sample_rate: int, hop: int) -> torch.Tensor | None:
    """:func:`texture_of` for a sound ``wave (N,)`` of any length (a whole vocal), without the codec; None for
    a model whose noise stream does not read measurements."""
    if not measured(config) or wave.numel() < 4 * hop:
        return None
    frames = wave.shape[-1] // hop
    f0, aperiodicity = pitch_track(wave[None], sample_rate, sample_rate / hop, frames)
    return texture_of(measured_noise(wave[None], sample_rate, hop, frames, aperiodicity), f0)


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
    "band_temperature",
    "bands_below",
    "clip_inputs",
    "gates_for",
    "hop_of",
    "level_of",
    "measured",
    "mend_octaves",
    "noise_input",
    "pitch_track",
    "prompt_inputs",
    "texture_of",
    "texture_of_wave",
    "vibrato_depth",
    "with_texture",
]
