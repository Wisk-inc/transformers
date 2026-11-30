# Copyright 2026 Nathan. Licensed under the Apache License, Version 2.0.
"""
The lead voice out of a stereo vocal stem.

A separator gives the vocals of a song as one stem, and in a produced song that stem is more than one voice: the
lead, and under it harmonies, doubles and ad-libs. A conversion sings one line. Given the stack, the pitch
tracker hears two pitches where it reports one, the content model hears two mouths, and the measurements of
breath read the second voice as noise in the first.

What tells the lead from the rest, in most productions, is where they sit: the lead is in the middle, the same
in both channels, and the stack is spread, each take on its own side. :func:`split_lead` keeps what the two
channels agree on and gives the rest back separately, so the caller can lay it under the converted lead as it
is, leave it out, or convert each side as a voice of its own.

It is a mask on the spectrogram, with no model behind it, and it can only use what the mix gives: harmonies
that were left in the middle stay with the lead (for those, the pitch tracker holds its line and the singing
model is taught with a second voice under what it hears), and whatever of the lead was spread (a wide reverb)
goes with the rest. On a mono song there is nothing to split, and the stem is passed through.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def stereo_width(vocal: torch.Tensor) -> float:
    """The power of what differs between the two channels of ``vocal (2, N)`` over the power of what they
    share, in dB: about -40 for a mono stem written to two channels, -15 to -5 for a lead with a wide stack."""
    mid, side = (vocal[0] + vocal[1]) / 2, (vocal[0] - vocal[1]) / 2
    return 10 * math.log10(float(side.pow(2).mean() + 1e-12) / float(mid.pow(2).mean() + 1e-12))


def split_lead(vocal: torch.Tensor, sample_rate: int, sharpness: float = 3.0, least_width_db: float = -25.0,
               n_fft: int = 2048) -> tuple[torch.Tensor, torch.Tensor, dict]:  # fmt: skip
    """
    ``vocal (2, N)``, the stereo vocal stem of a song -> ``(lead (N,), rest (2, N), info)``.

    ``lead`` is what the channels have in common: in each cell of the spectrogram, the mean of the two channels
    times how alike they are there (their cross-spectrum over their power, averaged over the cells around it,
    to the power ``sharpness``). ``rest`` is each channel without the lead. ``lead + rest.mean(0)`` is the
    stem's mono sum again, exactly. A stem narrower than ``least_width_db`` is not split: ``lead`` is its mono
    sum and ``rest`` is silence. ``info`` says what was done (``split``, ``width_db``, ``rest_share``: the
    share of the stem's power that went to the rest).
    """
    if vocal.dim() == 1 or vocal.shape[0] == 1:
        mono = vocal.reshape(-1)
        return mono, torch.zeros(2, mono.numel(), device=mono.device), {"split": False, "width_db": -120.0,
                                                                        "rest_share": 0.0}  # fmt: skip
    vocal = vocal[:2].float()
    mid = vocal.mean(0)
    width = stereo_width(vocal)
    if width < least_width_db or vocal.shape[-1] < n_fft:
        return mid, torch.zeros_like(vocal), {"split": False, "width_db": width, "rest_share": 0.0}
    hop = n_fft // 4
    window = torch.hann_window(n_fft, device=vocal.device)
    spec = torch.stft(vocal, n_fft, hop, window=window, return_complex=True)          # (2, F, T)
    cross = (spec[0] * spec[1].conj()).real
    power = (spec[0].abs().pow(2) + spec[1].abs().pow(2)) / 2

    def around(x: torch.Tensor) -> torch.Tensor:
        return F.avg_pool2d(x[None, None], 3, stride=1, padding=1, count_include_pad=False)[0, 0]

    alike = (around(cross) / (around(power) + 1e-10)).clamp(0, 1)
    centre = alike.pow(sharpness) * (spec[0] + spec[1]) / 2
    lead = torch.istft(centre, n_fft, hop, window=window, length=vocal.shape[-1])
    rest = vocal - lead[None]
    share = float(rest.mean(0).pow(2).mean() / mid.pow(2).mean().clamp(min=1e-12))
    if share > 0.5:  # most of the stem is not common to the channels: the lead is not in the middle (panned)
        return mid, torch.zeros_like(vocal), {"split": False, "width_db": width, "rest_share": 0.0}
    return lead, rest, {"split": True, "width_db": width, "rest_share": share}


__all__ = ["split_lead", "stereo_width"]
