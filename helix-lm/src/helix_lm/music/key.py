# Copyright 2026 Nathan. Licensed under the Apache License, Version 2.0.
"""
Where a melody has to sit for a voice to sing it.

A conversion gives the model a melody and a voice. When the two do not fit (a soprano's line and a low man's
voice) the model has two bad choices: sing the line where it is, in a voice that is no longer that man's, or
keep his voice and miss the notes. The line has to be moved first, and by how much is a decision, not a guess.

Until 2.8 the pipeline read the range of the reference from its own pitch (the 5th to the 95th percentile, a
little wider), moved the melody by octaves, and squeezed what still stuck out towards the middle. Two things
were wrong with that:

* a reference is often a few seconds of **speech**. Nobody sings where they speak: the pitch of speech sits
  low in a voice and covers a few semitones, and a voice sings from about there to an octave and more above.
  A spoken reference therefore gave a range a fifth wide at the bottom of the voice, and every melody was
  pushed into it;
* squeezing changes the intervals. The result is another tune.

:func:`voice_range` says where a voice can sing, from what it is given. Told that the reference is spoken, it
takes the middle pitch of the speech, three semitones under it to sixteen over. Told that it is sung, it takes
where it was sung, never narrower than nineteen semitones, since a short clip shows a part of a voice.

:func:`plan_key` moves the melody by the interval that leaves the least of it outside that range, by whole
octaves when the result goes back on its accompaniment (the tune stays in the key of the band), by any number
of semitones for a vocal alone. What still lies outside is sung as written and reported; nothing is squeezed.

Whether a few seconds are speech or song cannot be read from them with any safety. On 206 real clips of both
(VocalSet's singers singing, and reading the words), the best sign in the pitch alone was wrong on one clip in
eight, and the best in the sound (how fast the spectral envelope moves) on one in twenty, with sung words
right where slow speech is. So :func:`plan_for_reference`, not told which it is, reads a reference as sung when
its pitch covers more than nine and a half semitones, or (2.9.7) when its voiced sound comes in long unbroken
runs, and any other as spoken, and says what the other reading would have done where it differs. That is a
guess: of VocalSet's fourteen spoken takes the spread alone reads three as sung, and sixteen of sixty-five
four-second cuts of them. Say which it is when you know.

2.9.7, after a real song came back an octave up (TRISTREAM.md 23.1). The voice shown was ten seconds of a man
singing on a few high notes (178 to 287 Hz, 8.3 semitones). The spread read it as speech; and read as sung, the
range a short clip shows ended above the lower third of the song's line, so an octave up left a little less of
it outside (a cost of 1.22 against 1.66) and was taken. Two things changed. A reference whose voiced frames lie
in long unbroken runs is sung whatever its spread (:func:`long_runs`): speech breaks its voicing at consonants
and pauses. And a move by whole octaves is made only when it clearly helps (:data:`CLEARLY`): a short clip shows
a part of a voice, and an octave is too much to give for a small gain against a range that is half a guess.
"""

from __future__ import annotations

import math

import torch

#: a spoken reference: semitones under and over the middle pitch of the speech that the voice can sing
SPOKEN_BELOW, SPOKEN_ABOVE = 3.0, 16.0
#: a sung reference: semitones added under its lowest and over its highest notes, and the least it spans
SUNG_BELOW, SUNG_ABOVE, SUNG_LEAST = 2.0, 4.0, 19.0
#: a reference whose pitch covers more semitones than this (5th to 95th percentile) is taken for sung
SUNG_SPREAD = 9.5
#: and so is one with at least LONG_SHARE of its voiced frames in unbroken runs of LONG_RUN seconds and more
#: (2.9.7): held notes and legato lines, where speech breaks off at every consonant and pause
LONG_RUN, LONG_SHARE = 0.5, 0.95
#: a move by whole octaves is made only when it clearly helps (2.9.7): what it leaves outside the voice's range
#: (the cost of :func:`outside`) is at most this share of what lies outside where the melody is, and no more than
#: half of the melody ends above the range
CLEARLY = 0.5
KINDS = ("spoken", "sung")


def _midi(hz: torch.Tensor) -> torch.Tensor:
    return 69.0 + 12.0 * torch.log2(hz.float().clamp(min=1.0) / 440.0)


def _hz(midi: float) -> float:
    return 440.0 * 2.0 ** ((midi - 69.0) / 12.0)


def voice_range(f0_hz: torch.Tensor, kind: str = "sung") -> dict:
    """
    Where the voice of a reference can sing, from the reference's pitch ``f0_hz (T,)`` and what the reference
    is (``kind``: ``"spoken"`` or ``"sung"``): ``low`` and ``high`` in Hz, the ``middle`` pitch of the
    reference, and whether anything was ``known`` (a reference with no voiced frames gives a wide default).
    """
    if kind not in KINDS:
        raise ValueError(f"the kind of a reference is one of {KINDS}, not {kind!r}")
    f0 = f0_hz.flatten().float().cpu()
    voiced = f0[f0 > 0]
    if voiced.numel() < 5:
        return {"low": 98.0, "high": 523.0, "middle": 220.0, "kind": kind, "known": False}
    midi = _midi(voiced)
    middle = float(midi.median())
    if kind == "spoken":
        low, high = middle - SPOKEN_BELOW, middle + SPOKEN_ABOVE
    else:
        low, high = float(midi.quantile(0.05)) - SUNG_BELOW, float(midi.quantile(0.95)) + SUNG_ABOVE
        if high - low < SUNG_LEAST:  # a short clip shows a part of the voice: open it around where it sang
            spare = SUNG_LEAST - (high - low)
            low, high = low - 0.4 * spare, high + 0.6 * spare
    return {"low": _hz(low), "high": _hz(high), "middle": _hz(middle), "kind": kind, "known": True}


def long_runs(f0_hz: torch.Tensor, frame_rate: float = 25.0, seconds: float = LONG_RUN) -> float:
    """The share of a pitch track's voiced frames that lie in unbroken voiced runs of ``seconds`` and more: near 1
    for held notes and a legato line, lower for speech, whose voicing stops at consonants and pauses. 0 when
    nothing is voiced."""
    voiced = (f0_hz.flatten() > 0).tolist()
    need, total, long, start = seconds * frame_rate, 0, 0, None
    for i, on in enumerate([*voiced, False]):
        if on and start is None:
            start = i
        elif not on and start is not None:
            total += i - start
            long += i - start if i - start >= need else 0
            start = None
    return long / total if total else 0.0


def outside(melody_hz: torch.Tensor, voice: dict, semitones: float = 0.0) -> dict:
    """How much of a melody lies outside a voice's range after it is moved by ``semitones``: the share of its
    voiced frames ``above`` and ``below``, how far the furthest note is out on each side (in semitones), and
    the mean distance outside over all voiced frames (``cost``; a note under the range counts three times,
    since a voice under its range has no sound at all, and over it still has a thin one)."""
    f0 = melody_hz.flatten().float().cpu()
    voiced = f0[f0 > 0]
    if voiced.numel() == 0:
        return {"above": 0.0, "below": 0.0, "top": 0.0, "bottom": 0.0, "cost": 0.0}
    midi = _midi(voiced) + semitones
    low, high = float(_midi(torch.tensor(voice["low"]))), float(_midi(torch.tensor(voice["high"])))
    over, under = (midi - high).clamp(min=0), (low - midi).clamp(min=0)
    return {
        "above": float((over > 0).float().mean()),
        "below": float((under > 0).float().mean()),
        "top": float(over.max()),
        "bottom": float(under.max()),
        "cost": float((over + 3.0 * under).mean()),
    }


def plan_key(melody_hz: torch.Tensor, voice: dict, mode: str | int | float = "octave", reach: int = 24) -> dict:
    """
    The interval to move a melody by, for a voice. ``mode``:

    * ``"octave"``: whole octaves only. The tune stays in its key, so it can go back on its accompaniment;
    * ``"free"``: any number of semitones. For a vocal alone, or when the accompaniment is moved with it;
    * a number: that many semitones, as asked;
    * ``"none"``: nothing is moved.

    Of the intervals allowed, the one that leaves the least of the melody outside the voice's range is taken,
    and of two that leave the same, the smaller. By whole octaves the melody is moved only when that clearly
    helps (:data:`CLEARLY`); else it stays, and the report says what the octave would have done. Returns
    ``semitones``, what lay outside ``before`` and ``after`` (see :func:`outside`), and ``how``: a sentence for
    the report.
    """
    before = outside(melody_hz, voice)
    held_back = None
    number = isinstance(mode, (int, float)) and not isinstance(mode, bool)
    if not (math.isfinite(mode) and abs(mode) <= 48 if number else mode in ("octave", "free", "none")):
        raise ValueError(f"key: {mode!r} is not 'octave', 'free', 'none' or a number of semitones from -48 to 48")
    if number:
        semitones = float(mode)
    elif mode == "none" or not voice.get("known", True) or not bool((melody_hz > 0).any()):
        semitones = 0.0
    else:
        if mode not in ("octave", "free"):
            raise ValueError(f"key: {mode!r} is not 'octave', 'free', 'none' or a number of semitones")
        steps = range(-reach, reach + 1, 12 if mode == "octave" else 1)
        semitones = float(min(steps, key=lambda s: (round(outside(melody_hz, voice, s)["cost"], 3) + 0.01 * abs(s))))
        if mode == "octave" and semitones:
            there = outside(melody_hz, voice, semitones)
            if there["cost"] > CLEARLY * before["cost"] or there["above"] > 0.5:
                held_back, semitones = (semitones, there), 0.0
    after = outside(melody_hz, voice, semitones)
    kind = {"spoken": "a spoken reference", "sung": "a sung reference"}.get(voice.get("kind"), "its reference")
    where = f"{voice['low']:.0f} to {voice['high']:.0f} Hz"
    if held_back is not None:
        octave, there = held_back
        left, now = there["above"] + there["below"], before["above"] + before["below"]
        how = (f"the melody stays where it is: {octave:+g} semitones would leave {left:.0%} of it outside the voice's "
               f"range against {now:.0%} now, which is not clearly better (the voice, read from {kind}, sings "
               f"{where}; a number of semitones as the key moves it all the same)")  # fmt: skip
    elif semitones == 0:
        how = f"the melody stays where it is (the voice, read from {kind}, sings {where})"
    else:
        how = f"the melody is moved {semitones:+g} semitones for the voice (read from {kind}, it sings {where})"
    if after["above"] > 0.02 or after["below"] > 0.02:
        how += (f"; {after['above']:.0%} of it is still above that range (by up to {after['top']:.0f} semitones) "
                f"and {after['below']:.0%} below (by up to {after['bottom']:.0f})")  # fmt: skip
    return {"semitones": semitones, "before": before, "after": after, "how": how, "mode": mode}


def plan_for_reference(
    melody_hz: torch.Tensor, reference_hz: torch.Tensor, mode: str | int | float = "octave", kind: str = "auto",
    frame_rate: float = 25.0,
) -> dict:
    """
    :func:`plan_key` for a reference whose pitch is ``reference_hz (T,)``. ``kind`` says what the reference is:
    ``"spoken"``, ``"sung"``, or ``"auto"`` when that is not known. The plan carries the ``voice`` it was made
    for.

    Not known, a reference is read as sung when its pitch covers more than :data:`SUNG_SPREAD` semitones or its
    voiced frames (``frame_rate`` of them a second) lie in long unbroken runs (:func:`long_runs`), and as spoken
    otherwise, and when the other reading would have moved the melody differently the report says so.
    Speech and song cannot be told apart safely from the pitch (held notes and its spread were both tried: VocalSet's
    singers read their words on nearly one note), so this is a guess, and it was chosen by counting. On 85 real
    references (14 spoken, 71 sung) and four melodies, two of women and two of men, moved by whole octaves, the
    plan was the one made when the kind is told for 49 of 56 spoken and 269 of 284 sung. The rule this replaced
    planned both readings and took the smaller move: 35 of 56 and 279 of 284. It left a man's melody where it
    was for a woman who was heard speaking, under her voice; and a voice shown by a few seconds of speech is
    the use this was built for.
    """
    guessed = False
    if kind == "auto":
        voiced = reference_hz.flatten().float().cpu()
        voiced = _midi(voiced[voiced > 0])
        spread = float(voiced.quantile(0.95) - voiced.quantile(0.05)) if voiced.numel() >= 5 else 0.0
        runs = long_runs(reference_hz, frame_rate)
        kind, guessed = ("sung" if spread > SUNG_SPREAD or runs >= LONG_SHARE else "spoken"), True
    voice = voice_range(reference_hz, kind)
    plan = {**plan_key(melody_hz, voice, mode), "voice": voice}
    if guessed and voice["known"]:
        other = "spoken" if kind == "sung" else "sung"
        else_ = plan_key(melody_hz, voice_range(reference_hz, other), mode)["semitones"]
        if else_ != plan["semitones"]:
            plan["how"] += (f". It was not said whether the reference is spoken or sung. Its pitch covers "
                            f"{spread:.0f} semitones and {runs:.0%} of its voiced sound is in long unbroken runs, "
                            f"so it was read as {kind}; read as {other} the melody would have moved {else_:+g} "
                            "semitones")  # fmt: skip
    return plan


def moved(f0_hz: torch.Tensor, semitones: float) -> torch.Tensor:
    """A pitch track moved by ``semitones``; its unvoiced frames stay 0."""
    if not semitones:
        return f0_hz
    return torch.where(f0_hz > 0, f0_hz * 2.0 ** (semitones / 12.0), f0_hz)


# --------------------------------------------------------------------------- the accompaniment --
def stretch(wave: torch.Tensor, rate: float, n_fft: int = 2048, hop: int = 512) -> torch.Tensor:
    """``wave (..., N)`` played ``rate`` times as fast at the same pitch (a phase vocoder that keeps the phase
    of each peak's neighbours tied to the peak, which keeps drums from smearing as much as a plain one does)."""
    if abs(rate - 1.0) < 1e-6:
        return wave
    shape = wave.shape
    # frames that reach past the end: without them the frames fall short of the length asked for, and istft
    # either refuses (a window sum of zero) or divides the last samples by a window sum that is nearly zero
    flat = torch.nn.functional.pad(wave.reshape(-1, shape[-1]).float(), (0, n_fft))
    window = torch.hann_window(n_fft, device=wave.device)
    spec = torch.stft(flat, n_fft, hop, window=window, return_complex=True)          # (C, F, T)
    frames = spec.shape[-1]
    at = torch.arange(0, frames - 1, rate, device=wave.device)
    left = at.floor().long()
    part = (at - left)[None, None]
    magnitude = spec.abs()
    level = (1 - part) * magnitude[..., left] + part * magnitude[..., left + 1]
    phase = torch.angle(spec)
    advance = 2 * math.pi * hop * torch.arange(spec.shape[1], device=wave.device)[None, :, None] / n_fft
    turned = phase[..., left + 1] - phase[..., left] - advance
    turned = turned - 2 * math.pi * torch.round(turned / (2 * math.pi)) + advance    # the true advance per hop
    total = torch.cat([phase[..., :1], turned[..., :-1]], dim=-1).cumsum(-1)
    # tie every bin to the nearest peak of its frame, so the bins of one partial move together
    peak = (level >= torch.roll(level, 1, 1)) & (level >= torch.roll(level, -1, 1))
    index = torch.arange(level.shape[1], device=wave.device)[None, :, None].expand_as(level)
    up = torch.where(peak, index, torch.full_like(index, -1)).cummax(1).values
    down = torch.where(peak, index, torch.full_like(index, level.shape[1])).flip(1).cummin(1).values.flip(1)
    near = torch.where((index - up <= down - index) & (up >= 0) | (down >= level.shape[1]), up, down)
    near = near.clamp(0, level.shape[1] - 1)
    source = phase[..., left]
    locked = total.gather(1, near) + source - source.gather(1, near)
    out = torch.istft(torch.polar(level, locked), n_fft, hop, window=window, length=int(round(shape[-1] / rate)))
    return out.reshape(*shape[:-1], out.shape[-1])


def transpose(wave: torch.Tensor, semitones: float, sample_rate: int) -> torch.Tensor:
    """``wave (..., N)`` moved by ``semitones`` at the same length: stretched in time, then played faster or
    slower. For an accompaniment that has to follow a melody moved by something other than octaves. A phase
    vocoder softens attacks; the report of the pipeline says when it was used."""
    if not semitones:
        return wave
    from ..audio.teacher import sinc_resample

    ratio = 2.0 ** (semitones / 12.0)
    slow = stretch(wave, 1.0 / ratio)
    step = 1000
    out = sinc_resample(slow, int(round(step * ratio)), step)
    length = wave.shape[-1]
    if out.shape[-1] >= length:
        return out[..., :length]
    return torch.nn.functional.pad(out, (0, length - out.shape[-1]))


__all__ = ["KINDS", "moved", "outside", "plan_for_reference", "plan_key", "stretch", "transpose",
           "voice_range"]
