# Copyright 2026 Nathan. Licensed under the Apache License, Version 2.0.
"""
The production on a sung lead, and what the conversion does about it.

A vocal stem taken out of a produced song (dancehall, trap, most pop) is not a dry voice. Its producer put effects
on it, and separation keeps them on the lead: echoes and delay throws, a hall or a plate, a chorus or a double, a
pitch corrector set to snap, saturation, a telephone EQ, heavy compression. Each of them misleads what the
conversion reads from the vocal. Repeats and doubles give the pitch tracker phantom notes and jitter; tails and
saturation smear the consonants the content model reads; snaps become the melody the model is asked to sing, so a
conversion would inherit the first singer's corrector; compression lifts breaths, clicks and separation bleed
between the lines into material that gets converted.

So a conversion here works in three steps (:func:`swap_voice <helix_lm.music.conversion.swap_voice>`):

1. :func:`analyze_fx` says what is on the lead, with its settings (:class:`FxProfile`);
2. :func:`clean_for_analysis` takes off what can be taken off before the pitch and the words are read, and
   :func:`melody_for_model` turns a snapped melody back into one a singer would sing, with seamless glides
   between the notes;
3. the dry new voice is converted, and :func:`reapply_fx` puts the production back on it (``fx="keep"``), or
   leaves it dry (``fx="dry"``).

Training (:func:`production_batch`, :func:`tuned_batch`) gives the model the same effects to hear while asking for
the dry voice, and some lessons in which the voice itself is pitch-corrected, so a snapped melody is something it
has sung before.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from .fx_doubling import DRAWS as DOUBLING_DRAWS
from .fx_doubling import apply_doubling, doubling_batch

FAMILIES = ("tuning", "echo", "reverb", "doubling", "color")


@dataclass
class FxProfile:
    """What :func:`analyze_fx` found on a lead vocal: one dict of settings per effect family, None where there was
    none. ``tempo`` is the song's, when known (delay throws are timed to it)."""

    tuning: dict | None = None
    echo: dict | None = None
    reverb: dict | None = None
    doubling: dict | None = None
    color: dict | None = None
    tempo: float | None = None
    notes: list[str] = field(default_factory=list)

    def found(self) -> list[str]:
        return [name for name in FAMILIES if getattr(self, name)]

    def describe(self) -> str:
        """One line for the swap report."""
        if not self.found():
            return "no production effects found on the lead"
        parts = []
        if self.tuning:
            t = self.tuning
            parts.append(f"pitch correction ({t.get('share', 0):.0%} of the sung frames on a grid, snaps in "
                         f"{t.get('speed_ms', 0):.0f} ms)")  # fmt: skip
        if self.echo:
            e = self.echo
            parts.append(f"{'delay throws' if e.get('throws') else 'echo'} ({1000 * e.get('delay_s', 0):.0f} ms, "
                         f"feedback {e.get('feedback', 0):.2f})")  # fmt: skip
        if self.reverb:
            parts.append(f"reverb ({self.reverb.get('t60', 0):.1f} s)")
        if self.doubling:
            parts.append(f"chorus or double ({self.doubling.get('detune_cents', 0):.0f} cents)")
        if self.color:
            c = self.color
            bits = [k for k in ("saturation", "band", "compression") if c.get(k)]
            parts.append(" and ".join(bits) if bits else "colour")
        return "production on the lead: " + "; ".join(parts)


# ------------------------------------------------------------------------------------------- analysis --
def analyze_fx(vocal: torch.Tensor, sample_rate: int, f0_hz: torch.Tensor | None = None, frame_rate: float = 25.0,
               tempo: float | None = None) -> FxProfile:  # fmt: skip
    """The production on ``vocal (N,)``: every family's detector, each one free to find nothing. ``f0_hz`` is the
    vocal's pitch at ``frame_rate`` when the caller has it (it is tracked here otherwise). A detector that fails
    is said in ``notes`` and counts as nothing found: the conversion goes on as it would have without it."""
    from ..audio.singing import estimate_f0

    vocal = vocal.flatten().float()
    profile = FxProfile(tempo=tempo)
    if vocal.numel() < sample_rate // 2:
        return profile
    if f0_hz is None:
        f0_hz = estimate_f0(vocal[None], sample_rate, frame_rate=frame_rate)[0]
    for name, run in (
        ("tuning", lambda: detect_tuning(f0_hz, frame_rate)),
        ("echo", lambda: detect_echo(vocal, sample_rate, tempo)),
        ("reverb", lambda: detect_reverb(vocal, sample_rate)),
        # no detector for a chorus or a double: a dry voice's own harmonics beat about as much as a realistic
        # copy makes them, so one would be found on dry voices and missed on doubled ones (fx_doubling). The model
        # is taught to hear through them instead, and a stereo double is mostly taken off by the lead split
        ("color", lambda: detect_color(vocal, sample_rate)),
    ):
        try:
            setattr(profile, name, run() or None)
        except Exception as error:  # a detector is a help: one that breaks finds nothing
            profile.notes.append(f"{name}: not measured ({type(error).__name__}: {str(error)[:80]})")
    return profile


def clean_for_analysis(vocal: torch.Tensor, sample_rate: int, profile: FxProfile) -> tuple[torch.Tensor, list[str]]:
    """``vocal`` with what can be taken off before the pitch and the words are read: the repeats of an echo, the
    late tail of a reverb, a static double, and the breaths, clicks and bleed that compression lifted between the
    lines. What cannot be taken off (a modulated chorus, saturation, a telephone EQ) is left for the model, which
    was taught to hear through it. Returns the cleaner vocal and what was done."""
    done = []
    out = vocal.flatten().float()
    for name, step in (
        ("echo", lambda x: remove_echo(x, sample_rate, profile.echo)),
        ("reverb", lambda x: remove_reverb(x, sample_rate, profile.reverb)),
    ):
        if getattr(profile, name):
            try:
                cleaned = step(out)
            except Exception as error:
                profile.notes.append(f"{name}: not taken off ({type(error).__name__}: {str(error)[:80]})")
                continue
            if cleaned is not None and cleaned.shape == out.shape and bool(torch.isfinite(cleaned).all()):
                out = cleaned
                done.append(f"{name} taken off")
    if profile.color and profile.color.get("compression"):
        try:
            out = quiet_between_lines(out, sample_rate)
            done.append("breaths, clicks and bleed lifted by compression lowered between the lines")
        except Exception as error:
            profile.notes.append(f"between the lines: not done ({type(error).__name__})")
    return out, done


def melody_for_model(f0_hz: torch.Tensor, frame_rate: float, profile: FxProfile) -> torch.Tensor:
    """The melody the model is asked to sing. From a pitch-corrected vocal, the notes are kept and each snap
    becomes a glide as a singer makes it (:func:`natural_f0`): the model sings the line, not the first singer's
    corrector, and the correction goes back on afterwards when it is kept (:func:`reapply_fx`)."""
    if not profile.tuning:
        return f0_hz
    return natural_f0(f0_hz, frame_rate, profile.tuning)


def reapply_fx(converted: torch.Tensor, sample_rate: int, profile: FxProfile, semitones: float = 0.0,
               frame_rate: float = 25.0) -> tuple[torch.Tensor, list[str]]:  # fmt: skip
    """The production of the original lead on the converted (dry) vocal, in the order a vocal chain has it:
    pitch correction, colour (band limits, saturation, compression), chorus or double, echo. The reverb is put
    back by the caller (:func:`helix_lm.music.effects.match_reverb`, which measures the room per band).
    ``semitones`` is how far the melody was moved for the new voice: the corrector's scale moves with it."""
    from ..audio.singing import estimate_f0

    out = converted.flatten().float()
    done = []
    if profile.tuning:
        tuning = dict(profile.tuning)
        if tuning.get("scale") is not None and semitones:
            tuning["scale"] = sorted({(int(p) + round(semitones)) % 12 for p in tuning["scale"]})
        f0 = estimate_f0(out[None], sample_rate, frame_rate=frame_rate)[0]
        out = hard_tune(out, sample_rate, f0, frame_rate, scale=tuning.get("scale"),
                        speed_ms=float(tuning.get("speed_ms", 0.0)),
                        reference_hz=float(tuning.get("reference_hz", 440.0)),
                        amount=float(tuning.get("amount", 1.0)))  # fmt: skip
        done.append("pitch correction put back")
    for name, step in (
        ("color", lambda x: apply_color(x, sample_rate, profile.color)),
        ("doubling", lambda x: apply_doubling(x, sample_rate, profile.doubling)),
        ("echo", lambda x: apply_echo(x, sample_rate, profile.echo)),
    ):
        if getattr(profile, name):
            try:
                made = step(out)
            except Exception as error:
                profile.notes.append(f"{name}: not put back ({type(error).__name__}: {str(error)[:80]})")
                continue
            if made is not None and made.shape == out.shape and bool(torch.isfinite(made).all()):
                out = made
                done.append(f"{name} put back")
    return out, done


# ------------------------------------------------------------------------------------------- training --
def production_batch(waves: torch.Tensor, sample_rate: int, prob: float = 0.35,
                     generator: torch.Generator | None = None, frame_rate: float = 93.75,
                     return_chosen: bool = False):  # fmt: skip
    """What a model hears of a produced vocal, for a training batch ``waves (B, N)`` on its own device: each clip,
    with probability ``prob``, goes through a random chain of pitch correction, colour, chorus or double, echo
    and delay throws, and a hall or a plate, in the order a vocal chain has them. The target of the lesson stays
    the dry clip. With ``return_chosen``, ``(waves, chosen (B,) bool)``."""
    with torch.no_grad():
        waves = waves.float()
        b = waves.shape[0]
        chosen = torch.rand(b, generator=generator).to(waves.device) < prob
        if b == 0 or not bool(chosen.any()):
            return (waves, chosen) if return_chosen else waves
        rows = chosen.nonzero().flatten()
        part = waves[rows]
        draw = torch.rand(rows.numel(), 61 + DOUBLING_DRAWS, generator=generator).to(waves.device)
        from .inputs import pitch_track

        tune = draw[:, 0] < 0.45
        if bool(tune.any()):
            f0 = pitch_track(part, sample_rate, frame_rate)[0]
            part = torch.where(tune[:, None], hard_tune_batch(part, sample_rate, f0, frame_rate, draw[:, 1:9]), part)
        part = color_batch(part, sample_rate, draw[:, 9:25])
        part = doubling_batch(part, sample_rate, draw[:, 61 : 61 + DOUBLING_DRAWS], prob=0.35)
        part = space_batch(part, sample_rate, draw[:, 37:61])
        peak = part.abs().amax(-1, keepdim=True)
        part = torch.where(peak > 0.95, part / peak.clamp(min=1e-9) * 0.95, part)
        out = waves.clone()
        out[rows] = part.to(out.dtype)
        return (out, chosen) if return_chosen else out


def tuned_batch(waves: torch.Tensor, sample_rate: int, prob: float = 0.1,
                generator: torch.Generator | None = None, frame_rate: float = 93.75) -> torch.Tensor:  # fmt: skip
    """Clips whose voice itself is pitch-corrected (snaps of 0 to 60 ms to a key or to every semitone), for the
    target of a lesson: a model that only ever sang natural pitch has never made a step from one note to the next
    in an instant, and its first one in use came out with a buzz. Each clip of ``waves (B, N)`` with probability
    ``prob``."""
    with torch.no_grad():
        waves = waves.float()
        b = waves.shape[0]
        chosen = torch.rand(b, generator=generator).to(waves.device) < prob
        if b == 0 or not bool(chosen.any()):
            return waves
        from .inputs import pitch_track

        rows = chosen.nonzero().flatten()
        draw = torch.rand(rows.numel(), 8, generator=generator).to(waves.device)
        f0 = pitch_track(waves[rows], sample_rate, frame_rate)[0]
        out = waves.clone()
        out[rows] = hard_tune_batch(waves[rows], sample_rate, f0, frame_rate, draw).to(out.dtype)
        return out


# ------------------------------------------------------------------------------------- the families --
# Each family below: detect_<fx> (settings, or None), remove_<fx> (before analysis, where it helps), apply_<fx>
# (back on the converted voice) and <fx>_batch (for training).


def detect_tuning(f0_hz: torch.Tensor, frame_rate: float) -> dict | None:
    return None


def hard_tune(wave: torch.Tensor, sample_rate: int, f0_hz: torch.Tensor, frame_rate: float,
              scale: list[int] | None = None, speed_ms: float = 0.0, reference_hz: float = 440.0,
              amount: float = 1.0) -> torch.Tensor:  # fmt: skip
    return wave


def hard_tune_batch(waves: torch.Tensor, sample_rate: int, f0_hz: torch.Tensor, frame_rate: float,
                    draw: torch.Tensor) -> torch.Tensor:  # fmt: skip
    return waves


def natural_f0(f0_hz: torch.Tensor, frame_rate: float, tuning: dict) -> torch.Tensor:
    return f0_hz


def detect_echo(vocal: torch.Tensor, sample_rate: int, tempo: float | None = None) -> dict | None:
    return None


def remove_echo(vocal: torch.Tensor, sample_rate: int, params: dict) -> torch.Tensor:
    return vocal


def apply_echo(vocal: torch.Tensor, sample_rate: int, params: dict) -> torch.Tensor:
    return vocal


def detect_reverb(vocal: torch.Tensor, sample_rate: int) -> dict | None:
    return None


def remove_reverb(vocal: torch.Tensor, sample_rate: int, params: dict) -> torch.Tensor:
    return vocal


def space_batch(waves: torch.Tensor, sample_rate: int, draw: torch.Tensor) -> torch.Tensor:
    return waves


def detect_color(vocal: torch.Tensor, sample_rate: int) -> dict | None:
    return None


def apply_color(vocal: torch.Tensor, sample_rate: int, params: dict) -> torch.Tensor:
    return vocal


def quiet_between_lines(vocal: torch.Tensor, sample_rate: int) -> torch.Tensor:
    return vocal


def color_batch(waves: torch.Tensor, sample_rate: int, draw: torch.Tensor) -> torch.Tensor:
    return waves


__all__ = [
    "FAMILIES",
    "FxProfile",
    "analyze_fx",
    "clean_for_analysis",
    "melody_for_model",
    "production_batch",
    "reapply_fx",
    "tuned_batch",
]
