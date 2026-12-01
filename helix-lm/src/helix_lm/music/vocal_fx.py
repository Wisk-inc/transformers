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

import math
from dataclasses import dataclass, field

import torch

from .analysis import scale_pitch_classes
from .fx_color import COLOR_DRAWS, apply_color, color_batch, quiet_between_lines, restore_fundamental
from .fx_color import detect_color as measure_color
from .fx_doubling import DRAWS as DOUBLING_DRAWS
from .fx_doubling import apply_doubling, doubling_batch
from .fx_space import (
    SPACE_DRAWS,
    apply_echo,
    apply_reverb,
    detect_echo,
    detect_reverb,
    remove_echo,
    remove_reverb,
    space_batch,
)
from .fx_tuning import clean_snaps, detect_tuning, hard_tune, hard_tune_batch, natural_f0

FAMILIES = ("tuning", "echo", "reverb", "doubling", "color")
#: the frame rate snaps are read at: at 25 frames a second a 0 ms snap reads as 30 ms and a third fewer
#: hard-tuned vocals are found (53 % against 73 % on hard-tuned VocalSet takes)
DETECT_RATE = 93.75
#: a reverb shorter than this is a room, not a produced plate or hall: :func:`helix_lm.music.effects.match_reverb`
#: measures and puts back rooms as it did before 2.9
LONG_REVERB = 0.8
#: the most a produced reverb sits under the voice (dB): the training draws 0 to 12
MOST_DRR = 12.0
#: the band limits a lead is given at the most (Hz): no low-pass under, no high-pass over
LOWEST_LOW_PASS = 2000.0
HIGHEST_HIGH_PASS = 1200.0
#: the colour flags that count as found (:func:`helix_lm.music.fx_color.detect_color` measures every vocal)
COLOR_FLAGS = ("saturated", "high_pass", "low_pass", "compressed", "floor_lifted")
#: how many columns of a draw each family reads in :func:`production_batch`, and where they start
TUNE_DRAWS = 6
_COLOR = 1 + TUNE_DRAWS
_SPACE = _COLOR + COLOR_DRAWS
_DOUBLE = _SPACE + SPACE_DRAWS
PRODUCTION_DRAWS = _DOUBLE + DOUBLING_DRAWS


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
            key = t.get("key")
            where = f"to {NOTE_NAMES[key[0]]} {key[1]}" if key else "to every semitone"
            parts.append(f"pitch correction {where} ({t.get('on_grid', 0):.0%} of the sung frames held on its "
                         f"notes, steps in {t.get('snap_ms', 0):.0f} ms)")  # fmt: skip
        if self.echo:
            e = self.echo
            kind = {"throw": "delay throws", "slapback": "a slapback"}.get(e.get("kind", ""), "a delay")
            note = f", a {e['note']} note" if e.get("note") else ""
            parts.append(f"{kind} ({e.get('delay_ms', 0):.0f} ms{note}, feedback {e.get('feedback', 0):.2f})")
        if self.reverb:
            parts.append(f"a long reverb ({self.reverb.get('t60', 0):.1f} s)")
        if self.doubling:
            parts.append("a chorus or a double")
        if self.color:
            c = self.color
            bits = []
            if c.get("saturated"):
                bits.append(f"saturation (about {c.get('drive_db', 0):.0f} dB of drive)")
            if c.get("telephone"):
                bits.append("a telephone band")
            elif c.get("low_pass") or c.get("high_pass"):
                bits.append("a band limit")
            if c.get("compressed") or c.get("floor_lifted"):
                bits.append("heavy compression")
            parts.append(" and ".join(bits) if bits else "colour")
        return "production on the lead: " + "; ".join(parts)


NOTE_NAMES = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")


def retune_speed(snap_ms: float, frame_rate: float) -> float:
    """The retune speed (ms, as a corrector is set) whose steps read as ``snap_ms`` to a tracker at ``frame_rate``
    (:func:`helix_lm.music.fx_tuning.tuning_evidence`: the first quartile of the steps' 10-90 % times). The
    tracker's window smears a step: on hard-tuned VocalSet takes at 93.75 frames a second, speeds of 0, 10, 25,
    50 and 100 ms read as 9, 12, 19, 30 and 50 ms (medians of 15 takes); a 0 ms corrector under a 2 s plate, with
    compression and drive, as 16 ms. At 25 frames a second a 0 ms step reads as about 25 ms."""
    floor = 9.0 if frame_rate >= 50 else 25.0
    if not math.isfinite(snap_ms):
        return 0.0
    return float(min(100.0, max(0.0, 2.45 * (snap_ms - floor))))


# ------------------------------------------------------------------------------------------- analysis --
def _on_cpu(x: torch.Tensor) -> torch.Tensor:
    return x.detach().flatten().float().cpu()


def analyze_fx(vocal: torch.Tensor, sample_rate: int, f0_hz: torch.Tensor | None = None,
               frame_rate: float = DETECT_RATE, tempo: float | None = None) -> FxProfile:  # fmt: skip
    """The production on ``vocal (N,)``: every family's detector, each one free to find nothing. ``f0_hz`` is the
    vocal's pitch at ``frame_rate`` when the caller has it at 50 frames a second or more (it is tracked here at
    :data:`DETECT_RATE` otherwise). The corrector is looked for first: on a hard-tuned voice an echo has to be
    louder to count (:func:`helix_lm.music.fx_space.detect_echo`, ``held``), and when an echo or a reverb hid the
    corrector it is looked for again with them taken off. A reverb under :data:`LONG_REVERB`, or more than
    :data:`MOST_DRR` under the voice, is a room, left to :func:`helix_lm.music.effects.match_reverb` as before. A
    detector that fails is said in ``notes`` and counts as nothing found: the conversion goes on as it would have
    without it. Runs on the CPU."""
    from .inputs import pitch_track

    vocal = _on_cpu(vocal)
    profile = FxProfile(tempo=tempo)
    if vocal.numel() < sample_rate // 2 or float(vocal.abs().max()) <= 0:
        return profile
    if f0_hz is None or frame_rate < 50:
        f0_hz, frame_rate = pitch_track(vocal[None], sample_rate, DETECT_RATE)[0][0], DETECT_RATE
    f0_hz = _on_cpu(f0_hz)

    def tuning(pitch=f0_hz, rate=frame_rate):
        found = detect_tuning(pitch, rate)
        if found:
            found["speed_ms"] = retune_speed(found["snap_ms"], rate)
        return found

    def reverb():
        # a produced plate or hall: long, and 0 to 12 dB under the voice. 4 of 120 dry takes read 1 to 1.9 s,
        # all 13 to 35 dB under it
        found = detect_reverb(vocal, sample_rate)
        drr = float(found.get("drr_db", float("nan"))) if found else float("nan")
        return found if found and found["t60"] >= LONG_REVERB and math.isfinite(drr) and drr <= MOST_DRR else None

    def color():
        found = plausible_color(measure_color(vocal, sample_rate))
        return found if any(found.get(k) for k in COLOR_FLAGS) else None

    def measure(name, run):
        try:
            setattr(profile, name, run() or None)
        except Exception as error:  # a detector is a help: one that breaks finds nothing
            profile.notes.append(f"{name}: not measured ({type(error).__name__}: {str(error)[:80]})")

    measure("tuning", tuning)
    # a hard-tuned voice holds every note at one pitch, and its notes' own cepstral peaks read as faint echoes
    measure("echo", lambda: detect_echo(vocal, sample_rate, tempo, held=bool(profile.tuning)))
    measure("reverb", reverb)
    # no detector for a chorus or a double: a dry voice's own harmonics beat about as much as a realistic copy
    # makes them, so one would be found on dry voices and missed on doubled ones (fx_doubling). The model is
    # taught to hear through them instead, and a stereo double is mostly taken off by the lead split
    measure("color", color)
    if not profile.tuning and (profile.echo or profile.reverb):
        # the repeats and the tail blur the held notes: the corrector is looked for again without them
        def again():
            cleaner, _ = clean_for_analysis(vocal, sample_rate, FxProfile(echo=profile.echo, reverb=profile.reverb))
            return tuning(_on_cpu(pitch_track(cleaner[None], sample_rate, DETECT_RATE)[0][0]), DETECT_RATE)

        measure("tuning", again)
    return profile


def clean_for_analysis(vocal: torch.Tensor, sample_rate: int, profile: FxProfile) -> tuple[torch.Tensor, list[str]]:
    """``vocal`` with what can be taken off before the pitch and the words are read: the repeats of an echo, the
    late tail of a reverb, and the breaths, clicks and bleed that compression lifted between the lines. What
    cannot be taken off (a chorus, saturation, a telephone EQ) is left for the model, which was taught to hear
    through it. Returns the cleaner vocal (on the device it came on) and what was done."""
    done = []
    out = _on_cpu(vocal)
    for name, step, said in (
        ("echo", lambda x: remove_echo(x, sample_rate, profile.echo), "the echo's repeats taken off"),
        ("reverb", lambda x: remove_reverb(x, sample_rate, profile.reverb), "the reverb's late tail lowered"),
    ):
        if getattr(profile, name):
            try:
                cleaned = step(out)
            except Exception as error:
                profile.notes.append(f"{name}: not taken off ({type(error).__name__}: {str(error)[:80]})")
                continue
            if cleaned is not None and cleaned.shape == out.shape and bool(torch.isfinite(cleaned).all()):
                out = cleaned
                done.append(said)
    color = profile.color or {}
    if color.get("compressed") or color.get("floor_lifted"):
        try:
            out = quiet_between_lines(out, sample_rate)
            done.append("breaths, clicks and bleed lifted by compression lowered between the lines")
        except Exception as error:
            profile.notes.append(f"between the lines: not done ({type(error).__name__})")
    return out.to(vocal.device), done


def for_the_tracker(vocal: torch.Tensor, sample_rate: int, profile: FxProfile) -> torch.Tensor:
    """What the pitch tracker reads: ``vocal`` itself, or, when a telephone high-pass took the voice's fundamental
    away, the vocal with a fundamental made from its own harmonics added back
    (:func:`helix_lm.music.fx_color.restore_fundamental`). Only for the tracker: the words and the sound are
    read from the vocal as it is."""
    color = profile.color or {}
    if not color.get("high_pass") or float(color.get("low_hz") or 0.0) <= 0:
        return vocal
    try:
        restored = restore_fundamental(_on_cpu(vocal), sample_rate, float(color["low_hz"]))
    except Exception as error:
        profile.notes.append(f"fundamental: not restored for the tracker ({type(error).__name__})")
        return vocal
    return restored.to(vocal.device) if bool(torch.isfinite(restored).all()) else vocal


def melody_for_model(f0_hz: torch.Tensor, frame_rate: float, profile: FxProfile) -> torch.Tensor:
    """The melody the model is asked to sing. From a pitch-corrected vocal the tracker's jitter is taken off the
    held notes first (:func:`clean_snaps`), then the notes are kept and each snap becomes a glide as a singer makes
    it (:func:`natural_f0`): the model sings the line, not the first singer's corrector, and the correction goes
    back on afterwards when it is kept (:func:`reapply_fx`)."""
    if not profile.tuning:
        return f0_hz
    return natural_f0(clean_snaps(f0_hz, frame_rate, profile.tuning), frame_rate, profile.tuning)


def reapply_fx(converted: torch.Tensor, sample_rate: int, profile: FxProfile, semitones: float = 0.0,
               frame_rate: float = DETECT_RATE, only: tuple[str, ...] | None = None
               ) -> tuple[torch.Tensor, list[str]]:  # fmt: skip
    """The production of the original lead on the converted (dry) vocal, in the order a vocal chain has it: pitch
    correction, colour (compression, saturation, band limits), chorus or double, echo, a long reverb. Returns the
    vocal (on the device it came on) and the families put back; a room shorter than :data:`LONG_REVERB` is left to
    the caller (:func:`helix_lm.music.effects.match_reverb`). ``semitones`` is how far the melody was moved for
    the new voice: the corrector's key moves with it, and its grid by what is not a whole semitone. The pitch of
    the new voice is tracked at ``frame_rate`` for the corrector. ``only`` limits it to those families: the
    original vocal handed back where the model failed still has its colour and its corrector, and only what
    :func:`clean_for_analysis` took off (the echo, the reverb) goes back on it."""
    from .inputs import pitch_track

    out = _on_cpu(converted)
    done = []

    def tune(x):
        t = profile.tuning
        whole = round(semitones)
        scale = None  # no key found: every semitone, which keeps each note the natural melody sang
        if t.get("key"):
            tonic, mode = t["key"]
            scale = sorted({(p + whole) % 12 for p in scale_pitch_classes(int(tonic), str(mode))})
        reference = float(t.get("reference_hz", 440.0)) * 2 ** ((semitones - whole) / 12)
        f0 = pitch_track(x[None], sample_rate, frame_rate)[0][0]
        return hard_tune(x, sample_rate, f0, frame_rate, scale=scale, speed_ms=float(t.get("speed_ms", 0.0)),
                         reference_hz=reference)  # fmt: skip

    for name, step in (
        ("tuning", tune),
        ("color", lambda x: apply_color(x, sample_rate, profile.color)),
        ("doubling", lambda x: apply_doubling(x, sample_rate, profile.doubling)),
        ("echo", lambda x: apply_echo(x, sample_rate, profile.echo)),
        ("reverb", lambda x: apply_reverb(x, sample_rate, profile.reverb)),
    ):
        if getattr(profile, name) and (only is None or name in only):
            try:
                made = step(out)
            except Exception as error:
                profile.notes.append(f"{name}: not put back ({type(error).__name__}: {str(error)[:80]})")
                continue
            if made is not None and made.shape == out.shape and bool(torch.isfinite(made).all()):
                out = made
                done.append(name)
    return out.to(converted.device), done


def move_voice(wave: torch.Tensor, sample_rate: int, semitones: float,
               frame_rate: float = DETECT_RATE) -> torch.Tensor:  # fmt: skip
    """``wave (N,)`` sung ``semitones`` higher (lower when negative) with its formants and its timing kept: the
    pitch shifter of :func:`helix_lm.music.fx_tuning.psola` at one ratio. For the original vocal handed back where
    the model failed, when the melody was moved by more than whole octaves for the new voice: the accompaniment
    was moved too, and the vocal as it came in would sing in the old key against it."""
    from .fx_tuning import psola
    from .inputs import mend_octaves, pitch_track

    x = _on_cpu(wave)
    if not semitones or x.numel() < sample_rate // 10:
        return wave
    f0 = mend_octaves(pitch_track(x[None], sample_rate, frame_rate)[0])
    n = x.numel()
    at = ((torch.arange(n, dtype=torch.float32) / sample_rate * frame_rate - 0.5).clamp(0, f0.shape[-1] - 1)).long()
    voiced = (f0 > 0)[:, at]
    filled = torch.where(f0 > 0, f0, f0[f0 > 0].median() if bool((f0 > 0).any()) else torch.tensor(200.0))
    log2f = torch.log2(filled.clamp(min=1.0))[:, at]
    ratio = torch.full((1, n), 2.0 ** (float(semitones) / 12.0))
    moved = psola(x[None], sample_rate, log2f, voiced, ratio)[0]
    return moved.to(wave.device) if bool(torch.isfinite(moved).all()) else wave


def source_mask(spans: list[tuple[int, int]], n: int, sample_rate: int, fade_ms: float = 40.0) -> torch.Tensor | None:
    """1 on the samples of ``spans`` (the original vocal handed back), 0 elsewhere, with ``fade_ms`` ramps at their
    edges, as long as the vocal (``n``); None when there are none."""
    if not spans or n <= 0:
        return None
    mask = torch.zeros(n)
    for a, b in spans:
        mask[max(0, int(a)) : min(n, int(b))] = 1.0
    if not bool(mask.any()):
        return None
    width = max(1, int(fade_ms / 1000 * sample_rate)) | 1
    ramp = torch.nn.functional.avg_pool1d(torch.nn.functional.pad(mask[None, None], (width // 2, width // 2),
                                                                  mode="replicate"), width, 1)[0, 0]
    return ramp[:n].clamp(0, 1)


# ------------------------------------------------------------------------------------------- training --
def _draws(shape, generator: torch.Generator | None, device) -> torch.Tensor:
    """Uniform draws on the generator's own device (a generator on the card cannot draw on the CPU), then on
    ``device``."""
    where = generator.device if generator is not None else None
    return torch.rand(shape, generator=generator, device=where).to(device)


def production_batch(waves: torch.Tensor, sample_rate: int, prob: float = 0.35,
                     generator: torch.Generator | None = None, frame_rate: float = 93.75,
                     return_chosen: bool = False):  # fmt: skip
    """What a model hears of a produced vocal, for a training batch ``waves (B, N)`` on its own device: each clip,
    with probability ``prob``, goes through a random chain in the order a vocal chain has it: pitch correction
    (45 %), colour (:func:`helix_lm.music.fx_color.color_batch`: heavy compression with the leftovers it lifts,
    saturation, a telephone band), a chorus or a double (35 %), and space
    (:func:`helix_lm.music.fx_space.space_batch`: slapback, tempo delays, ping-pong, throws; a plate or a hall).
    The target of the lesson stays the dry clip. ``frame_rate`` is the rate the corrector tracks the pitch at.
    With ``return_chosen``, ``(waves, chosen (B,) bool)``."""
    with torch.no_grad():
        waves = waves.float()
        b = waves.shape[0]
        chosen = _draws(b, generator, waves.device) < prob
        if b == 0 or waves.shape[-1] == 0 or not bool(chosen.any()):  # no clip, or clips of no length
            chosen = torch.zeros_like(chosen)
            return (waves, chosen) if return_chosen else waves
        rows = chosen.nonzero().flatten()
        part = waves[rows]
        draw = _draws((rows.numel(), PRODUCTION_DRAWS), generator, waves.device)
        tune = (draw[:, 0] < 0.45).nonzero().flatten()
        if tune.numel():
            from .inputs import pitch_track

            f0 = pitch_track(part[tune], sample_rate, frame_rate)[0]
            # on a card a pass takes four times the rows: the corrector is many small launches there
            part[tune] = hard_tune_batch(part[tune], sample_rate, f0, frame_rate, draw[tune, 1:_COLOR],
                                         max_points=(1 << 27) if part.is_cuda else (1 << 25))  # fmt: skip
        part = color_batch(part, sample_rate, draw[:, _COLOR:_SPACE])
        part = doubling_batch(part, sample_rate, draw[:, _DOUBLE:PRODUCTION_DRAWS], prob=0.35)
        part = space_batch(part, sample_rate, draw[:, _SPACE:_DOUBLE])
        part = torch.nan_to_num(part, nan=0.0, posinf=0.0, neginf=0.0)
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
        chosen = _draws(b, generator, waves.device) < prob
        if b == 0 or waves.shape[-1] == 0 or not bool(chosen.any()):
            return waves
        from .inputs import pitch_track

        rows = chosen.nonzero().flatten()
        draw = _draws((rows.numel(), TUNE_DRAWS), generator, waves.device)
        f0 = pitch_track(waves[rows], sample_rate, frame_rate)[0]
        tuned = hard_tune_batch(waves[rows], sample_rate, f0, frame_rate, draw,
                                max_points=(1 << 27) if waves.is_cuda else (1 << 25))  # fmt: skip
        out = waves.clone()
        out[rows] = torch.where(torch.isfinite(tuned), tuned, waves[rows]).to(out.dtype)
        return out


def plausible_color(found: dict) -> dict:
    """``found`` (:func:`helix_lm.music.fx_color.detect_color`) without a band no mix engineer puts on a lead: a
    low-pass under :data:`LOWEST_LOW_PASS` or a high-pass over :data:`HIGHEST_HIGH_PASS` is a misreading (a
    telephone band is 200 to 600 Hz up to 2.5 to 4.5 kHz), and put back on a new voice it would muffle or thin it
    to nothing."""
    found = dict(found)
    if found.get("low_pass") and float(found.get("high_hz") or 0.0) < LOWEST_LOW_PASS:
        found.update(low_pass=False, high_hz=0.0, telephone=False)
    if found.get("high_pass") and float(found.get("low_hz") or 0.0) > HIGHEST_HIGH_PASS:
        found.update(high_pass=False, low_hz=0.0, telephone=False)
    return found


def detect_color(vocal: torch.Tensor, sample_rate: int, f0: torch.Tensor | None = None) -> dict | None:
    """:func:`helix_lm.music.fx_color.detect_color` with an implausible band left out (:func:`plausible_color`), or
    None when none of its flags is up."""
    found = plausible_color(measure_color(vocal, sample_rate, f0))
    return found if any(found.get(k) for k in COLOR_FLAGS) else None


__all__ = [
    "COLOR_FLAGS",
    "DETECT_RATE",
    "FAMILIES",
    "LONG_REVERB",
    "PRODUCTION_DRAWS",
    "FxProfile",
    "analyze_fx",
    "apply_color",
    "apply_doubling",
    "apply_echo",
    "apply_reverb",
    "clean_for_analysis",
    "clean_snaps",
    "color_batch",
    "detect_color",
    "detect_echo",
    "detect_reverb",
    "detect_tuning",
    "doubling_batch",
    "for_the_tracker",
    "plausible_color",
    "hard_tune",
    "hard_tune_batch",
    "melody_for_model",
    "move_voice",
    "natural_f0",
    "production_batch",
    "quiet_between_lines",
    "reapply_fx",
    "remove_echo",
    "remove_reverb",
    "retune_speed",
    "source_mask",
    "space_batch",
    "tuned_batch",
]
