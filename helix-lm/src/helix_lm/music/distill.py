# Copyright 2026 Nathan. Licensed under the Apache License, Version 2.0.
"""
The same take in two voices: pairs made by a converter that already works, to teach one that does not yet.

The singing model learns to convert from recordings in which the voice it hears and the voice it is asked for
belong to one singer. It never sees the thing it will be used for, a take in one voice next to the same take in
another, because no such recordings exist in the open sets: nobody sang the same phrase, at the same time,
twice in two bodies. A published converter can make them (:mod:`helix_lm.audio.teacher`), and what it makes
can be checked, because the same questions are asked of this package's own output: is the pitch the one that
was asked for, are the words still there, is it the new voice and not the old, are the consonants in place.

A pair gives two lessons, and they are not equally safe:

* **forward**: the model hears the real take, is shown the other voice, and is asked for the converter's
  rendition. Everything it is given is real; what it is taught to produce is the converter's sound, with
  whatever the converter does wrong. This is the lesson that shows a conversion as it will be asked for.
* **reverse**: the model hears the converter's rendition, is shown the first singer, and is asked for the real
  take. What it is taught to produce is a real recording. The converter's mistakes are now in the input,
  where they do no more harm than a rough microphone.

So the reverse lesson can be used freely and the forward one in measure, and both stay a minority of what the
model sees: most of its targets remain real recordings (see ``stage_train`` in
:mod:`helix_lm.scripts.tristream_molab` for the shares).

:func:`plan_pairs` decides who sings whom: the hard kinds of singing first (belting, vibrato, trills, fast
runs), a share of the voices spoken (a voice shown by a few seconds of speech has to hold a long note it never
held), a share far from the take's own register. :func:`judge` measures a rendition against the take, and
:func:`choose` keeps the pairs that pass every limit and are not in the worst part of the rest.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from ..audio.vocoder import VocoderConfig, log_mel
from .inputs import pitch_track
from .key import plan_for_reference, transpose
from .regularize import align_frames, shift_timbre

#: words in a technique's name that mark the kinds of singing a conversion slips on first
HARD_WORDS = ("belt", "vibrato", "trill", "fast", "messa", "run")


#: what the hard kinds are reported under, and the words in a technique's name that put a take there
KINDS = (
    ("belting", ("belt",)),
    ("vibrato", ("vibrato",)),
    ("trills", ("trill",)),
    ("fast runs", ("fast", "run")),
    ("swells", ("messa",)),
)


def is_hard(technique: str) -> bool:
    name = (technique or "").lower()
    return any(word in name for word in HARD_WORDS)


def kind_of(technique: str) -> str:
    """The hard kind a take's technique belongs to (``"belting"``, ``"vibrato"``, ``"trills"``, ``"fast runs"``,
    ``"swells"``), or ``"other"``: what an evaluation is reported by, since a mean over all clips hides the few
    that are hard."""
    name = (technique or "").lower()
    for kind, words in KINDS:
        if any(word in name for word in words):
            return kind
    return "other"


def centre_of(low_hz: float, high_hz: float) -> float:
    """The middle of a clip's pitch range on a musical scale (Hz), 0 when the range is not known."""
    return math.sqrt(low_hz * high_hz) if low_hz > 0 and high_hz > 0 else 0.0


def plan_pairs(sources: list[dict], voices: list[dict], count: int, speech_share: float = 0.35,
               far_share: float = 0.5, seed: int = 0) -> list[tuple[int, int]]:  # fmt: skip
    """
    Who sings whom. ``sources`` are the takes to convert (each ``{"singer", "technique", "centre"}``) and
    ``voices`` the clips that show a voice (each ``{"singer", "domain", "centre"}``); the result is ``count``
    pairs of positions ``(source, voice)``, the same for the same ``seed``.

    Takes of the hard kinds come first, and each take is used once before any is used again. The voice is
    spoken for ``speech_share`` of the pairs. Of the sung voices, ``far_share`` are taken from those at least
    five semitones from the take's own register where the registers are known: a jump across registers is
    what a conversion between a man and a woman is. A voice never belongs to the singer of the take.
    """
    g = torch.Generator().manual_seed(seed)

    def shuffled(items: list[int]) -> list[int]:
        return [items[i] for i in torch.randperm(len(items), generator=g).tolist()]

    hard = shuffled([i for i, s in enumerate(sources) if is_hard(s.get("technique", ""))])
    plain = shuffled([i for i, s in enumerate(sources) if not is_hard(s.get("technique", ""))])
    order = hard + plain
    spoken = [i for i, v in enumerate(voices) if v.get("domain") == "speech"]
    sung = [i for i, v in enumerate(voices) if v.get("domain") != "speech"]
    pairs: list[tuple[int, int]] = []
    if not order or not voices:
        return pairs
    groups = {"spoken": spoken, "sung": sung, "any": range(len(voices))}
    known: dict = {}

    def others(singer: str, group: str) -> list[int]:
        """The voices of a group that are not this singer's, worked out once for each singer: the voices are
        every training clip, with all of the speech, and a scan of them for every pair took a minute of a
        GPU's time at the start of every session."""
        if (singer, group) not in known:
            known[singer, group] = [i for i in groups[group] if voices[i]["singer"] != singer]
        return known[singer, group]

    chosen: set[tuple[int, int]] = set()
    turn = 0
    while len(pairs) < count and turn < 4 * count + len(order):
        source = order[turn % len(order)]
        turn += 1
        take = sources[source]
        speak = spoken and (not sung or float(torch.rand((), generator=g)) < speech_share)
        pool = others(take["singer"], "spoken" if speak else "sung")
        if not pool:
            pool = others(take["singer"], "any")
        if not pool:
            continue
        if not speak and take.get("centre", 0) > 0:
            # far_share of the sung voices from those at least five semitones away, and the rest from those
            # nearer. Until 2.8.1 only the far draws were limited, the others came from all of the voices (most
            # of them far too), and "half" was four in five on VocalSet
            wants_far = float(torch.rand((), generator=g)) < far_share
            side = [i for i in pool if (voices[i].get("centre", 0) > 0
                    and abs(12 * math.log2(voices[i]["centre"] / take["centre"])) >= 5.0) == wants_far]  # fmt: skip
            pool = side or pool
        # a pair drawn twice is one pair: the stage makes it once, and the run had fewer pairs than it asked for
        for _ in range(8):
            voice = pool[int(torch.randint(0, len(pool), (), generator=g))]
            if (source, voice) not in chosen:
                break
        else:
            continue
        chosen.add((source, voice))
        pairs.append((source, voice))
    return pairs


def teacher_pitch(wave: torch.Tensor, sample_rate: int = 24000, hop: int = 480) -> torch.Tensor:
    """``wave (B, N)`` -> the pitch the converter reads, ``(B, ceil(N / hop))``: one value every 20 ms, frame
    ``i`` at ``i * 20`` ms, 0 where unvoiced. Against the pitch the converter's own tools gave for a real sung
    clip, this tracker on this grid is 7 cents away (and 19 on the grid half a frame later)."""
    frames = -(-wave.shape[-1] // hop)
    return pitch_track(wave, sample_rate, sample_rate / hop, frames, centre=0.0)[0]


def shift_for(
    source_f0: torch.Tensor, prompt_f0: torch.Tensor, spoken: list[bool], octave: list[bool]
) -> torch.Tensor:
    """The semitones each take is moved by for its new voice ``(B,)``: the interval the key planner gives
    (:func:`helix_lm.music.key.plan_for_reference`), by whole octaves for the rows of ``octave`` and by any
    interval for the others, the voice read as spoken or sung as ``spoken`` says. A conversion in use is
    planned the same way, so the pairs show the model melodies where it will be given them."""
    shifts = []
    for melody, voice, speech, whole in zip(source_f0, prompt_f0, spoken, octave, strict=True):
        plan = plan_for_reference(melody, voice, "octave" if whole else "free", "spoken" if speech else "sung")
        shifts.append(plan["semitones"])
    return torch.tensor(shifts, device=source_f0.device).round().long()


# ---------------------------------------------------------------------------------------- judging --
_MEL = VocoderConfig()


def timbre(wave: torch.Tensor, coefficients: int = 20) -> torch.Tensor:
    """A voice as the long-run shape of its spectrum: ``wave (B, N)`` -> ``(B, coefficients)``, the cosine
    transform (without its first term, the level) of the mean log-mel spectrum over the loud frames. It needs
    no model, which matters here: the pairs are made before this run has trained anything that knows voices."""
    mel = log_mel(wave.float(), _MEL)                                             # (B, bands, T)
    level = mel.exp().sum(1)
    loud = (level > 0.05 * level.amax(-1, keepdim=True)).float()
    mean = (mel * loud[:, None]).sum(-1) / loud.sum(-1, keepdim=True).clamp(min=1.0)
    bands = mean.shape[-1]
    k = torch.arange(1, coefficients + 1, device=wave.device)[:, None]
    basis = torch.cos(math.pi / bands * (torch.arange(bands, device=wave.device)[None] + 0.5) * k)
    return mean @ basis.T


@dataclass
class Limits:
    """What a rendition has to meet to be a lesson at all. The pitch limits are the fail-safe loop's own."""

    max_gross: float = 0.10          # share of voiced frames more than three semitones off the melody asked for
    max_fine_cents: float = 50.0     # the error of the rest
    min_voicing: float = 0.80        # share of frames that are voiced where the take is, and unvoiced where not
    min_voice: float = -0.5          # how much nearer the rendition is to the new voice than to the old (-1..1)
    min_level: float = 0.1           # the rendition's level over the take's
    max_clipped: float = 1e-3
    min_onsets: float = 0.5          # the share of the take's onset energy still at its onsets


def words_kept(theirs: torch.Tensor, mine: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """How much of one clip's words another keeps, from the content model's features of both ``(B, T, D)``, and
    the least that counts as keeping them: ``(B,)`` each.

    The content codes cannot be compared one for one across two voices. Measured on real pairs from the
    converter (a woman's belt in a man's voice, a man's run in a woman's): 3 to 8 % of the frames kept their
    code, where the same take played 12 % faster keeps 40 to 70 %. The codes of a sung vowel know who sings
    it and how high. What two voices singing the same words do share is how the content model's features
    move: with each clip's own mean taken off, the features of take and rendition point the same way frame
    by frame (0.3 to 0.5 on those pairs) and not when one of them is slid by a second (0.0 to 0.15). So that
    is the measure, and its floor is the mean of a few such slides plus a tenth."""
    n = min(mine.shape[1], theirs.shape[1])
    mine, theirs = mine[:, :n].float(), theirs[:, :n].float()
    mine, theirs = mine - mine.mean(1, keepdim=True), theirs - theirs.mean(1, keepdim=True)
    together = F.cosine_similarity(theirs, mine, dim=-1).mean(1)
    # the floor is the mean of three slides that are no whole number of seconds (0.74, 1.22 and 1.78 s at 50
    # frames a second): a vibrato or a trill at a whole number of cycles a second is back in phase after a
    # slide of exactly one second, and with that one slide its takes read as having lost their words
    slides = sorted({max(1, min(n // 3, s)) for s in (37, 61, 89)})
    slid = torch.stack([F.cosine_similarity(theirs, torch.roll(mine, s, dims=1), dim=-1).mean(1) for s in slides])
    return together, slid.mean(0) + 0.1


def _words(codec, source: torch.Tensor, made: torch.Tensor, frames: torch.Tensor, factor: float) -> tuple:
    """:func:`words_kept` for a take and its rendition. A codec that only gives codes is judged by them,
    against what the take played faster keeps."""
    if hasattr(codec, "features"):
        return words_kept(codec.features(source), codec.features(made))
    t = frames.shape[1]
    codes = codec.content(source, frames)
    kept = (codec.content(made, codec.listen(made)[:, :t])[:, :t] == codes).float().mean(1)
    faster = shift_timbre(source, factor)
    usual = (align_frames(codec.content(faster), t, factor) == codes).float().mean(1)
    return kept, (0.5 * usual).clamp(min=0.05)


@torch.no_grad()
def melody_kept(asked: torch.Tensor, sung: torch.Tensor, frame_rate: float, reach_seconds: float = 0.022) -> dict:
    """
    A rendition's melody ``sung (B, T)`` against the melody asked for ``asked (B, T)``, both in Hz with 0 where
    there is no pitch: ``gross`` (the share of frames more than three semitones off), ``fine_cents`` (the RMS
    error of the others), ``voicing`` (the share of frames in which both have a pitch or both have none) and
    ``lag_ms``.

    The notes are compared where the two melodies agree best, the rendition slid as a whole by up to
    ``reach_seconds`` either way. The converter that makes the pairs works in frames of 20 ms, and on real takes
    its renditions had the right notes 8 to 16 ms early or late against the take (measured at 2.7 ms steps on
    eight pairs: a fast run read 62 to 66 cents wrong frame against frame, and 19 to 29 at its own lag). Frame
    against frame, a fast run was "out of tune" by its timing, and the takes the pairs are made for were the
    ones turned away. It is one lag for the whole clip, so a rendition that is flat or sharp gains nothing.
    """
    reach = int(reach_seconds * frame_rate)
    best = None
    for lag in range(-reach, reach + 1):
        moved = torch.roll(asked, lag, dims=1)
        if lag > 0:
            moved[:, :lag] = 0.0
        elif lag < 0:
            moved[:, lag:] = 0.0
        both = (moved > 0) & (sung > 0)
        cents = 1200.0 * torch.log2(sung.clamp(min=1.0) / moved.clamp(min=1.0))
        far = both & (cents.abs() > 300.0)
        near = both & ~far
        gross = far.sum(1) / both.sum(1).clamp(min=1)
        fine = ((cents.pow(2) * near).sum(1) / near.sum(1).clamp(min=1)).sqrt()
        voicing = ((moved > 0) == (sung > 0)).float().mean(1)
        cost = fine + 1200.0 * gross - (0.01 if lag == 0 else 0.0)  # no lag, when a lag does no better
        mine = {"gross": gross, "fine_cents": fine, "voicing": voicing,
                "lag_ms": torch.full_like(fine, 1000.0 * lag / frame_rate), "cost": cost}  # fmt: skip
        if best is None:
            best = mine
        else:
            better = cost < best["cost"]
            best = {name: torch.where(better, mine[name], best[name]) for name in mine}
    del best["cost"]
    return best


def judge(codec, source: torch.Tensor, made: torch.Tensor, prompt: torch.Tensor, shift: torch.Tensor,
          sample_rate: int = 24000, factor: float = 1.12, voices=None) -> dict:  # fmt: skip
    """
    A rendition against the take it was made from: ``source (B, N)``, ``made (B, N)``, the voice shown
    ``prompt (B, M)`` and the semitones ``shift (B,)`` the melody was moved by. Every value is ``(B,)``:

    * ``gross``, ``fine_cents``, ``voicing``, ``lag_ms``: the rendition's pitch against the take's melody moved
      by ``shift``, at the lag where the two agree best (:func:`melody_kept`);
    * ``words`` and ``words_floor``: how much of the take's words it keeps, and the least that counts
      (:func:`_words`);
    * ``voice``: how much nearer the rendition is to the new voice than to the old, from -1 (it is the old
      voice) to 1 (it is the new one), and ``apart``: how far the two voices are from each other. ``voices``
      is what hears a voice: ``wave (B, N) -> (B, D)`` embeddings (a speaker model, see
      :mod:`helix_lm.audio.speaker`); without one the long-run spectrum stands in (:func:`timbre`), which
      knows a man from a woman and little more, and is misled when the voice is shown by speech;
    * ``level``, ``clipped``, ``onsets``.
    """
    from .artifacts import consonant_sharpness

    rate = codec.config.frame_rate
    frames = codec.listen(source)
    t = frames.shape[1]
    f0 = pitch_track(source, sample_rate, rate, t)[0]
    sung = pitch_track(made, sample_rate, rate, t)[0]
    asked = torch.where(f0 > 0, f0 * 2.0 ** (shift.float()[:, None] / 12.0), f0)
    out = melody_kept(asked, sung, rate)
    out["words"], out["words_floor"] = _words(codec, source, made, frames, factor)
    if voices is not None:
        old, new, mine = (F.normalize(voices(x).float(), dim=-1) for x in (source, prompt, made))
        chord = lambda a, b: (2.0 - 2.0 * (a * b).sum(-1)).clamp(min=0).sqrt()  # noqa: E731
        apart = 1.0 - (old * new).sum(-1)
        out["voice"] = (chord(mine, old) - chord(mine, new)) / chord(old, new).clamp(min=1e-3)
    else:
        old, new, mine = timbre(source), timbre(prompt), timbre(made)
        apart = (old - new).norm(dim=-1)
        out["voice"] = ((mine - old).norm(dim=-1) - (mine - new).norm(dim=-1)) / apart.clamp(min=1e-6)
    out["apart"] = apart
    level = source.pow(2).mean(1).sqrt().clamp(min=1e-6)
    out["level"] = made.pow(2).mean(1).sqrt() / level
    out["clipped"] = (made.abs() >= 0.999).float().mean(1)
    kept = []
    for take, rendition in zip(source.float().cpu(), made.float().cpu(), strict=True):
        try:
            kept.append(float(consonant_sharpness(rendition, take, sample_rate)["ratio"]))
        except Exception:  # a take with no onsets to compare
            kept.append(1.0)
    out["onsets"] = torch.tensor(kept, device=source.device)
    return {name: value.float() for name, value in out.items()}


def passes(scores: dict, limits: Limits | None = None) -> torch.Tensor:
    """Which rows of :func:`judge` meet every limit: ``(B,)`` booleans."""
    lim = limits or Limits()
    return (
        (scores["gross"] <= lim.max_gross)
        & (scores["fine_cents"] <= lim.max_fine_cents)
        & (scores["voicing"] >= lim.min_voicing)
        & (scores["words"] >= scores["words_floor"])
        & (scores["voice"] >= lim.min_voice)
        & (scores["level"] >= lim.min_level)
        & (scores["clipped"] <= lim.max_clipped)
        & (scores["onsets"] >= lim.min_onsets)
    )


def merit(scores: dict) -> torch.Tensor:
    """One number for a rendition, to rank it among the others: higher is better. Pitch counts most (a wrong
    note is taught as a right one), then the voice, the words and the consonants."""
    words = (scores["words"] - scores["words_floor"]).clamp(-0.5, 0.5)
    return (-4.0 * scores["gross"] - scores["fine_cents"] / 100.0 + words
            + 0.5 * scores["voice"].clamp(-1, 1) + 0.3 * scores["onsets"].clamp(max=1.0))  # fmt: skip


def choose(rows: list[dict], drop: float = 0.25) -> list[bool]:
    """Which pairs become lessons: those that passed every limit (``row["passed"]``) and whose merit
    (``row["merit"]``) is not in the lowest ``drop`` of all the pairs that were made. A converter's worst
    renditions are where its mistakes are, and the limits only catch the mistakes that have a name."""
    if not rows or drop >= 1.0:
        return [False] * len(rows)
    # a merit that is not a number counts as the lowest (sorted as itself it put the line anywhere, and one
    # could turn every pair away)
    merits = sorted(row["merit"] if row["merit"] == row["merit"] else float("-inf") for row in rows)
    line = merits[int(drop * len(merits))] if drop > 0 else float("-inf")
    return [bool(row["passed"]) and row["merit"] >= line for row in rows]


# ------------------------------------------------------------------------------- a stand-in teacher --
class StandInTeacher:
    """
    A converter with no network in it, for the checks that run before any weights are fetched and for tests: it
    moves the take by the semitones asked (a phase vocoder) and bends the long-run shape of its spectrum to the
    prompt's. It keeps the timing and the words, lands on the pitch, and sounds nearer to the prompt than the
    take did, which is what the judges measure; it is not a voice, and nothing is taught from it in a real run.
    """

    backend = "stand-in"

    def __init__(self, sample_rate: int = 24000, hop: int = 480):
        from ..audio.teacher import TeacherConfig

        self.config = TeacherConfig(sample_rate=sample_rate, hop=hop)

    def to(self, device):
        return self

    def eval(self):
        return self

    @torch.no_grad()
    def convert(self, source, prompt, source_f0, prompt_f0, shift=None, **unused):
        from ..audio.teacher import Teacher

        if shift is None:
            shift = Teacher.shift_for(prompt_f0, source_f0)
        shift = torch.as_tensor(shift, device=source.device).long().reshape(-1).expand(source.shape[0])
        rate = self.config.sample_rate
        rows = zip(source.float(), shift, strict=True)
        moved_ = torch.stack([transpose(row, float(step), rate) for row, step in rows])
        n_fft, hop = 1024, 256
        window = torch.hann_window(n_fft, device=source.device)
        spec = torch.stft(moved_, n_fft, hop, window=window, return_complex=True)
        want = torch.stft(prompt.float(), n_fft, hop, window=window, return_complex=True).abs().pow(2).mean(-1)
        have = spec.abs().pow(2).mean(-1)
        smooth = lambda x: F.avg_pool1d(x[:, None], 31, 1, 15, count_include_pad=False)[:, 0]  # noqa: E731
        gain = (smooth(want) / smooth(have).clamp(min=1e-12)).sqrt()
        gain = (gain / gain.mean(-1, keepdim=True)).clamp(0.1, 10.0)
        out = torch.istft(spec * gain[..., None], n_fft, hop, window=window, length=source.shape[-1])
        peak = out.abs().amax(-1, keepdim=True).clamp(min=1e-6)
        return out * (source.abs().amax(-1, keepdim=True) / peak).clamp(max=1.0), shift


__all__ = [
    "HARD_WORDS",
    "KINDS",
    "Limits",
    "StandInTeacher",
    "centre_of",
    "choose",
    "is_hard",
    "judge",
    "kind_of",
    "melody_kept",
    "merit",
    "passes",
    "plan_pairs",
    "shift_for",
    "teacher_pitch",
    "timbre",
    "words_kept",
]
