# Copyright 2026 Nathan. Licensed under the Apache License, Version 2.0.
"""
Listening to conversions the way a listener judges them, to choose between two sets of weights.

The flow score that training keeps ``best.pt`` by measures how well a singer is sung back in their own voice. It
does not measure whether a new voice is taken on, and in the B300 run of 2.9.2 that was the weak side: speaker
verification put the conversions of ``best.pt`` at 0.73 from the voice asked for and 0.68 from the singer heard,
where a singer's own two takes score 0.93 to 0.97. Here each candidate converts singers it was never taught into
the voices of other such singers, and is heard for:

* the voice: speaker verification (WavLM base plus, fine-tuned for it; MIT) of the result against another take
  of the singer asked for, and against the singer heard. The margin between the two is what a conversion is for;
* the sound: the harmonics-to-noise ratio (a breathy, grainy result reads low);
* the notes: the share of the sung frames that came out without a pitch;
* how alive the tone is (2.9.4): how much the top band moves and the envelope warbles, against the take the
  conversion was made from, whose performance it keeps (:mod:`helix_lm.bench.metrics.liveliness`). A cleaner
  result whose breaths and consonants have gone flat, or one that warbles, is not a better one;
* the words and the consonants (2.9.6): the content model's features of the result against the source's, aligned,
  and how much of the source's onset flux it keeps. Hiding the singer heard harder takes on the new voice better
  and, pushed too far, blurs fast consonants and the words with them; a pick never trades those for the voice.

The voice is heard by WavLM alone (2.9.7). Until then a machine where it could not be loaded heard the voice with
the model's own speaker encoder instead, without a word: the second B300 run's pick and its comparison with a
published converter were made on that other scale (0.36 where WavLM hears 0.74), and takes picked by that encoder
were heard worse by WavLM than a single take (0.67 against 0.71). :meth:`Judge.speaker_verification` now raises
:class:`JudgeUnavailable` with the reason, and what needs the judge says so and is not done.
:meth:`Judge.from_encoder` stays for a caller that asks for it by name (a test with no network).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch

SV_MODEL = "microsoft/wavlm-base-plus-sv"


class JudgeUnavailable(RuntimeError):
    """The speaker verification model could not be loaded here; the message says why."""


class Judge:
    """``embed(wave (N,), sample_rate) -> (D,)`` unit vectors of whose voice a sound is."""

    def __init__(self, embed, name: str) -> None:
        self._embed, self.name = embed, name

    def embed(self, wave: torch.Tensor, sample_rate: int) -> torch.Tensor:
        with torch.no_grad():
            return torch.nn.functional.normalize(self._embed(wave.reshape(-1).float(), sample_rate).float(), dim=-1)

    def similarity(self, a: torch.Tensor, b: torch.Tensor, sample_rate: int) -> float:
        return float((self.embed(a, sample_rate) * self.embed(b, sample_rate)).sum())

    @classmethod
    def speaker_verification(cls, device=None) -> Judge:
        """WavLM's speaker verification head. :class:`JudgeUnavailable`, with the reason, when ``transformers`` or
        the weights are not there. It needs nothing else: until 2.9.7 it resampled with torchaudio, which a machine
        can lack with everything else in place, and any failure came back as None."""
        try:
            from transformers import AutoFeatureExtractor, WavLMForXVector

            extractor = AutoFeatureExtractor.from_pretrained(SV_MODEL)
            model = WavLMForXVector.from_pretrained(SV_MODEL).eval()
            if device is not None:
                model = model.to(device)
        except Exception as error:
            raise JudgeUnavailable(f"the voice judge {SV_MODEL} could not be loaded ({type(error).__name__}: "
                                   f"{str(error)[:160]})") from error  # fmt: skip

        def embed(wave: torch.Tensor, sample_rate: int) -> torch.Tensor:
            from ..audio.teacher import sinc_resample

            wave = sinc_resample(wave.cpu()[None], sample_rate, 16000)[0]
            inputs = extractor(wave.numpy(), sampling_rate=16000, return_tensors="pt")
            inputs = {k: v.to(model.device) for k, v in inputs.items()}
            return model(**inputs).embeddings[0]

        return cls(embed, "speaker verification (WavLM base plus)")

    @classmethod
    def from_encoder(cls, codec, speaker_encoder) -> Judge:
        """A model's own speaker encoder on its codec's frames: only for a caller that asks for it by name. It hears
        voices on another scale than WavLM, and less well."""

        def embed(wave: torch.Tensor, sample_rate: int) -> torch.Tensor:
            device = next(speaker_encoder.parameters()).device
            return speaker_encoder(codec.listen(wave[None].to(device)))[0]

        return cls(embed, "the model's speaker encoder")


@dataclass
class Pair:
    """A conversion to hear: ``source`` sung in the voice of ``reference``; ``target`` is another take of the
    singer of ``reference`` (the voice the result should be heard as)."""

    source: torch.Tensor
    reference: torch.Tensor
    target: torch.Tensor
    name: str = ""
    group: str = ""  # the voice asked for, when known: "male" or "female", or "low" or "high" (each summed up)


@dataclass
class Heard:
    voice: float      # speaker verification against the voice asked for
    old_voice: float  # and against the singer heard
    clarity_db: float
    notes_lost: float
    rows: list = field(default_factory=list)
    top_movement: float = math.nan  # the top band's movement over the source take's (1 is theirs; below is flat)
    warble: float = math.nan        # the envelope's warble over the source take's (above 1 is wavy)
    liveliness: float = math.nan    # how far the two are from the source take's (0 is theirs)
    words: float = math.nan         # the source's words kept: its content features and the result's, aligned
    onsets: float = math.nan        # the source's consonant onsets kept (their flux, 1 is all of it)
    # the melody (2.9.7): how far the result's pitch is from the one asked for, over the frames within 300 cents
    # of it, and the share of frames further off (failsafe.pitch_errors; the notes lost are counted apart)
    pitch_cents: float = math.nan
    pitch_far: float = math.nan
    # the voice by the measure published results use (2.9.8): the result against the very clip that showed the
    # voice (SoulX-Singer-Eval's ``prompt_gen_cos_sim``, with the same speaker verification model; SoulX-Singer
    # reports 0.92 by it). ``voice`` above is the result against another take of that singer, which is harder:
    # two real takes of one singer score 0.81 by it at the median. This one is said and not locked
    voice_shown: float = math.nan

    @property
    def margin(self) -> float:
        return self.voice - self.old_voice

    def said(self) -> str:
        return (f"voice {self.voice:.3f} (the singer heard {self.old_voice:.3f}, margin {self.margin:+.3f}), "
                f"clarity {self.clarity_db:.1f} dB, notes lost {self.notes_lost:.1%}, tone movement "
                f"x{self.top_movement:.2f} and warble x{self.warble:.2f} of the take heard, words {self.words:.3f}, "
                f"onsets {self.onsets:.2f}"
                + (f", pitch {self.pitch_cents:.0f} cents off ({self.pitch_far:.1%} of the frames far off)"
                   if math.isfinite(self.pitch_cents) and math.isfinite(self.pitch_far) else "")
                + (f"; against the clip shown, as published results measure it, {self.voice_shown:.3f}"
                   if math.isfinite(self.voice_shown) else ""))  # fmt: skip

    def of(self, group: str) -> Heard:
        """The same, over the conversions into one group of voices (``"male"``, ``"low"``: :class:`Pair`)."""
        return heard_from([row for row in self.rows if row.get("group") == group])


def words_kept(codec, made: torch.Tensor, source: torch.Tensor) -> float:
    """How much of the source's words a result keeps: the content model's features of both (``codec.features``,
    50 a second), aligned by dynamic time warping, and their cosine along the path (1 is the same words, said the
    same way). NaN for a codec without a content model, or when it cannot be read."""
    features = getattr(codec, "features", None)
    if features is None:
        return math.nan
    try:
        import numpy as np

        from ..bench.metrics.dtw import dtw

        device = getattr(getattr(codec, "mel_basis", None), "device", None) or next(codec.parameters()).device
        with torch.no_grad():
            a = features(made.reshape(1, -1).float().to(device))[0].float().cpu().numpy()
            b = features(source.reshape(1, -1).float().to(device))[0].float().cpu().numpy()
        a = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-8)
        b = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-8)
        rows, cols, _ = dtw(1.0 - a @ b.T)
        return float(np.mean(np.sum(a[rows] * b[cols], axis=1))) if len(rows) else math.nan
    except Exception:
        return math.nan


def heard_from(rows: list) -> Heard:
    """The means of conversions heard (:func:`hear`'s rows), each over the ones where it could be measured."""

    def mean(key: str) -> float:
        known = [r[key] for r in rows if key in r and math.isfinite(r[key])]
        return float(sum(known) / len(known)) if known else math.nan

    return Heard(mean("voice"), mean("old_voice"), mean("clarity_db"), mean("notes_lost"), list(rows),
                 mean("top_movement"), mean("warble"), mean("liveliness"), mean("words"), mean("onsets"),
                 mean("pitch_cents"), mean("pitch_far"), mean("voice_shown"))  # fmt: skip


def hear(converter, pairs: list[Pair], sample_rate: int, judge: Judge, keep: list | None = None) -> Heard:
    """Every pair converted by ``converter`` (the melody moved by whole octaves to the voice, as a swap moves it)
    and heard. ``keep``, a list, is given each result's sound (for listening to it later)."""
    from ..audio.singing import estimate_f0
    from ..bench.metrics.liveliness import liveliness_metrics
    from ..bench.metrics.periodicity import hnr_db
    from .artifacts import consonant_sharpness
    from .failsafe import pitch_apart
    from .key import plan_for_reference

    rate = float(converter.codec.config.frame_rate)
    devices = [torch.cuda.current_device()] if torch.cuda.is_available() else []
    rows = []
    for i, pair in enumerate(pairs):
        source, reference = pair.source.reshape(-1).float(), pair.reference.reshape(-1).float()
        plan = plan_for_reference(estimate_f0(source[None], sample_rate, 25.0)[0],
                                  estimate_f0(reference[None], sample_rate, 25.0)[0], "octave", "sung")  # fmt: skip
        ratio = 2.0 ** (float(plan["semitones"]) / 12.0)
        f0 = estimate_f0(source[None], sample_rate, rate)[0] * ratio
        # the same noise for every candidate heard: one draw differs from the next by more than two sets of
        # weights do (speaker verification of one conversion went from 0.68 to 0.83 with the seed alone)
        with torch.no_grad(), torch.random.fork_rng(devices=devices):
            torch.manual_seed(1234 + i)
            made, _ = converter.convert(source, f0, converter.embed(reference, sample_rate), sample_rate,
                                        reference=reference)  # fmt: skip
        made = made.reshape(-1).float().cpu()
        if keep is not None:
            keep.append(made)
        asked = estimate_f0(source[None], sample_rate, 100.0)[0] * ratio
        got = estimate_f0(made[None], sample_rate, 100.0)[0]
        n = min(asked.numel(), got.numel())
        sung = asked[:n] > 0
        lost = float((sung & (got[:n] <= 0)).float().sum() / sung.float().sum().clamp(min=1))
        pitch = pitch_apart(got, asked)  # the melody: nothing else heard here says whether it is still sung
        melody = ({"pitch_cents": pitch["rmse_cents"], "pitch_far": pitch["gross"]} if pitch["frames"] >= 3
                  else {})  # fmt: skip
        alive = liveliness_metrics(made, source, sample_rate)  # the performance it keeps
        m = min(made.numel(), source.numel())
        try:  # the consonants: how much of the source's onset flux the result keeps at the source's onsets
            onsets = min(1.5, float(consonant_sharpness(made[:m], source.cpu()[:m], sample_rate)["ratio"]))
        except Exception:
            onsets = math.nan
        rows.append({
            "pair": pair.name, "group": pair.group, "voice": judge.similarity(made, pair.target, sample_rate),
            "old_voice": judge.similarity(made, source, sample_rate),
            "voice_shown": judge.similarity(made, reference, sample_rate),
            "clarity_db": hnr_db(made[None], sample_rate), "notes_lost": lost,
            "top_movement": alive["top_movement_ratio"], "warble": alive["warble_ratio"],
            "liveliness": alive["liveliness_error"], "words": words_kept(converter.codec, made, source),
            "onsets": onsets, **melody,
        })  # fmt: skip
    return heard_from(rows)


def real_voice(pairs: list[Pair], sample_rate: int, judge: Judge) -> dict:
    """What the judge gives two real takes of the voice asked for: for each pair, the clip that shows the voice
    against the clip a result is heard against (``{"all": mean, "<group>": mean}``). The number a voice score is
    read against: a converter that took on the voice shown and nothing else would be heard about here. On real
    VocalSet takes, two clips of one singer score 0.81 at the median by WavLM's speaker verification (a tenth of
    them under 0.72, a tenth over 0.89), and clips of two singers 0.74 (2.9.7)."""
    rows = [(pair.group, judge.similarity(pair.reference, pair.target, sample_rate)) for pair in pairs]
    out = {"all": sum(value for _, value in rows) / max(1, len(rows))}
    for group in sorted({group for group, _ in rows if group}):
        part = [value for g, value in rows if g == group]
        out[group] = sum(part) / len(part)
    return out


#: what a listening locks (2.9.7), each with the way it counts (+1: higher is better) and how far a number must
#: move to count as moved. The same conversions are made on the same noise at every listening, so two listenings
#: differ by the weights alone; these are a little over what the last digit of each measure is worth on 20 pairs
LOCKS = {"voice": (1, 0.01), "margin": (1, 0.01), "words": (1, 0.01), "onsets": (1, 0.03), "clarity_db": (1, 0.5),
         "notes_lost": (-1, 0.005), "liveliness": (-1, 0.05), "pitch_cents": (-1, 3.0),
         "pitch_far": (-1, 0.005)}  # fmt: skip
#: the voice into each group of voices (a man's, a woman's) is locked apart, twice as loosely: fewer conversions
GROUP_LOCK = (1, 0.02)


def _lock(name: str) -> tuple:
    return GROUP_LOCK if name.startswith("voice:") else LOCKS[name]


def measures(heard: Heard) -> dict:
    """The numbers a listening locks: each of :data:`LOCKS` over every conversion, and the voice into each group
    of voices apart (``voice:male``). The ones that could not be measured are left out. The onsets count up to 1:
    more than all of the take's onsets is not more of them kept, and a high above 1 would never be held."""
    out = {name: float(getattr(heard, name)) for name in LOCKS}
    out["onsets"] = min(1.0, out["onsets"])  # (NaN stays NaN, and is left out below)
    for group in sorted({row.get("group") for row in heard.rows if row.get("group")}):
        out[f"voice:{group}"] = heard.of(group).voice
    return {name: value for name, value in out.items() if math.isfinite(value)}


def moved(now: dict, records: dict) -> tuple[list[str], list[str]]:
    """``(fell, rose)``: the measures of ``now`` under their recorded highs and the ones over them, each by more
    than :data:`LOCKS` allows. A measure that has a high and could not be measured now counts as fallen: a high
    that cannot be shown to hold is not held."""
    fell, rose = [], []
    for name, high in records.items():
        if name not in now:
            fell.append(name)
            continue
        way, least = _lock(name)
        change = way * (now[name] - high)
        if change < -least:
            fell.append(name)
        elif change > least:
            rose.append(name)
    return fell, rose


def highs(records: dict | None, now: dict) -> dict:
    """Each measure's best over ``records`` and ``now`` (the highest, or the lowest for the ones that count
    down)."""
    best = dict(records or {})
    for name, value in now.items():
        best[name] = value if name not in best else (max if _lock(name)[0] > 0 else min)(best[name], value)
    return best


def ratchet(new: Heard, records: dict | None) -> tuple[bool, dict, list[str], list[str]]:
    """Whether weights heard as ``new`` are kept over the ones whose highs are ``records``: only when no measure
    falls under its recorded high and at least one rises over it (each by more than :data:`LOCKS` allows). Returns
    that, the records afterwards (each measure's best over everything kept), the measures that fell and the ones
    that rose. With no records yet the first listening is kept and sets them.

    The flow score that training keeps ``best.pt`` by says nothing of the voice, so the voice of one ``best.pt``
    after another went up and down as if drawn (2.9.6: 0.68, 0.72, 0.75, 0.71, 0.76, 0.74). What this keeps can
    only move up: a later listening is compared with the highs, not with the last one kept, so a measure cannot
    slide down a little at a time either."""
    now = measures(new)
    if not records:
        return True, now, [], sorted(now)
    fell, rose = moved(now, records)
    if fell or not rose:
        return False, dict(records), fell, rose
    return True, highs(records, now), fell, rose


#: how each locked measure is said: its name and the form of its number
_SAID = {"voice": ("voice", "{:.3f}"), "margin": ("margin", "{:+.3f}"), "words": ("words", "{:.3f}"),
         "onsets": ("onsets", "{:.2f}"), "clarity_db": ("clarity", "{:.1f} dB"),
         "notes_lost": ("notes lost", "{:.1%}"), "liveliness": ("tone off the take's by", "{:.2f}"),
         "pitch_cents": ("pitch off by", "{:.0f} cents"),
         "pitch_far": ("frames far off the pitch", "{:.1%}")}  # fmt: skip


def _named(name: str) -> tuple[str, str]:
    return (f"voice into a {name[6:]} voice", "{:.3f}") if name.startswith("voice:") else _SAID[name]


def contends(now: dict, held: dict, margin: float = 0.02, clarity_db: float = 1.0, notes: float = 0.02,
             liveliness: float = 0.1, words: float = 0.02, onsets: float = 0.1) -> bool:  # fmt: skip
    """For weights the lock did not keep: whether they are worth keeping beside the locked ones (2.9.8).

    The lock keeps weights only when nothing falls, so weights that take on the voice much better and lose a
    little of one other measure are turned away, and until 2.9.8 they were gone at the next save. They contend
    when they take on the voice asked for clearly better than the locked highs (``margin`` of the voice less the
    singer heard) and give up no more than the pick before the lock allowed (:func:`better` and
    :func:`kept_the_song`, 2.9.6): ``clarity_db`` of clarity, ``notes`` of the notes, ``liveliness`` of the tone,
    ``words`` and ``onsets`` of the song. ``now`` and ``held`` are measures (:func:`measures`). Without the voice
    and the clarity measured on both sides the answer is no; the other bounds guard only where both were
    measured. What contends is never handed on by itself: it is kept for a person to choose."""

    def both(name: str) -> bool:
        return (name in now and name in held and math.isfinite(float(now[name]))
                and math.isfinite(float(held[name])))  # fmt: skip

    if not (both("margin") and both("clarity_db")):
        return False
    if now["margin"] < held["margin"] + margin or now["clarity_db"] < held["clarity_db"] - clarity_db:
        return False
    bounds = (("notes_lost", -1, notes), ("liveliness", -1, liveliness), ("words", 1, words), ("onsets", 1, onsets))
    return all(not both(name) or way * (now[name] - held[name]) >= -least for name, way, least in bounds)


def said(name: str, value: float) -> str:
    """One locked measure in words: ``voice 0.762``, ``voice into a male voice 0.701``, ``clarity 17.9 dB``."""
    label, form = _named(name)
    return f"{label} {form.format(value)}"


def against(ours: Heard, theirs: Heard, bar: float = 1.01) -> dict:
    """One converter's listening held to another's, measure by measure, at ``bar`` (2.9.8; the owner's goal for
    a release is every measure at 1.01 times the published converter's or better).

    A measure meets the bar when ours is better than theirs by at least ``bar - 1`` of theirs: more by a
    hundredth where more is better, less by a hundredth where less is. The measures are the locked ones
    (:func:`measures`, the voice into each group of voices among them) and the voice against the clip shown,
    which is how published results measure it. One that either side could not measure is left out. Returns
    ``{"bar", "measures": {name: {"ours", "theirs", "times", "met"}}, "met": [...], "missed": [...]}``; ``times``
    is how many times as good ours is (ours over theirs where more is better, theirs over ours where less is),
    None where either is not above zero (the margin of a voice can be: it is then held to the same rule, by the
    difference)."""
    mine, other = measures(ours), measures(theirs)
    for held, heard in ((mine, ours), (other, theirs)):
        if math.isfinite(heard.voice_shown):
            held["voice_shown"] = float(heard.voice_shown)
    out: dict = {"bar": bar, "measures": {}, "met": [], "missed": []}
    for name in mine:
        if name not in other:
            continue
        way = 1 if name == "voice_shown" else _lock(name)[0]
        a, b = mine[name], other[name]
        met = way * (a - b) >= (bar - 1.0) * abs(b)
        times = None
        if a > 0 and b > 0:
            times = a / b if way > 0 else b / a
        out["measures"][name] = {"ours": a, "theirs": b, "times": times, "met": bool(met)}
        out["met" if met else "missed"].append(name)
    return out


def against_said(held: dict) -> str:
    """:func:`against` in a line: how many measures meet the bar, then each with how many times as good it is."""
    parts = []
    for name, row in held["measures"].items():
        label, form = ("voice against the clip shown", "{:.3f}") if name == "voice_shown" else _named(name)
        times = f"{row['times']:.2f}x" if row["times"] is not None else "no ratio"
        parts.append(f"{label} {times} ({form.format(row['ours'])} against {form.format(row['theirs'])})"
                     + ("" if row["met"] else " MISSED"))  # fmt: skip
    total = len(held["measures"])
    return f"{len(held['met'])} of {total} measures at {held['bar']:g} times or better: " + "; ".join(parts)


def falls_said(now: dict, records: dict, fell: list[str]) -> str:
    """The measures that fell, each beside the high it fell from: ``clarity 17.2 dB (its high 17.9 dB)``."""
    parts = []
    for name in fell:
        label, form = _named(name)
        parts.append(f"{label} {form.format(now[name])} (its high {form.format(records[name])})" if name in now
                     else f"{label} could not be measured")  # fmt: skip
    return ", ".join(parts)


def _kept(new: float, old: float, loss: float) -> bool:
    """``new`` no more than ``loss`` under ``old``; a guard only where both could be measured."""
    return not (math.isfinite(new) and math.isfinite(old)) or new >= old - loss


def kept_the_song(new: Heard, old: Heard, words: float = 0.02, onsets: float = 0.1) -> bool:
    """Whether ``new`` keeps the words and the consonants as well as ``old`` (within ``words`` and ``onsets``).
    Hiding the singer heard harder takes on the new voice better, and past a point blurs fast consonants and the
    words with them: a pick that asked only for the voice would choose that."""
    return _kept(new.words, old.words, words) and _kept(new.onsets, old.onsets, onsets)


def better(new: Heard, old: Heard, margin: float = 0.02, clarity_db: float = 1.0, notes: float = 0.02,
           liveliness: float = 0.1) -> bool:  # fmt: skip
    """Whether ``new`` takes on the voice asked for clearly better than ``old`` (by ``margin`` of speaker
    verification, the singer heard counted against it), without sounding worse: no more than ``clarity_db``
    noisier, no more than ``notes`` more of its notes lost, and its tone no more than ``liveliness`` further from
    the real singer's (flatter or wavier; a guard only where both could be measured)."""
    if not all(math.isfinite(v) for v in (new.margin, old.margin, new.clarity_db, old.clarity_db)):
        return False
    alive = (not (math.isfinite(new.liveliness) and math.isfinite(old.liveliness))
             or new.liveliness <= old.liveliness + liveliness)  # fmt: skip
    return (new.margin >= old.margin + margin and new.clarity_db >= old.clarity_db - clarity_db
            and new.notes_lost <= old.notes_lost + notes and alive and kept_the_song(new, old))  # fmt: skip


def sounds_better(new: Heard, old: Heard, clarity_db: float = 0.5, notes: float = 0.02, margin: float = 0.01,
                  liveliness: float = 0.1) -> bool:  # fmt: skip
    """For two samplers of the same weights: whether ``new`` sounds clearly better than ``old`` (``clarity_db``
    clearer, or ``notes`` fewer of its notes lost) and worse in nothing: no more than ``margin`` of voice lost, no
    clarity or notes given up for the other, its tone no further from the take's than ``liveliness``. The voice is
    a guard here, not the aim: a sampler draws the same voice, and :func:`better` (which asks for a better voice)
    would never let a cleaner one be chosen."""
    values = (new.margin, old.margin, new.clarity_db, old.clarity_db, new.notes_lost, old.notes_lost)
    if not all(math.isfinite(v) for v in values):
        return False
    gain = new.clarity_db >= old.clarity_db + clarity_db or new.notes_lost <= old.notes_lost - notes
    alive = (not (math.isfinite(new.liveliness) and math.isfinite(old.liveliness))
             or new.liveliness <= old.liveliness + liveliness)  # fmt: skip
    return (gain and new.margin >= old.margin - margin and new.clarity_db >= old.clarity_db - 0.25
            and new.notes_lost <= old.notes_lost + 0.005 and alive and kept_the_song(new, old))  # fmt: skip


def keeps_more_of_the_song(new: Heard, old: Heard, words: float = 0.01, onsets: float = 0.05, margin: float = 0.01,
                           liveliness: float = 0.1) -> bool:  # fmt: skip
    """For the same weights converting two ways (the singer heard hidden in ``old``, not in ``new``): whether
    ``new`` keeps clearly more of the words (by ``words``) or of the consonants (by ``onsets``) and is worse in
    nothing else: no more than ``margin`` of the voice lost, no clarity or notes given up, its tone no further from
    the take's than ``liveliness``. Without the words and the consonants measured on both, the answer is no."""
    values = (new.words, old.words, new.onsets, old.onsets, new.margin, old.margin, new.clarity_db, old.clarity_db,
              new.notes_lost, old.notes_lost)  # fmt: skip
    if not all(math.isfinite(v) for v in values):
        return False
    gain = new.words >= old.words + words or new.onsets >= old.onsets + onsets
    alive = (not (math.isfinite(new.liveliness) and math.isfinite(old.liveliness))
             or new.liveliness <= old.liveliness + liveliness)  # fmt: skip
    return (gain and new.margin >= old.margin - margin and new.clarity_db >= old.clarity_db - 0.25
            and new.notes_lost <= old.notes_lost + 0.005 and alive and kept_the_song(new, old))  # fmt: skip


__all__ = ["GROUP_LOCK", "LOCKS", "SV_MODEL", "Heard", "Judge", "JudgeUnavailable", "Pair", "against",
           "against_said", "better", "contends", "falls_said", "hear", "heard_from", "highs",
           "keeps_more_of_the_song", "kept_the_song", "measures", "moved", "ratchet", "real_voice", "said",
           "sounds_better", "words_kept"]
