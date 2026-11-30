# Copyright 2026 Nathan. Licensed under the Apache License, Version 2.0.
"""
What a film is made of, shared by every part of :mod:`helix_lm.film`.

- the script: :class:`Role` (a character), :class:`Place` (a set), :class:`Scene`, :class:`Shot`, :class:`Line`,
  held together by :class:`Script`, which reads and writes JSON;
- a spoken line as sound: :class:`Speech`;
- lip sync: the mouth shapes (:data:`MOUTHS`) and :class:`Cue`, one mouth shape over a stretch of time.

Nothing here draws or makes sound; the other modules do, and they agree on these.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch

# The mouth shapes of lip sync, close to the set animators have used since Preston Blair's charts:
#   rest  closed, neutral (silence)                 mbp   closed, lips pressed (m, b, p)
#   fv    lower lip under the upper teeth (f, v)    cons  a little open, teeth together (s z t d k g n sh ch j y r h)
#   ee    wide and narrow (i as in "see", "sit")    eh    open, mid (e as in "bed", a as in "cat", the "uh" sounds)
#   ah    wide open (a as in "father", "my")        oh    round and open (o as in "go", "law")
#   oo    small and round (u as in "you", w)        l     open with the tongue up (l, th)
MOUTHS = ("rest", "mbp", "fv", "cons", "ee", "eh", "ah", "oh", "oo", "l")
# Japanese TV anime mostly draws three mouths (closed, half open, open): every shape above is one of them.
ANIME_MOUTHS = ("closed", "half", "open")
TO_ANIME = {"rest": "closed", "mbp": "closed", "fv": "half", "cons": "half", "ee": "half", "oo": "half",
            "l": "half", "eh": "open", "ah": "open", "oh": "open"}
EYES = ("open", "half", "closed")

# How a shot frames what it shows.
#   establish  the place alone, no character     wide    whole figures in the place
#   medium     one character from the waist up   close   one character, head and shoulders
#   two        two characters side by side       insert  a thing or a detail (drawn from the shot's action)
FRAMINGS = ("establish", "wide", "medium", "close", "two", "insert")
CAMERAS = ("static", "push", "pull", "pan-left", "pan-right", "tilt-up", "tilt-down", "shake")
MOODS = ("neutral", "happy", "sad", "angry", "afraid", "surprised", "whisper", "shout")

WORDS_A_SECOND = 2.6           # an unhurried spoken line, for timing a script before its voices exist


@dataclass
class Line:
    """One thing said: ``who`` (a role's name, "" for a narrator), the ``text``, the ``mood`` it is said in (one of
    :data:`MOODS`), and the ``pause`` in seconds after it."""

    who: str
    text: str
    mood: str = "neutral"
    pause: float = 0.35

    def seconds(self) -> float:
        """About how long it takes to say, before a voice has said it."""
        return max(0.6, len(self.text.split()) / WORDS_A_SECOND) + self.pause


@dataclass
class Shot:
    """One shot: its ``framing`` (:data:`FRAMINGS`), ``who`` is on screen (role names, left to right), the
    ``lines`` said during it, the ``action`` (what happens, in words: also what an insert shows), the ``camera``
    move (:data:`CAMERAS`), the effects over it (``fx``, names of :mod:`helix_lm.film.fx`), a ``pose`` for the
    character in front ("arms crossed, smiling"; "" for the role's usual drawing), and its length in ``seconds``
    (None: as long as its lines, or 3 seconds when nobody speaks)."""

    framing: str = "medium"
    who: list = field(default_factory=list)
    lines: list = field(default_factory=list)
    action: str = ""
    camera: str = "static"
    fx: list = field(default_factory=list)
    pose: str = ""
    seconds: float | None = None

    def length(self) -> float:
        if self.seconds is not None:
            return float(self.seconds)
        said = sum(line.seconds() for line in self.lines)
        return said + 0.4 if said else 3.0


@dataclass
class Scene:
    """A run of shots in one ``place`` (a key of :attr:`Script.places`) at one ``time`` ("day", "dusk", "night"),
    with a ``mood`` in words and the sound of the place under it (``ambience``: "wind", "room", "rain", "night",
    "crowd", "" for none)."""

    place: str
    time: str = "day"
    mood: str = ""
    ambience: str = ""
    shots: list = field(default_factory=list)


@dataclass
class Role:
    """A character: the ``name``, the ``look`` in words (what the artist draws: age, hair, eyes, clothes), who
    they are (``about``, for the writer), and the ``voice`` (a dict the voice provider reads: for example
    ``{"voice": "English_expressive_narrator", "speed": 1.0, "pitch": 0}``, or ``{"describe": "a calm young
    man"}``)."""

    name: str
    look: str = ""
    about: str = ""
    voice: dict = field(default_factory=dict)


@dataclass
class Place:
    """A set: the ``name`` and the ``look`` in words (what the background painter draws)."""

    name: str
    look: str = ""


@dataclass
class Script:
    """A whole film on paper: the ``title``, the ``style`` (a name of :data:`helix_lm.film.artist.STYLES` or words),
    the ``roles`` and ``places`` by key, and the ``scenes`` in order."""

    title: str = ""
    style: str = "shonen"
    language: str = "en"
    roles: dict = field(default_factory=dict)
    places: dict = field(default_factory=dict)
    scenes: list = field(default_factory=list)

    def shots(self):
        """Every shot in order, as ``(scene number, shot number, scene, shot)``."""
        for i, scene in enumerate(self.scenes):
            for j, shot in enumerate(scene.shots):
                yield i, j, scene, shot

    def seconds(self) -> float:
        """About how long the film runs, from the lines and the shots' lengths."""
        return sum(shot.length() for _, _, _, shot in self.shots())

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=1, ensure_ascii=False)

    @classmethod
    def from_json(cls, text: str) -> Script:
        data = json.loads(text)
        script = cls(data.get("title", ""), data.get("style", "shonen"), data.get("language", "en"))
        script.roles = {key: Role(**role) for key, role in (data.get("roles") or {}).items()}
        script.places = {key: Place(**place) for key, place in (data.get("places") or {}).items()}
        for scene in data.get("scenes") or []:
            shots = []
            for shot in scene.get("shots") or []:
                lines = [Line(**line) for line in shot.get("lines") or []]
                shots.append(Shot(**{**shot, "lines": lines}))
            script.scenes.append(Scene(**{**scene, "shots": shots}))
        return script

    def save(self, path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json(), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path) -> Script:
        return cls.from_json(Path(path).read_text(encoding="utf-8"))


@dataclass
class Speech:
    """A line as sound: ``wave (N,)`` float32 in -1..1 (one channel) at ``rate`` samples a second, the ``text``
    said, and when a provider tells them, when each word falls (``words``: ``[(word, start, end)]`` in seconds)
    and each sound (``phones``: ``[(phone, start, end)]``)."""

    wave: torch.Tensor
    rate: int
    text: str = ""
    words: list | None = None
    phones: list | None = None

    @property
    def seconds(self) -> float:
        return float(self.wave.shape[-1]) / float(self.rate)


@dataclass
class Cue:
    """One mouth shape (a name of :data:`MOUTHS`) from ``start`` to ``end``, in seconds."""

    start: float
    end: float
    mouth: str


__all__ = ["ANIME_MOUTHS", "CAMERAS", "EYES", "FRAMINGS", "MOODS", "MOUTHS", "TO_ANIME", "WORDS_A_SECOND", "Cue",
           "Line", "Place", "Role", "Scene", "Script", "Shot", "Speech"]
