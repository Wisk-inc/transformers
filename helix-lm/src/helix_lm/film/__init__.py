# Copyright 2026 Nathan. Licensed under the Apache License, Version 2.0.
"""
Pinxit Film: anime made the way a studio makes it, from a script to a film with voices.

In progress: so far only the script's data classes are here (:mod:`helix_lm.film.core`). Nothing draws, speaks
or renders yet. What follows is the plan.

An image model draws each character once, in true anime style, and each place once. The drawing of a character is
then a cel that is locked: every shot uses those same pixels, so the character cannot change from frame to frame
or from shot to shot. Only what moves is drawn anew, as cels of its own laid over the first: the mouth, shaped by
the sounds of the voice, and the eyes when they blink. A camera moves over the cels. See ``docs/PINXIT_FILM.md``.
"""

from .core import (
    ANIME_MOUTHS,
    CAMERAS,
    EYES,
    FRAMINGS,
    MOODS,
    MOUTHS,
    TO_ANIME,
    Cue,
    Line,
    Place,
    Role,
    Scene,
    Script,
    Shot,
    Speech,
)

__all__ = ["ANIME_MOUTHS", "CAMERAS", "EYES", "FRAMINGS", "MOODS", "MOUTHS", "TO_ANIME", "Cue", "Line", "Place",
           "Role", "Scene", "Script", "Shot", "Speech"]
