# Copyright 2026 Nathan. Licensed under the Apache License, Version 2.0.
"""
How the new voice sings, set by the person converting a song (2.9.4).

Every control here changes what the model is given or how its sound is drawn; none of them is painted on the
result afterwards. The defaults are what the converter does unasked.

* ``strength``: how hard the new voice is pressed on (the scale of classifier-free guidance on the voice): 0 the
  least, 1 as the model was set up, 2 the most. More is nearer the new voice and, past a point, harsher. Weights
  whose end of training heard them best above 1 are set up at that strength (2.9.7); a strength asked for here
  multiplies it, and the two together never pass 2;
* ``depth``: the voice made bigger and deeper (up to 1) or smaller and brighter (down to -1). The voice sample is
  heard at the speed that moves its formants, within the +-20% that training moved voices by;
* ``breath``: how much of the new voice's own breath and roughness replaces the singer's (0 keeps the singer's);
* ``liveliness``: 0.5 is the sampler the model sounds best with; towards 0 it sings steadier and cleaner, towards 1
  livelier, with more air and more of the flow's variety;
* ``vibrato``: the vibrato's depth: 0 none, 1 as sung, 2 twice as deep;
* ``tune``: pitch correction: 0 as sung, 1 hard snaps to the semitones (the Auto-Tune sound), in between a softer
  pull; ``tune_speed_ms`` is how quickly a corrected note reaches its pitch;
* ``steady``: the pitch tracker's jitter taken off held notes first (on by default).

The model also has ten slider inputs (breathiness, power, warmth and the rest), but training never gave it any,
so they move nothing it learned. They are not offered here.

Where the song's key goes, what becomes of the production on the lead and of the backing vocals, and how loud the
new voice sits are :func:`helix_lm.music.conversion.swap_voice`'s ``key``, ``fx``, ``backing`` and
``vocal_db_above``.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

#: the most the depth control moves a voice's formants: the +-20% (exp 0.18) of the conversion lessons
DEPTH_MOST = 0.18
#: how far liveliness moves the sampler from the one the model sounds best with, at 0 and at 1
LIVELY_SPAN = 0.3
RANGES = {"strength": (0.0, 2.0), "depth": (-1.0, 1.0), "breath": (0.0, 1.0), "liveliness": (0.0, 1.0),
          "vibrato": (0.0, 2.0), "tune": (0.0, 1.0), "tune_speed_ms": (0.0, 500.0)}  # fmt: skip


@dataclass
class VoiceStyle:
    strength: float = 1.0
    depth: float = 0.0
    breath: float = 1.0
    liveliness: float = 0.5
    vibrato: float = 1.0
    tune: float = 0.0
    tune_speed_ms: float = 20.0
    steady: bool = True

    def checked(self) -> VoiceStyle:
        """This style, once every control is a number inside its range (one that is not is an error that says
        which, and what the range is)."""
        for name, (lo, hi) in RANGES.items():
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ValueError(f"{name} is a number from {lo:g} to {hi:g}, not {value!r}")
            if not lo <= float(value) <= hi:
                raise ValueError(f"{name} is from {lo:g} to {hi:g}, not {float(value):g}")
        return self

    def changed(self) -> dict:
        """The controls set to something other than their defaults."""
        plain = VoiceStyle()
        return {k: v for k, v in asdict(self).items() if v != getattr(plain, k)}

    def said(self) -> str:
        changed = self.changed()
        return ", ".join(f"{k} {v:g}" if isinstance(v, float) else f"{k} {v}" for k, v in changed.items()) or "as is"

    def apply(self, converter) -> None:
        """Set ``converter`` up to sing this way. It starts from the settings the converter was loaded with, so a
        second style replaces the first and never adds to it."""
        self.checked()
        plain = getattr(converter, "plain", None)
        if plain is None:
            plain = converter.plain = {"guidance": float(converter.guidance), "temperature": converter.temperature,
                                       "finish_at": float(converter.finish_at),
                                       "texture": float(converter.texture)}  # fmt: skip
        converter.strength = float(self.strength)
        # on the strength the weights convert at unasked (2.9.7: the end of training may save one above 1 with
        # them), and the two together 2 at most. ``plain`` holds the guidance at that strength
        base = float(getattr(converter, "base_strength", 1.0))
        unit = 1.0 + (plain["guidance"] - 1.0) / base
        converter.guidance = 1.0 + (unit - 1.0) * min(2.0, base * float(self.strength))
        lean = (float(self.liveliness) - 0.5) * 2.0 * LIVELY_SPAN
        temperature = plain["temperature"]
        converter.temperature = (min(1.0, max(0.3, temperature + lean)) if isinstance(temperature, (int, float))
                                 else (temperature + lean).clamp(0.3, 1.0))  # fmt: skip
        converter.finish_at = min(1.0, max(0.55, plain["finish_at"] + lean))
        converter.texture = plain["texture"] * float(self.breath)
        converter.depth = float(self.depth)
        converter.vibrato = float(self.vibrato)
        converter.tune, converter.tune_speed_ms = float(self.tune), float(self.tune_speed_ms)
        converter.steady = bool(self.steady)
        converter.sampler_set = True
        converter.style = self


__all__ = ["DEPTH_MOST", "LIVELY_SPAN", "RANGES", "VoiceStyle"]
