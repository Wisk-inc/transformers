# Copyright 2026 Nathan. Licensed under the Apache License, Version 2.0.
"""2.9.7: what a real song showed (TRISTREAM.md section 23), each fix with the fault it mends."""

from __future__ import annotations

import math

import pytest
import torch

from helix_lm.music.key import CLEARLY, long_runs, outside, plan_for_reference, voice_range


def _line(*parts: tuple[float, float, int]) -> torch.Tensor:
    """A pitch track from stretches ``(from Hz, to Hz, frames)``, each gliding evenly in pitch."""
    return torch.cat([torch.logspace(math.log2(a), math.log2(b), n, base=2.0) for a, b, n in parts])


def _the_lead() -> torch.Tensor:
    """A man's lead as the song of 23.1 had it: a twentieth of its sung frames under 123 Hz, a quarter under 139,
    half under 180, three quarters under 207, a twentieth over 279."""
    return _line((110.0, 123.0, 90), (123.0, 139.0, 360), (139.0, 180.0, 450), (180.0, 207.0, 450),
                 (207.0, 279.0, 360), (279.0, 330.0, 90))  # fmt: skip


def _the_voice() -> torch.Tensor:
    """The voice it was shown: ten seconds (25 frames a second) of a man singing held notes high in his voice, 178 to
    287 Hz, with a breath between them (88% voiced, 8.3 semitones from the 5th to the 95th percentile)."""
    notes = [(178.0, 181.0), (196.0, 198.0), (213.0, 215.0), (233.0, 236.0), (287.0, 285.0), (213.0, 212.0)]
    return torch.cat([torch.cat([_line((a, b, 37)), torch.zeros(5)]) for a, b in notes])


def test_a_voice_shown_singing_a_few_high_notes_does_not_send_a_song_up_an_octave():
    """23.1. Until 2.9.7 this lead went up twelve semitones into falsetto: the reference's pitch covers under 9.5
    semitones, so it was read as speech (a voice sings well above where it speaks); and read as sung, the range
    ten seconds show ended above the lower third of the line, so an octave up left a little less of it outside."""
    lead, voice = _the_lead(), _the_voice()
    spread = 12 * math.log2(float(voice[voice > 0].quantile(0.95)) / float(voice[voice > 0].quantile(0.05)))
    assert 7.5 < spread < 9.5 and long_runs(voice) == 1.0  # few notes, each held: sung, whatever its spread
    untold = plan_for_reference(lead, voice, "octave", "auto")
    assert untold["voice"]["kind"] == "sung" and untold["semitones"] == 0
    assert "stays where it is" in untold["how"] and "not clearly better" in untold["how"]
    told = plan_for_reference(lead, voice, "octave", "sung")
    assert told["semitones"] == 0  # the range a short clip shows is half a guess: an octave for a small gain is not
    up = outside(lead, told["voice"], 12.0)
    assert up["cost"] < told["before"]["cost"]  # the octave does leave less outside: that was the old rule's reason
    assert up["cost"] > CLEARLY * told["before"]["cost"]  # and not clearly less: this is the new one's
    # asked for by number, the move is made: the rule is about what is done unasked
    assert plan_for_reference(lead, voice, 12, "auto")["semitones"] == 12


def test_an_octave_that_clearly_helps_is_still_taken():
    """A woman's line for that man's voice, and his line for hers: an octave leaves next to nothing outside."""
    hers = _line((330.0, 392.0, 300), (392.0, 523.0, 600), (523.0, 660.0, 300))
    her_voice = torch.cat([torch.cat([_line((a, a * 1.01, 37)), torch.zeros(5)])
                           for a in (262.0, 294.0, 330.0, 349.0, 440.0, 392.0)])  # an alto  # fmt: skip
    down = plan_for_reference(hers, _the_voice(), "octave", "auto")
    assert down["semitones"] == -12 and down["after"]["cost"] <= CLEARLY * down["before"]["cost"]
    up = plan_for_reference(_the_lead(), her_voice, "octave", "auto")
    assert up["semitones"] == 12 and up["after"]["above"] <= 0.5


def test_long_unbroken_runs_tell_song_from_speech_where_the_spread_cannot():
    held = torch.cat([torch.full((40,), 220.0), torch.zeros(6), torch.full((50,), 247.0)])
    assert long_runs(held) == 1.0
    speech = torch.full((200,), 120.0)
    for i in range(8, 200, 11):  # 0.32 s of sound, 0.12 s without: consonants and pauses
        speech[i : i + 3] = 0.0
    assert long_runs(speech) == 0.0
    assert long_runs(torch.zeros(50)) == 0.0  # nothing voiced: nothing known
    mixed = torch.cat([torch.full((20,), 200.0), torch.zeros(4), torch.full((5,), 200.0)])
    assert long_runs(mixed) == pytest.approx(20 / 25)
    # the same frames at 100 a second are runs of 0.4 and 0.5 s: only the second is long
    assert long_runs(held, frame_rate=100.0) == pytest.approx(50 / 90)
    assert voice_range(speech, "spoken")["known"]
