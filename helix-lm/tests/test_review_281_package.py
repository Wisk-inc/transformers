# Copyright 2026 Nathan. Licensed under the Apache License, Version 2.0.
"""What the 2.8.1 review found in the package and its command line. Each of these failed on 2.8.0."""

import importlib.resources
import json
import math
from types import SimpleNamespace

import pytest
import torch

import helix_lm.cli as cli
from helix_lm.music import conversion, data


# ------------------------------------------------------------------------------------------------ the CLI --
@pytest.fixture
def parsed(monkeypatch):
    seen = {}
    for name in ("cmd_train", "cmd_sft", "cmd_tristream"):
        monkeypatch.setattr(cli, name, lambda args: seen.update(vars(args)))
    return seen


def test_the_documented_train_command_line_parses(parsed):
    # README: helix train --size a-1b --optimizer muon --mup --reweight-strength 1 --data /data/corx --out ...
    assert cli.main(["train", "--size", "a-1b", "--optimizer", "muon", "--mup", "--out", "/r"]) == 0
    assert parsed["train_args"] == ["--size", "a-1b", "--optimizer", "muon", "--mup", "--out", "/r"]


def test_the_documented_sft_command_lines_parse(parsed):
    assert cli.main(["sft", "prepare", "--data", "/d"]) == 0 and parsed["data"] == "/d"        # README line 427
    assert cli.main(["sft", "train", "--data", "/d", "--", "--size", "1b", "--hours", "2"]) == 0  # README 428
    assert parsed["action"] == "train" and parsed["train_args"] == ["--size", "1b", "--hours", "2"]


def test_the_tristream_demo_uses_the_options_given_after_it(parsed):
    assert cli.main(["tristream", "demo", "--steps", "2", "--size", "ts-300m", "--seed", "3"]) == 0
    assert (parsed["steps"], parsed["size"], parsed["seed"]) == (2, "ts-300m", 3)
    assert cli.main(["tristream", "molab", "--root", "/x", "--stage", "eta"]) == 0   # still passed through
    assert parsed["molab_args"] == ["--root", "/x", "--stage", "eta"]


# ------------------------------------------------------------------------------------- the voice prompt --
class _Codec:
    config = SimpleNamespace(frame_rate=50.0)

    def parameters(self):
        return iter([torch.zeros(1)])

    def listen(self, wave):
        n = wave.shape[-1] // 480
        return wave[..., : n * 480].reshape(wave.shape[0], n, 480)[..., :8]

    def content(self, wave, frames):
        return torch.zeros(frames.shape[:2], dtype=torch.long)

    def energy(self, frames):
        return frames.pow(2).mean(-1)


def test_a_reused_converter_does_not_hand_one_reference_the_voice_prompt_of_another():
    converter = conversion.Converter(model=SimpleNamespace(config=SimpleNamespace(prompt_seconds=1.0)),
                                     codec=_Codec())
    t = torch.arange(48000) / 24000

    def pitch_of(prompt):
        return float(prompt["prompt_f0"][prompt["prompt_f0"] > 0].median())

    # one buffer the caller fills with each new reference: the same object, so the same id(), another voice
    buffer = 0.5 * torch.sin(2 * math.pi * 110.0 * t)
    assert pitch_of(converter.voice_prompt(buffer, 24000)) == pytest.approx(110.0, rel=0.05)
    buffer.copy_(0.5 * torch.sin(2 * math.pi * 440.0 * t))
    assert pitch_of(converter.voice_prompt(buffer, 24000)) == pytest.approx(440.0, rel=0.05)

    # and what swap_voice does: the converter is handed a temporary made in the call (cleaned, a channel mean),
    # freed when the call returns, whose address the next call's temporary takes (CPython reuses it)
    references = {hz: 0.5 * torch.sin(2 * math.pi * hz * t) for hz in (220.0, 330.0, 165.0)}

    def swap_like(reference):
        cleaned = reference * 0.9
        return pitch_of(converter.voice_prompt(cleaned, 24000))

    for hz, reference in references.items():
        assert swap_like(reference) == pytest.approx(hz, rel=0.05)


# --------------------------------------------------------------------------------- the prepared pitch --
def test_a_clip_record_from_an_older_pitch_tracker_is_measured_again(tmp_path):
    from helix_lm.audio.data import synthetic_voice, write_wave

    uploads, out = tmp_path / "uploads", tmp_path / "prepared"
    uploads.mkdir()
    write_wave(uploads / "a.wav", synthetic_voice(1.5, 24000, f0=110.0), 24000)
    data.prepare_uploads([uploads], out, analysis=False, log=lambda *_: None)
    # what a 2.7 run that stopped after this clip leaves: its record (no tracker named in it), an old pitch file
    record = out / "a.record.json"
    stamped = json.loads(record.read_text())
    stamped.pop("pitch_tracker", None)
    record.write_text(json.dumps(stamped))
    torch.save(torch.full((40,), 220.0), out / "a.f0.pt")                 # the octave the 2.7 tracker read
    (out / "manifest.json").unlink()
    manifest = data.prepare_uploads([uploads], out, analysis=False, log=lambda *_: None)
    assert manifest["pitch_tracker"] == data.PITCH_TRACKER
    f0 = torch.load(out / "a.f0.pt")
    assert float(f0[f0 > 0].median()) == pytest.approx(110.0, rel=0.05)  # measured by the tracker it claims


# ------------------------------------------------------------------------------------------- the wheel --
def test_the_package_ships_its_py_typed_marker():
    # pyproject.toml classifies the package "Typing :: Typed"; PEP 561 needs the marker for that to count
    assert importlib.resources.files("helix_lm").joinpath("py.typed").is_file()
