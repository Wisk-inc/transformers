"""2.9.8: what a review of 2.9.7 by the owner found, and what was built for it.

The lock keeps weights only when nothing falls. Weights with a much better voice and a little less of one other
measure were turned away and gone at the next save, so nobody could choose them: they are kept as the contender."""

import json
import math

import pytest
import torch
from test_review_297 import (
    SR,
    _heard,
    _mark_of,
    _one_judge,
    _pick,
    _run_with_a_model,
    _scripted_hear,
    _voice,
    _weights,
)


# ------------------------------------------------------------- the contender: what the lock turns away --
def test_weights_contend_with_a_clearly_better_voice_and_bounded_losses_elsewhere():
    from helix_lm.music.listen import contends, measures, moved

    held = measures(_heard())
    def heard(**how):
        return measures(_heard(**how))

    better_voice = heard(voice=0.85, clarity=17.2)             # the voice far better, 0.7 dB of clarity given up
    assert moved(better_voice, held)[0] == ["clarity_db"]      # the lock turns it away
    assert contends(better_voice, held)                        # and it is worth keeping beside the locked weights
    assert contends(heard(voice=0.77, clarity=16.95), held)    # just inside: +0.03 of voice, 0.95 dB of clarity
    # no clear gain in voice: nothing to keep it for
    assert not contends(heard(voice=0.75), held) and not contends(heard(clarity=18.5), held)
    # a better voice bought with too much of something else (the bounds of the pick before the lock, 2.9.6)
    assert not contends(heard(voice=0.85, clarity=16.7), held)   # 1.2 dB of clarity
    assert not contends(heard(voice=0.85, words=0.84), held)     # 0.03 of the words
    assert not contends(heard(voice=0.85, onsets=0.80), held)    # 0.13 of the consonants
    assert not contends(heard(voice=0.85, lost=0.065), held)     # 2.6% more of the notes lost
    assert not contends(heard(voice=0.85, tone=0.35), held)      # the tone 0.15 further from the take's
    # the voice and the clarity must be measured on both sides; the other bounds guard where both were measured
    assert not contends({k: v for k, v in better_voice.items() if k != "margin"}, held)
    assert not contends(better_voice, {k: v for k, v in held.items() if k != "clarity_db"})
    assert contends({k: v for k, v in better_voice.items() if k != "words"}, held)
    assert not contends({**better_voice, "margin": math.nan}, held)


def test_the_end_of_training_keeps_the_best_weights_it_turned_away_beside_the_ones_it_hands_on(tmp_path, monkeypatch):
    import helix_lm.scripts.tristream_molab as molab

    monkeypatch.setenv("HELIX_SESSION_HOURS", "0")
    monkeypatch.setenv("HELIX_LISTEN_JUDGE", "encoder")
    said = []
    monkeypatch.setattr(molab, "log", lambda *parts: said.append(" ".join(map(str, parts))))
    root = _run_with_a_model(tmp_path)
    run = root / "runs" / "ts-tiny"
    _weights(root, "voice.pt", 40, mark=1)   # the weights handed on before
    _weights(root, "best.pt", 60, mark=2)    # a far better voice, 0.7 dB of clarity given up
    _weights(root, "latest.pt", 70, mark=3)  # a better voice still, and the words blurred
    plain = (None, None, None)
    heard_as = []
    _scripted_hear(monkeypatch, {(1, *plain): _heard(), (2, *plain): _heard(voice=0.85, clarity=17.2),
                                 (3, *plain): _heard(voice=0.90, words=0.80)}, heard_as)  # fmt: skip
    _pick(root)
    text = "\n".join(said)
    # what is handed on is still the weights that hold every high
    assert _mark_of(run / "best.pt") == 1 and (run / "best.pt").samefile(run / "voice.pt"), text
    # and the best of the ones turned away is kept beside them: the better voice with bounded losses, not the one
    # that blurs the words
    assert _mark_of(run / "contender.pt") == 2, text
    side = json.loads((run / "contender.json").read_text())
    assert side["step"] == 60 and side["picked"] == "contender" and side["contends"] is True
    assert side["heard"]["voice"] == pytest.approx(0.85) and side["fell"] == ["clarity_db"]
    assert side["against"]["step"] == 40 and side["against"]["records"]["clarity_db"] == pytest.approx(17.9)
    assert "contender.pt is step 60: margin +0.550 (the weights handed on margin +0.440)" in text, text
    assert "under the locked highs in clarity 17.2 dB (its high 17.9 dB)" in text and "is not handed on" in text
    verdict = json.loads((root / "eval" / "pick.json").read_text())
    assert verdict["kept"] == "locked" and verdict["contender"]["step"] == 60
    assert verdict["contender"]["from"] == "best.pt" and verdict["contender"]["fell"] == ["clarity_db"]
    # it is one of the run's checkpoint files: it goes to the Hub with the others
    files = dict(molab.checkpoint_files(root, "ts-tiny"))
    assert files[run / "contender.pt"] == "checkpoints/runs/ts-tiny/contender.pt"

    # weights that take on the voice better again, within the bounds, take the contender's place
    _weights(root, "latest.pt", 90, mark=4)
    said.clear()
    heard_as.clear()
    _scripted_hear(monkeypatch, {(1, *plain): _heard(), (4, *plain): _heard(voice=0.89, clarity=17.0)}, heard_as)
    _pick(root)
    assert _mark_of(run / "best.pt") == 1 and _mark_of(run / "contender.pt") == 4, "\n".join(said)
    # the contender kept before was heard the same way then: its numbers are read, it is not converted again
    assert [key[0] for key in heard_as[:2]] == [1, 4] and 2 not in [key[0] for key in heard_as]
    assert json.loads((run / "contender.json").read_text())["step"] == 90

    # weights that hold every high and raise the voice past the contender are handed on, and the contender is
    # said to be behind them (its file stays: nothing is deleted by a pick)
    _weights(root, "latest.pt", 110, mark=5)
    said.clear()
    _scripted_hear(monkeypatch, {(1, *plain): _heard(), (5, *plain): _heard(voice=0.90, clarity=18.0)}, heard_as)
    _pick(root)
    text = "\n".join(said)
    assert _mark_of(run / "best.pt") == 5, text
    assert "contender.pt (step 90) no longer takes on the voice clearly better than the weights handed on" in text
    assert json.loads((run / "contender.json").read_text())["contends"] is False
    assert json.loads((root / "eval" / "pick.json").read_text())["contender"] is None


def _a_run_handed_on(tmp_path, monkeypatch):
    """A run that ended once, as 2.9.6 left it: best.pt (marked 1) and the train marker, nothing locked.
    ``(root, train, said, base)``: ``train(hours, *more)`` goes on with it."""
    import os

    os.environ.setdefault("HELIX_TINY_PRETRAINED", "1")
    os.environ.setdefault("HELIX_ALLOW_CPU", "1")
    import helix_lm.music.listen as listen
    import helix_lm.scripts.tristream_molab as molab
    from helix_lm.audio import MelCodec
    from helix_lm.audio.data import write_wave

    monkeypatch.setenv("HELIX_LISTEN_JUDGE", "encoder")
    monkeypatch.setenv("HELIX_SESSION_HOURS", "0")
    monkeypatch.setattr(molab, "SAVE_SECONDS", 0.0)  # a checkpoint, and so a listening, after every step
    _one_judge(monkeypatch)
    said = []
    monkeypatch.setattr(molab, "log", lambda *parts: said.append(" ".join(map(str, parts))))
    root = tmp_path / "run"
    codec = MelCodec.tiny(64)
    molab.save_checkpoint({**codec.state(), "step": 1, "hours": 0.0}, root / "codec" / "codec.pt")
    folder = root / "prepared" / "raw_vocalset"
    folder.mkdir(parents=True)
    clips = []
    for k, singer in enumerate(("f2", "f8", "m3", "m1")):  # three the model is never taught, one it is
        for i, technique in enumerate(("belting", "plain")):
            stem = f"{singer}_take{i}_{technique}"
            write_wave(folder / f"{stem}.vocal.wav", _voice(150.0 + 40 * k + 20 * i, seed=len(clips)), SR)
            clips.append({"path": f"FULL/{singer}/{technique}/{stem}.wav", "accepted": True,
                          "tags": {"singer": f"vocalset/{singer}", "technique": technique, "f0_high": 300.0,
                                   "f0_low": 150.0, "accent": "unknown", "domain": "singing"}})  # fmt: skip
    (folder / "manifest.json").write_text(json.dumps({"clips": clips}))
    for stage in ("setup", "check", "data", "prepare", "codec", "refiner", "air", "teacher"):
        molab.mark(root, stage)

    def train(hours, *more):
        return molab.main(["--root", str(root), "--hf-repo", "", "--emilia-hours", "0", "--allow-cpu", "--size",
                           "ts-tiny", "--batch", "2", "--loader-mode", "thread", "--loader-workers", "1",
                           "--backend", "pretrained", "--codec-hours", "0", "--refiner-hours", "0",
                           "--clip-seconds", "2", "--train-hours", str(hours), "--val-clips", "2",
                           "--patience-hours", "0", "--stage", "train", *more])  # fmt: skip

    base = _heard()
    monkeypatch.setattr(listen, "hear", lambda converter, pairs, sample_rate, judge, keep=None: base)
    assert train(0.002, "--listen-hours", "0") == 0, "\n".join(said[-20:])
    run = root / "runs" / "ts-tiny"
    _weights(root, "best.pt", molab.checkpoint_meta(run / "best.pt")["step"], mark=1)
    for name in ("voice.pt", "voice.json"):
        (run / name).unlink()
    (root / "eval" / "listen.json").unlink()
    said.clear()
    return root, train, said, base


def test_training_keeps_the_best_weights_the_lock_turned_away_as_the_contender(tmp_path, monkeypatch):
    import helix_lm.music.listen as listen

    root, train, said, base = _a_run_handed_on(tmp_path, monkeypatch)
    run = root / "runs" / "ts-tiny"
    later = iter([_heard(voice=0.85, clarity=17.2),   # far better voice, 0.7 dB of clarity: turned away, contends
                  _heard(voice=0.83, clarity=17.2),   # contends too, with less voice: the first one stays
                  _heard(voice=0.90, clarity=17.0)])  # more voice again, within the bounds: takes its place
    after = _heard(voice=0.92, words=0.80)            # then the words blur: never a contender
    seen: dict = {}

    def hear(converter, pairs, sample_rate, judge, keep=None):
        weights = converter.model.state_dict()
        if abs(float(next(iter(weights.values())).view(-1)[0]) - 1.0) < 1e-6:
            return base                                 # the weights handed on (marked 1)
        which = round(sum(float(value.double().sum()) for value in weights.values()), 9)
        if which not in seen:                           # the same weights are heard the same way every time
            seen[which] = next(later, after)
        return seen[which]

    monkeypatch.setattr(listen, "hear", hear)
    assert train(0.008, "--listen-hours", "0.000001") == 0, "\n".join(said[-20:])
    text = "\n".join(said)
    during = [e for e in json.loads((root / "eval" / "listen.json").read_text())["heard"]
              if e["what"] == "the averaged weights"]  # fmt: skip
    assert not any(e["kept"] for e in during), text  # the lock keeps none of them
    # (the averaged weights move every few steps, so several listenings in a row hear the same ones)
    voices = [round(e["heard"]["voice"], 2) for e in during]
    assert voices[0] == 0.85 and 0.83 in voices and 0.90 in voices and 0.92 in voices, voices
    chosen = [e for e in during if e.get("contender")]
    # the first weights that contend are kept; ones with less voice do not take their place; ones with more do; and
    # weights that blur the words never contend, however much voice they have
    assert [round(e["heard"]["voice"], 2) for e in chosen] == [0.85, 0.90], text
    assert chosen[0]["step"] == during[0]["step"] and chosen[1]["step"] == during[voices.index(0.90)]["step"]
    assert "kept as contender.pt, beside voice.pt. They are not handed on; they are there to choose" in text, text
    assert "take on the voice clearly better (margin +0.550, the locked margin +0.440)" in text, text
    # what the stage hands on is the locked weights, untouched; the contender is the weights heard as 0.90
    assert _mark_of(run / "best.pt") == 1 and (run / "best.pt").samefile(run / "voice.pt")
    side = json.loads((run / "contender.json").read_text())
    assert side["step"] == chosen[1]["step"] and side["heard"]["voice"] == pytest.approx(0.90)
    assert side["contends"] is True and side["fell"] == ["clarity_db"]
    verdict = json.loads((root / "eval" / "pick.json").read_text())
    assert verdict["kept"] == "locked" and verdict["contender"]["step"] == chosen[1]["step"]


def test_the_head_to_head_hears_the_contender_beside_the_model_and_the_published_converter(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import helix_lm.scripts.tristream_molab as molab

    monkeypatch.setenv("HELIX_TINY_PRETRAINED", "1")
    monkeypatch.setenv("HELIX_LISTEN_JUDGE", "encoder")
    said = []
    monkeypatch.setattr(molab, "log", lambda *parts: said.append(" ".join(map(str, parts))))
    root = _run_with_a_model(tmp_path)
    run = root / "runs" / "ts-tiny"
    args = SimpleNamespace(size="ts-tiny", sample_rate=SR)
    molab.head_to_head(args, root, torch.device("cpu"))
    assert "contender" not in json.loads((root / "eval" / "head_to_head.json").read_text())  # there is none
    _weights(root, "contender.pt", 50, mark=7, picked="contender")
    said.clear()
    results = molab.head_to_head(args, root, torch.device("cpu"))
    saved = json.loads((root / "eval" / "head_to_head.json").read_text())
    assert saved["contender"]["pairs"] == saved["tristream"]["pairs"] > 0 and "contender" in saved["rows"]
    assert "contender" in results["held-out singers"]
    assert any(line.startswith("[head-to-head] TriStream's contender.pt (not handed on) on ") for line in said), said
    # every converter's voice is also given against the very clip that showed it, as published results measure it
    for side in ("tristream", "soulx_singer_svc", "contender"):
        assert math.isfinite(saved[side]["voice_shown"]) and "voice_shown" in saved["rows"][side][0]
    assert any("against the clip shown, as published results measure it" in line for line in said), said
    # and each measure is held to the owner's bar: 1.01 times the published converter's, or better
    bar = saved["bar"]
    assert bar["bar"] == 1.01 and set(bar["met"]) | set(bar["missed"]) == set(bar["measures"])
    assert {"voice", "words", "clarity_db", "notes_lost", "voice_shown"} <= set(bar["measures"])
    assert any(line.startswith("[head-to-head] TriStream against SoulX-Singer-SVC on ") and "measures at 1.01 times "
               "or better" in line for line in said), said  # fmt: skip
    assert any(line.startswith("[head-to-head] the contender against SoulX-Singer-SVC: ") for line in said)
    # one the weights handed on have passed is not heard again
    molab.write_json(run / "contender.json", {**molab.checkpoint_meta(run / "contender.pt"), "contends": False})
    molab.head_to_head(args, root, torch.device("cpu"))
    assert "contender" not in json.loads((root / "eval" / "head_to_head.json").read_text())


# ------------------------------------------------- the voice as published results measure it (against the prompt) --
def test_the_voice_is_also_heard_against_the_clip_shown_and_that_number_is_not_locked():
    """SoulX-Singer-Eval's speaker similarity is the result against the prompt (``prompt_gen_cos_sim``, the same
    WavLM model). Until 2.9.8 only the harder number was heard: the result against another take of the singer."""
    from helix_lm.music.listen import LOCKS, Pair, hear, heard_from, measures

    class Judge:
        name = "a judge"

        def similarity(self, a, b, sample_rate):  # the two sounds' first samples say what it hears
            return round(float(a.reshape(-1)[0]) * float(b.reshape(-1)[0]), 6)

    class Converter:
        codec = type("Codec", (), {"config": type("Config", (), {"frame_rate": 93.75})()})()

        def embed(self, reference, sample_rate):
            return None

        def convert(self, source, f0, speaker, sample_rate, reference=None):
            made = _voice(220.0, seconds=1.0, seed=3)
            made[0] = 0.5                                     # what the judge hears of the result
            return made, "made"

    def clip(first, f0=220.0, seed=0):
        wave = _voice(f0, seconds=1.0, seed=seed)
        wave[0] = first
        return wave

    pairs = [Pair(clip(0.2), clip(0.8, 250.0, 1), clip(0.6, 250.0, 2), "a as b", "female")]
    heard = hear(Converter(), pairs, SR, Judge())
    assert heard.voice == pytest.approx(0.5 * 0.6) and heard.voice_shown == pytest.approx(0.5 * 0.8)
    assert heard.old_voice == pytest.approx(0.5 * 0.2) and heard.rows[0]["voice_shown"] == pytest.approx(0.4)
    assert "against the clip shown, as published results measure it, 0.400" in heard.said()
    assert "voice_shown" not in measures(heard) and "voice_shown" not in LOCKS  # said, never locked
    assert heard.of("female").voice_shown == pytest.approx(0.4)
    # a listening made before 2.9.8 has no such number, and says none
    old = heard_from([{k: v for k, v in heard.rows[0].items() if k != "voice_shown"}])
    assert math.isnan(old.voice_shown) and "against the clip shown" not in old.said()


# --------------------------------------------------- the check asks each set where it is kept (2.9.8) --
def _check(tmp_path, monkeypatch, files, *more, skip=()):
    """The check stage with the licensed sets asked for and nothing on the disk; ``files(repo)`` stands in for
    the Hub's list of a set's files and Zenodo answers. Returns ``(exit code, what was logged)``."""
    import helix_lm.scripts.tristream_molab as molab

    for name, value in (("HELIX_SESSION_HOURS", "0"), ("HELIX_SKIP_DISK_CHECK", "1"), ("HELIX_ALLOW_CPU", "1"),
                        ("HELIX_LISTEN_JUDGE", "encoder")):  # fmt: skip
        monkeypatch.setenv(name, value)
    said = []
    monkeypatch.setattr(molab, "log", lambda *parts: said.append(" ".join(map(str, parts))))
    monkeypatch.setattr(molab, "zenodo_files", lambda record: [
        {"name": "a.zip", "size": 10, "url": "http://x/a.zip", "checksum": "", "licence": "cc-by-nc-4.0"}])
    monkeypatch.setattr(molab, "first_bytes", lambda url: (4096, 1.0))
    monkeypatch.setattr(molab, "hub_set_files", files)
    # (2.9.9's two sets are asked of Google Drive, which answers here: test_review_299 has what happens when not)
    sizes = {info["drive"]: info["bytes"] for info in molab.NONCOMMERCIAL_SOURCES.values() if "drive" in info}
    monkeypatch.setattr(molab, "drive_answers", lambda file_id: sizes[file_id])
    code = molab.main(["--root", str(tmp_path), "--hf-repo", "", "--emilia-hours", "0", "--skip", "vocalset",
                       "slakh2100", *skip, "--size", "ts-tiny", "--teacher", "none", "--backend", "own",
                       "--stage", "check", "--no-rehearsal", "--train-on-noncommercial", "--retries", "0",
                       *more])  # fmt: skip
    return code, "\n".join(said)


def test_the_check_asks_the_hub_for_a_set_that_is_kept_there(tmp_path, monkeypatch):
    # 2.9.7 asked Zenodo for GTSinger's record. The set is on the Hub and has none: a KeyError, and every run told
    # to train on the licensed sets stopped at its check before it trained (found on 2026-12-06, before a paid run)
    asked = []

    def files(repo):
        asked.append(repo)
        return _listed(repo)

    code, text = _check(tmp_path, monkeypatch, files)
    assert code == 0, text[-2000:]
    assert "AaronZ345/GTSinger" in asked and "check: gtsinger answers (1 files listed" in text
    assert "check: esmuc answers" in text and "check: passed" in text
    assert (tmp_path / "markers" / "check").exists()
    # the ACE sets (2.9.8) are asked for too: their train shards are what counts as their sound
    assert {"espnet/ace-opencpop-segments", "espnet/ace-kising-segments"} <= set(asked)
    assert "check: ace-opencpop answers (2 files listed" in text and "check: ace-kising answers" in text


def _listed(repo):
    """What the Hub lists for a set: GTSinger's takes, or an ACE set's shards (two of them its train split)."""
    if "ace-" in repo:
        return ["data/train-00000-of-00002.parquet", "data/train-00001-of-00002.parquet",
                "data/test-00000-of-00001.parquet"]  # fmt: skip
    return ["English/EN-Alto-1/Breathy/song/Breathy_Group/0000.wav"]


def test_a_set_the_hub_does_not_hand_out_stops_the_check_with_what_to_do(tmp_path, monkeypatch):
    def refused(repo):
        raise PermissionError("403 Forbidden")

    code, text = _check(tmp_path / "a", monkeypatch, refused)
    assert code == 2 and not (tmp_path / "a" / "markers" / "check").exists()
    assert "gtsinger (huggingface.co/datasets/AaronZ345/GTSinger)" in text and "--skip gtsinger" in text
    # a list with no sound in it is not an answer either
    code, text = _check(tmp_path / "b", monkeypatch, lambda repo: [])
    assert code == 2 and "no sound file is listed in it" in text
    # and a set that is skipped is not asked for, nor the ACE sets when no hours of them are
    asked = []
    code, text = _check(tmp_path / "c", monkeypatch, lambda repo: asked.append(repo) or [], "--ace-hours", "0",
                        skip=["gtsinger"])  # fmt: skip
    assert code == 0 and not asked, text[-1500:]
    # an ACE set with no train shard listed, and a machine without the library that reads its shards
    code, text = _check(tmp_path / "d", monkeypatch,
                        lambda repo: ["data/test-00000-of-00001.parquet"] if "ace-" in repo else _listed(repo))
    assert code == 2 and "ace-kising (huggingface.co/datasets/espnet/ace-kising-segments)" in text
    import sys

    monkeypatch.setitem(sys.modules, "pyarrow", None)
    code, text = _check(tmp_path / "e", monkeypatch, _listed)
    assert code == 2 and "pip install pyarrow, or pass --ace-hours 0" in text


# ------------------------------------------- the ACE sets: more voices, each singing the same phrases --
def test_an_ace_phrase_is_named_by_its_singer_its_song_and_its_number():
    import helix_lm.scripts.tristream_molab as molab

    assert molab.ace_segment("ace-opencpop", "acesinger_7#2001000012") == ("s07", "2001", 12)
    assert molab.ace_segment("ace-opencpop", "acesinger_30#2099003712") == ("s30", "2099", 3712)
    assert molab.ace_segment("ace-kising", "kising_hiragi-yuki_421_003") == ("hiragi-yuki", "421", 3)
    assert molab.ace_segment("ace-kising", "kising_Some Name_442_036") == ("some-name", "442", 36)
    for odd in ("acesinger_7#200100001", "acesinger_x#2001000012", "", "kising_421_003"):
        assert molab.ace_segment("ace-opencpop", odd) is None
    assert molab.ace_segment("ace-kising", "kising__421_003") is None
    name = molab.ace_take_name("aceo", "s07", "2001", [12, 13, 14])
    assert name == "aceo-s07__2001-000012-000014-3.flac"
    assert molab.ace_singer(name) == "ace-opencpop/s07"
    assert molab.ace_singer("acek-hiragi-yuki__421-000003-000005-3.flac") == "ace-kising/hiragi-yuki"
    # what a take sings is one word for every voice that sings it, and for its prepared file too
    assert molab.same_phrases(name) == "aceo:2001-000012-000014-3"
    assert molab.same_phrases("prepared/raw_ace-opencpop/aceo-s19__2001-000012-000014-3.vocal.wav") == \
        molab.same_phrases(name)  # fmt: skip
    assert molab.same_phrases("aceo-s07__2001-000012-000013-2.flac") != molab.same_phrases(name)   # a phrase short
    assert molab.same_phrases("EN-Alto-1_breathy_1a2b3c4d_0003.wav") == ""
    assert molab.same_phrases("f1_arpeggios__belt.wav") == ""   # two underscores in another set's name
    # the hours asked for keep the same takes in every voice, and more hours keep every take fewer hours kept
    assert molab.ace_share(0) == 0.0 and molab.ace_share(149) == 1.0 and molab.ace_share(1e6) == 1.0
    assert abs(molab.ace_share(45) - 45 / 149) < 1e-9
    assert molab.ace_share(2) == molab.ace_share(10) > 0   # a few hours are taken as ten: each voice needs takes
    groups = [("ace-opencpop", f"{2001 + i % 90}", i) for i in range(4000)]
    small = {g for g in groups if molab.ace_kept(*g, molab.ace_share(45))}
    large = {g for g in groups if molab.ace_kept(*g, molab.ace_share(90))}
    assert small < large and 0.27 < len(small) / len(groups) < 0.33
    assert all(molab.ace_kept(*g, 1.0) for g in groups) and not any(molab.ace_kept(*g, 0.0) for g in groups)


def test_the_phrases_of_one_song_are_joined_into_takes_that_every_voice_has_alike():
    import helix_lm.scripts.tristream_molab as molab

    def rows(singer, numbers, song="2001"):
        return [(f"acesinger_{singer}#{song}{n:06d}", f"{singer}:{n}".encode()) for n in numbers]

    # a voice that has every phrase: 1-2, 3-5, 6-8, and a new song starts a new take
    whole = [*rows(1, range(1, 9)), *rows(1, [9, 10], "2002")]
    takes = list(molab.ace_takes(whole, "ace-opencpop", 1.0))
    assert [t for t, _ in takes] == ["aceo-s01__2001-000001-000002-2.flac", "aceo-s01__2001-000003-000005-3.flac",
                                     "aceo-s01__2001-000006-000008-3.flac",
                                     "aceo-s01__2002-000009-000010-2.flac"]  # fmt: skip
    assert takes[1][1] == [b"1:3", b"1:4", b"1:5"]
    # a voice that lacks phrase 4, and one whose phrase 7 is empty: those takes are named apart, the rest alike
    other = list(molab.ace_takes([*rows(2, [1, 2, 3, 5, 6]), ("acesinger_2#2001000007", b""),
                                  *rows(2, [8]), ("not a phrase", b"x")], "ace-opencpop", 1.0))  # fmt: skip
    said = {molab.same_phrases(t) for t, _ in other}
    assert molab.same_phrases(takes[0][0]) in said and molab.same_phrases(takes[1][0]) not in said
    assert "aceo:2001-000003-000005-2" in said and "aceo:2001-000006-000008-2" in said
    # two voices in one shard: the take ends where the voice does
    both = list(molab.ace_takes([*rows(1, [3, 4]), *rows(2, [5])], "ace-opencpop", 1.0))
    assert [t for t, _ in both] == ["aceo-s01__2001-000003-000004-2.flac", "aceo-s02__2001-000005-000005-1.flac"]
    # a share keeps whole takes, the same ones for every voice
    kept = [{molab.same_phrases(t) for t, _ in molab.ace_takes(rows(v, range(1, 400)), "ace-opencpop", 0.3)}
            for v in (1, 2, 3)]  # fmt: skip
    assert kept[0] == kept[1] == kept[2] and 20 < len(kept[0]) < 70
    assert all(k.endswith("-3") or k.endswith("000001-000002-2") for k in kept[0])
    # ACE-KiSing's ids
    sung = list(molab.ace_takes([(f"kising_barber_421_{n:03d}", b"x") for n in (1, 2, 3)], "ace-kising", 1.0))
    assert [t for t, _ in sung] == ["acek-barber__421-000001-000002-2.flac", "acek-barber__421-000003-000003-1.flac"]


def _ace_shards(folder, voices=(1, 2, 3), phrases=range(1, 13), split=7, rate=8000):
    """Two parquet shards laid out as ACE-Opencpop's are (by singer, then by phrase), with a tone for each phrase.
    The first shard ends in the middle of a take of voice 2. Returns ``{shard name: file}``, ``{id: samples}``."""
    import io

    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as parquet
    import soundfile

    folder.mkdir(parents=True, exist_ok=True)
    ids, sounds, samples = [], [], {}
    for voice in voices:
        for n in phrases:
            wave = (3000 * np.sin(2 * np.pi * (110 * voice + 7 * n) * np.arange(rate // 4 + 10 * n) / rate))
            wave = wave.astype(np.int16)
            held = io.BytesIO()
            soundfile.write(held, wave, rate, subtype="PCM_16", format="WAV")
            ids.append(f"acesinger_{voice}#2001{n:06d}")
            sounds.append({"bytes": held.getvalue(), "path": None})
            samples[ids[-1]] = wave
    cut = len(list(phrases)) + split
    files = {}
    for number, (lo, hi) in enumerate(((0, cut), (cut, len(ids)))):
        name = f"data/train-{number:05d}-of-00002.parquet"
        files[name] = folder / Path(name).name
        table = pa.table({"audio": sounds[lo:hi], "segment_id": ids[lo:hi], "singer": [0] * (hi - lo)})
        parquet.write_table(table, files[name])
    return files, samples


from pathlib import Path  # noqa: E402


def test_the_ace_fetch_unpacks_each_shard_once_and_goes_on_where_it_stopped(tmp_path, monkeypatch):
    pytest.importorskip("pyarrow")
    import shutil

    import huggingface_hub
    import numpy as np
    import soundfile

    import helix_lm.scripts.tristream_molab as molab

    files, samples = _ace_shards(tmp_path / "hub")
    said, fetched, broken = [], [], {"data/train-00001-of-00002.parquet"}
    monkeypatch.setattr(molab, "log", lambda *parts: said.append(" ".join(map(str, parts))))
    monkeypatch.setattr(molab, "token", lambda: None)
    monkeypatch.setitem(molab.NONCOMMERCIAL_SOURCES, "ace-opencpop",
                        {**molab.NONCOMMERCIAL_SOURCES["ace-opencpop"], "singers": 3, "hours": 0.01})  # fmt: skip
    monkeypatch.setattr(huggingface_hub, "list_repo_files",
                        lambda repo, **kw: ["README.md", "data/test-00000-of-00001.parquet", *files])  # fmt: skip

    def download(repo, name, local_dir=None, **kw):
        fetched.append(name)
        if name in broken:
            raise OSError("the connection was cut")
        target = Path(local_dir) / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(files[name], target)
        return str(target)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    raw, cache = tmp_path / "raw" / "ace-opencpop", tmp_path / "hf" / "ace-opencpop"
    # the second shard fails: the set is not whole, what the first one held is kept, and the shard is not left
    assert molab.fetch_ace(raw, "ace-opencpop", cache, 149.0) == 0
    assert sorted(fetched) == sorted(files) and not list(cache.rglob("*.parquet"))
    first = sorted(p.name for p in raw.glob("*.flac"))
    assert "aceo-s01__2001-000003-000005-3.flac" in first and not (raw / ".fetched").exists()
    assert any("1 of 2 shards unpacked, 1 failed" in line and "the connection was cut" in line for line in said)
    assert json.loads((raw / ".shards.json").read_text())["done"] == ["data/train-00000-of-00002.parquet"]
    # the next try fetches the shard that failed, and no other
    fetched.clear()
    broken.clear()
    takes = molab.fetch_ace(raw, "ace-opencpop", cache, 149.0)
    assert fetched == ["data/train-00001-of-00002.parquet"]
    names = sorted(p.name for p in raw.glob("*.flac"))
    assert takes == len(names) and not cache.exists()
    assert json.loads((raw / ".fetched").read_text()) == {"takes": takes, "share": 1.0}
    assert not [p for p in raw.iterdir() if p.suffix not in (".flac", ".json") and p.name != ".fetched"]
    # a take is its phrases one after the other, as the set holds them
    wave, rate = soundfile.read(str(raw / "aceo-s01__2001-000003-000005-3.flac"), dtype="int16")
    assert rate == 8000 and soundfile.info(str(raw / "aceo-s01__2001-000003-000005-3.flac")).format == "FLAC"
    assert np.array_equal(wave, np.concatenate([samples[f"acesinger_1#2001{n:06d}"] for n in (3, 4, 5)]))
    # every voice has the same takes of the same lengths, but for the one the end of a shard cut in two
    by_voice = {}
    for name in names:
        by_voice.setdefault(molab.ace_singer(name), {})[molab.same_phrases(name)] = soundfile.info(
            str(raw / name)).frames  # fmt: skip
    assert set(by_voice) == {"ace-opencpop/s01", "ace-opencpop/s02", "ace-opencpop/s03"}
    assert by_voice["ace-opencpop/s01"] == by_voice["ace-opencpop/s03"] and len(by_voice["ace-opencpop/s01"]) == 5
    cut = set(by_voice["ace-opencpop/s02"]) ^ set(by_voice["ace-opencpop/s01"])
    assert cut == {"aceo:2001-000006-000008-3", "aceo:2001-000006-000007-2", "aceo:2001-000008-000008-1"}
    # whole: not fetched again, also when fewer hours are asked for; more hours fetch again
    fetched.clear()
    assert molab.fetch_ace(raw, "ace-opencpop", cache, 149.0) == takes
    assert molab.fetch_ace(raw, "ace-opencpop", cache, 60.0) == takes and not fetched


def test_fewer_hours_of_an_ace_set_keep_fewer_takes_and_more_hours_fetch_the_rest(tmp_path, monkeypatch):
    pytest.importorskip("pyarrow")
    import shutil

    import huggingface_hub

    import helix_lm.scripts.tristream_molab as molab

    files, _ = _ace_shards(tmp_path / "hub", voices=(1, 2), phrases=range(1, 301), split=40)
    fetched = []
    monkeypatch.setattr(molab, "log", lambda *parts: None)
    monkeypatch.setattr(molab, "token", lambda: None)
    monkeypatch.setitem(molab.NONCOMMERCIAL_SOURCES, "ace-opencpop",
                        {**molab.NONCOMMERCIAL_SOURCES["ace-opencpop"], "singers": 2, "hours": 0.3})  # fmt: skip
    monkeypatch.setattr(huggingface_hub, "list_repo_files", lambda repo, **kw: list(files))

    def download(repo, name, local_dir=None, **kw):
        fetched.append(name)
        target = Path(local_dir) / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(files[name], target)
        return str(target)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    raw, cache = tmp_path / "raw" / "ace-opencpop", tmp_path / "hf" / "ace-opencpop"
    some = molab.fetch_ace(raw, "ace-opencpop", cache, 45.0)
    held = {p.name for p in raw.glob("*.flac")}
    assert 0 < some == len(held) < 150 and len(fetched) == 2
    more = molab.fetch_ace(raw, "ace-opencpop", cache, 149.0)   # more hours: the shards are read again
    assert more > some and len(fetched) == 4 and held < {p.name for p in raw.glob("*.flac")}


def test_a_phrase_that_does_not_read_leaves_its_take_out_and_no_half_file_behind(tmp_path):
    import io

    import numpy as np
    import soundfile

    import helix_lm.scripts.tristream_molab as molab

    def sound(samples, rate=8000, channels=1):
        held = io.BytesIO()
        wave = (1000 * np.ones((samples, channels))).astype(np.int16)
        soundfile.write(held, wave, rate, subtype="PCM_16", format="WAV")
        return held.getvalue()

    target = tmp_path / "aceo-s01__2001-000001-000002-2.flac"
    assert molab.write_ace_take(target, [sound(100), sound(50)]) and soundfile.info(str(target)).frames == 150
    assert molab.write_ace_take(tmp_path / "two.flac", [sound(100, channels=2)])      # two channels: their mean
    assert soundfile.info(str(tmp_path / "two.flac")).channels == 1
    for bad in ([b"not a sound file"], [sound(100), sound(0)], [sound(100), sound(100, rate=16000)], []):
        assert not molab.write_ace_take(tmp_path / "bad.flac", bad)
    assert sorted(p.name for p in tmp_path.iterdir()) == [target.name, "two.flac"]


def test_the_ace_sets_are_taken_only_when_asked_for_and_never_held_out(tmp_path):
    from types import SimpleNamespace

    import helix_lm.scripts.tristream_molab as molab
    from helix_lm.music.regularize import ClipTags, mixture_weights

    assert {"ace-opencpop", "ace-kising"} <= set(molab.NONCOMMERCIAL_SOURCES)
    assert {"raw/ace-opencpop", "raw/ace-kising"} <= set(molab.NONCOMMERCIAL_FOLDERS) <= set(molab.PREPARE_FOLDERS)
    assert all(f"raw/{n}" in molab.NONCOMMERCIAL_NAMES for n in molab.NONCOMMERCIAL_SOURCES)
    args = SimpleNamespace(skip=[], emilia_hours=0.0, train_on_noncommercial=True, ace_hours=45.0)
    assert molab.wanted_sources(tmp_path, args)[-2:] == ["ace-opencpop", "ace-kising"]
    args.ace_hours = 0.0
    assert "ace-opencpop" not in molab.wanted_sources(tmp_path, args) and "gtsinger" in molab.wanted_sources(
        tmp_path, args)  # fmt: skip
    args.ace_hours, args.skip = 45.0, ["ace-kising"]
    assert molab.wanted_sources(tmp_path, args)[-1] == "ace-opencpop"
    args.train_on_noncommercial = False
    assert molab.wanted_sources(tmp_path, args) == ["vocalset"]
    # the disk: the hours kept, as the sets hold them and prepared
    plan = SimpleNamespace(emilia_hours=0.0, teacher="none", size="ts-tiny", skip=[], train_on_noncommercial=True,
                           ace_hours=0.0)  # fmt: skip
    without = molab.disk_needed_gb(plan)
    plan.ace_hours = 45.0
    assert 15.0 < molab.disk_needed_gb(plan) - without < 19.0     # FLAC as the set holds it, and prepared
    plan.ace_hours = 149.0
    assert 50.0 < molab.disk_needed_gb(plan) - without < 56.0
    # a synthesizer's voices are never the voices the model is held to
    tags = [ClipTags(f"ace-opencpop/s{i:02d}") for i in range(1, 31)] + [ClipTags(f"ace-kising/v{i}") for i in
                                                                          range(34)]  # fmt: skip
    tags += [ClipTags(f"gtsinger/EN-Alto-{i}") for i in range(40)]
    split = molab.singer_split(tags)
    assert all(side == "train" for s, side in split.items() if s.startswith("ace-"))
    assert any(side == "validation" for s, side in split.items() if s.startswith("gtsinger/"))
    # and their clips are held to a share of the sung clips drawn, whatever their number
    people = [ClipTags(f"p{i % 5}", f0_high=300.0) for i in range(100)]
    renditions = [ClipTags(f"ace-opencpop/s{i % 30:02d}", f0_high=300.0) for i in range(900)]
    speech = [ClipTags(f"sp{i}", domain="speech") for i in range(50)]
    every = people + renditions + speech
    marked = torch.tensor([t.singer.startswith("ace-") for t in every])
    free = mixture_weights(every, 0.2)
    held = mixture_weights(every, 0.2, capped=marked, cap=0.25)
    assert abs(float(free[marked].sum()) - 0.8 * 0.9) < 1e-4            # nine tenths of the sung clips by number
    assert abs(float(held[marked].sum()) - 0.8 * 0.25) < 1e-4 and abs(float(held[:100].sum()) - 0.8 * 0.75) < 1e-4
    assert abs(float(held[-50:].sum()) - 0.2) < 1e-4 and abs(float(held.sum()) - 1.0) < 1e-5
    few = mixture_weights(people + renditions[:10], 0.0, capped=marked[:110], cap=0.25)   # under the cap: as it is
    assert torch.allclose(few, mixture_weights(people + renditions[:10], 0.0))
    alone = mixture_weights(renditions, 0.0, capped=torch.ones(900, dtype=torch.bool), cap=0.25)
    assert abs(float(alone.sum()) - 1.0) < 1e-5                         # nothing else to draw: left as it is


# ---------------------------------------- a take in one voice is heard, the same take in another asked for --
def _ace_take(voice: int, take: int, seconds: float = 3.0, longer: int = 0) -> torch.Tensor:
    """A made-up take: voice ``voice`` holds one pitch, and take ``take`` is silent in its ``take``-th third."""
    n = int(seconds * SR) + longer
    wave = 0.4 * torch.sin(2 * math.pi * (150.0 * 1.5**voice) * torch.arange(n) / SR)
    third = int(seconds * SR) // 3
    wave[take * third : (take + 1) * third] = 0.0
    return wave


def _pitch(wave: torch.Tensor) -> float:
    """Hz of a held tone with silences in it, from the zero crossings of its sounding part."""
    sounding = wave[wave.abs() > 1e-4]
    loud = (wave.abs() > 1e-4).float().mean()
    crossings = ((wave[:-1] <= 0) & (wave[1:] > 0)).sum()
    return float(crossings / (wave.numel() * loud / SR)) if sounding.numel() else 0.0


def _silent(wave: torch.Tensor) -> torch.Tensor:
    """Which hundredths of a second of a take are silent."""
    step = SR // 100
    return wave[: wave.numel() // step * step].reshape(-1, step).abs().amax(-1) < 1e-4


def test_takes_sung_alike_teach_conversion_from_one_voice_to_another(tmp_path, monkeypatch):
    import helix_lm.scripts.tristream_molab as molab
    from helix_lm.audio.data import write_wave

    root, train, said, _ = _a_run_handed_on(tmp_path, monkeypatch)
    folder = root / "prepared" / "raw_ace-opencpop"
    folder.mkdir(parents=True)
    clips = []

    def take(voice, number, **how):
        stem = Path(molab.ace_take_name("aceo", f"s{voice + 1:02d}", "2001", [3 * number + 3, 3 * number + 5])).stem
        write_wave(folder / f"{stem}.vocal.wav", _ace_take(voice, number, **how), SR)
        clips.append({"path": f"raw/ace-opencpop/{stem}.wav", "accepted": True,
                      "tags": {"singer": f"ace-opencpop/s{voice + 1:02d}", "technique": "plain", "f0_high": 500.0,
                               "f0_low": 150.0, "accent": "unknown", "domain": "singing"}})  # fmt: skip

    for voice in range(3):          # three voices sing takes 0 and 1 alike
        for number in range(2):
            take(voice, number)
    take(3, 0)                      # a fourth voice has one take: it can be heard, and never asked for
    take(0, 2)                      # a take only one voice sings: no lesson in it
    take(1, 2, longer=SR // 2)      # ... and its other voice's is half a second longer: the two do not line up
    (folder / "manifest.json").write_text(json.dumps({"clips": clips}))
    seen, real = [], molab.Prefetcher

    class Watching(real):
        def __init__(self, make, *given, **named):
            inner = make

            def watched(gen, n):
                out = inner(gen, n)
                if inner.__name__ == "make_parallel":
                    seen.append(out)
                return out

            super().__init__(watched, *given, **named)

    monkeypatch.setattr(molab, "Prefetcher", Watching)
    licensed = ("--listen-hours", "0", "--train-on-noncommercial")
    assert train(0.004, *licensed, "--parallel-share", "1.0") == 0, "\n".join(said[-20:])
    text = "\n".join(said)
    # (three takes have two voices or more; one of them is of two lengths, which shows only when it is read)
    assert "3 takes are sung alike by two or more of the 4 voices of the ACE sets" in text
    assert "100.0% of the conversion batches hear one voice sing a take" in text
    assert "train: the first lesson on takes sung alike: 2 clips heard in one voice" in text
    assert "9 clips are a synthesizer's renditions (the ACE sets, 4 voices)" in text
    assert seen, "no lesson on takes sung alike was drawn"
    pitches = [150.0 * 1.5**voice for voice in range(4)]
    asked_voices, heard_voices = set(), set()
    for asked, _, _, rows, _, _, references, heard, forwards in seen:
        assert rows == asked.shape[0] == heard.shape[0] == references.shape[0] and not any(forwards)
        for wanted, given, shown in zip(asked, heard, references, strict=True):
            a, h, r = _pitch(wanted), _pitch(given), _pitch(shown)
            voice = min(range(4), key=lambda v: abs(pitches[v] - a))
            other = min(range(4), key=lambda v: abs(pitches[v] - h))
            assert abs(pitches[voice] - a) < 8 and abs(pitches[other] - h) < 8, (a, h)
            assert voice != other                                  # two voices,
            assert torch.equal(_silent(wanted), _silent(given))    # the same take, cut at the same place,
            assert abs(pitches[voice] - r) < 8                     # shown by the voice that is asked for,
            assert not torch.equal(shown, wanted[: shown.numel()])  # and never by the very take asked for
            asked_voices.add(voice)
            heard_voices.add(other)
    assert asked_voices <= {0, 1, 2}        # the voice with one take is never asked for (nothing to show it by)
    counted = [line for line in said if "steps on takes sung alike in two voices" in line]
    assert counted and " 0 steps on takes sung alike" not in counted[-1]
    # with no share asked for there is no such lesson, and the stage trains as it did
    said.clear()
    seen.clear()
    assert train(0.006, *licensed, "--parallel-share", "0") == 0, "\n".join(said[-20:])
    assert not seen and "takes are sung alike" not in "\n".join(said)
    # and without the licensed sets asked for, the takes are not trained on at all
    said.clear()
    assert train(0.008, "--listen-hours", "0") == 0, "\n".join(said[-20:])
    assert any("raw_ace-opencpop: licensed for non-commercial use only; left out" in line for line in said)
    assert "a synthesizer's renditions" not in "\n".join(said)


def test_the_data_stage_fetches_the_ace_sets_with_the_hours_asked_for(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import helix_lm.scripts.tristream_molab as molab
    from helix_lm.audio.data import write_wave

    monkeypatch.setenv("HELIX_SESSION_HOURS", "0")
    monkeypatch.setattr(molab, "token", lambda: None)
    monkeypatch.setattr(molab, "DATA_RETRY_MINUTES", (0,))
    said, asked = [], []
    monkeypatch.setattr(molab, "log", lambda *parts: said.append(" ".join(map(str, parts))))
    whole = {"ace-opencpop": True, "ace-kising": False}

    def fetch(folder, name, cache, hours):
        asked.append((name, Path(folder).name, Path(cache).parent.name, hours))
        if not whole[name]:
            return 0
        folder.mkdir(parents=True, exist_ok=True)
        take = molab.ace_take_name(molab.NONCOMMERCIAL_SOURCES[name]["short"], "s01", "2001", [3, 5])
        write_wave((folder / take).with_suffix(".wav"), _voice(220.0, seconds=0.5), SR)
        return 1

    monkeypatch.setattr(molab, "fetch_ace", fetch)
    monkeypatch.setattr(molab, "fetch_gtsinger", lambda *given: pytest.fail("GTSinger is skipped here"))
    args = SimpleNamespace(root=str(tmp_path), max_gb=50.0, emilia_hours=0.0, include_research=False, hf_repo="",
                           skip=["vocalset", "slakh2100", "dagstuhl-choirset", "esmuc", "gtsinger", "m4singer",
                                 "opensinger"],
                           data_attempts=1, train_on_noncommercial=True, ace_hours=30.0)  # fmt: skip
    (tmp_path / "uploads").mkdir()
    write_wave(tmp_path / "uploads" / "mine.wav", _voice(200.0, seconds=0.5), SR)   # singing is on the disk
    with pytest.raises(RuntimeError, match="sources not whole yet: ace-kising"):
        molab.stage_data(args)
    assert asked == [("ace-opencpop", "ace-opencpop", "hf", 30.0), ("ace-kising", "ace-kising", "hf", 30.0)]
    assert any("ACE-Opencpop (CC BY-NC 4.0), ACE-KiSing (CC BY-NC 4.0) trained on" in line for line in said)
    assert json.loads((tmp_path / "data_found.json").read_text()) == {"ace-opencpop": 1, "ace-kising": 0}
    # the next try goes on with the set that was not whole, and the stage is done when it is
    whole["ace-kising"] = True
    molab.stage_data(args)
    assert (tmp_path / "markers" / "data").exists() and molab.missing_sources(tmp_path, args) == []
    # no hours of them asked for: they are not fetched, not wanted, and not named as trained on
    asked.clear()
    said.clear()
    args.ace_hours = 0.0
    molab.stage_data(args)
    assert not asked and not any("ACE-" in line for line in said)
    # a set over --max-gb is left out with a word, as any other
    args.ace_hours, args.max_gb = 30.0, 20.0
    for name in ("ace-opencpop", "ace-kising"):
        for path in (tmp_path / "raw" / name).glob("*"):
            path.unlink()
    asked.clear()
    with pytest.raises(RuntimeError, match="ace-opencpop"):
        molab.stage_data(args)
    assert [name for name, *_ in asked] == ["ace-kising"]
    assert any("ace-opencpop: 44 GB" in line and "over --max-gb 20" in line for line in said)


def test_the_rehearsal_runs_a_lesson_on_takes_sung_alike_when_the_run_takes_the_ace_sets(tmp_path, monkeypatch):
    import helix_lm.scripts.tristream_molab as molab

    for name, value in (("HELIX_SESSION_HOURS", "0"), ("HELIX_REHEARSAL_SECONDS", "1"), ("HELIX_FORCE_BF16", "1"),
                        ("HELIX_SKIP_DISK_CHECK", "1"), ("HELIX_ALLOW_CPU", "1"),
                        ("HELIX_LISTEN_JUDGE", "encoder")):  # fmt: skip
        monkeypatch.setenv(name, value)
    said = []
    monkeypatch.setattr(molab, "log", lambda *parts: said.append(" ".join(map(str, parts))))
    monkeypatch.setattr(molab, "hub_set_files", _listed)
    common = ["--root", str(tmp_path), "--hf-repo", "", "--emilia-hours", "0", "--skip", "vocalset", "slakh2100",
              "dagstuhl-choirset", "esmuc", "gtsinger", "m4singer", "opensinger", "--size", "ts-tiny", "--batch",
              "4", "--loader-mode", "thread", "--loader-workers", "2", "--clip-seconds", "4", "--teacher", "none",
              "--backend", "own", "--stage", "check", "--train-on-noncommercial"]  # fmt: skip
    assert molab.main(common) == 0, "\n".join(said)[-3000:]
    text = "\n".join(said)
    assert "every training stage ran, saved and resumed" in text
    assert "preparing raw/ace-opencpop: 6 files" in text and "50 clips accepted" in text   # 44 and the six takes
    assert "2 takes are sung alike by two or more of the 3 voices of the ACE sets" in text
    assert "train: the first lesson on takes sung alike: 4 clips heard in one voice" in text
    assert not (tmp_path / "rehearsal").exists()
    # with no hours of the sets asked for, the rehearsal has no such takes and no such lesson, as before
    said.clear()
    (tmp_path / "markers" / "check").unlink()
    assert molab.main([*common, "--ace-hours", "0"]) == 0, "\n".join(said)[-3000:]
    text = "\n".join(said)
    assert "44 clips accepted" in text and "takes sung alike" not in text


# -------------------------------------------- the owner's bar: 1.01 times the published converter, each measure --
def test_each_measure_is_held_to_the_bar_against_the_published_converter():
    import dataclasses

    from helix_lm.music.listen import against, against_said

    theirs = dataclasses.replace(_heard(voice=0.80, words=0.80, onsets=0.90, clarity=17.0, lost=0.050, tone=0.30),
                                 voice_shown=0.90)  # fmt: skip
    # better by a hundredth of theirs or more on everything
    ours = dataclasses.replace(_heard(voice=0.82, words=0.82, onsets=0.92, clarity=17.5, lost=0.040, tone=0.20),
                               voice_shown=0.92)  # fmt: skip
    held = against(ours, theirs)
    assert held["bar"] == 1.01 and not held["missed"], held["missed"]
    assert set(held["met"]) >= {"voice", "margin", "words", "onsets", "clarity_db", "notes_lost", "liveliness",
                                "voice:male", "voice:female", "voice_shown"}  # fmt: skip
    assert held["measures"]["voice"]["times"] == pytest.approx(0.82 / 0.80)
    assert held["measures"]["notes_lost"]["times"] == pytest.approx(0.050 / 0.040)   # less is better: theirs over ours
    every = len(held["met"])
    assert against_said(held).startswith(f"{every} of {every} measures at 1.01 times or better: ")
    # level with theirs is not the bar, and a measure that is worse is named
    level = against(theirs, theirs)
    assert not level["met"] and "voice" in level["missed"]
    worse = dataclasses.replace(_heard(voice=0.805, words=0.82, onsets=0.92, clarity=17.5, lost=0.0499, tone=0.20),
                                voice_shown=0.85)  # fmt: skip
    held = against(worse, theirs)
    assert {"voice", "notes_lost", "voice_shown"} <= set(held["missed"]) and "words" in held["met"]
    line = against_said(held)
    assert "voice 1.01x (0.805 against 0.800) MISSED" in line and "words 1.02x (0.820 against 0.800);" in line
    assert "voice against the clip shown 0.94x (0.850 against 0.900) MISSED" in line
    # a margin that is not above zero has no ratio and is held by the difference; what one side lacks is left out
    flat = dataclasses.replace(_heard(voice=0.30), voice_shown=float("nan"))     # the singer heard is 0.30: margin 0
    held = against(ours, flat)
    assert held["measures"]["margin"]["times"] is None and held["measures"]["margin"]["met"]
    assert "voice_shown" not in held["measures"] and "no ratio" in against_said(held)


def test_the_models_page_names_the_ace_sets_and_says_they_are_renditions(tmp_path):
    from types import SimpleNamespace

    import helix_lm.scripts.tristream_molab as molab

    args = SimpleNamespace(root=str(tmp_path), hf_repo="", size="ts-tiny", train_on_noncommercial=True,
                           speech_share_start=0.5, speech_share_end=0.1, ace_share=0.25, teacher="none",
                           teacher_hours=0.0, sample_rate=SR)  # fmt: skip
    (tmp_path / "prepared").mkdir()
    sources = ["raw/vocalset", "raw/gtsinger", "raw/ace-opencpop", "raw/ace-kising", "raw/emilia-yodas"]
    summary = tmp_path / "prepared" / "summary.json"
    summary.write_text(json.dumps({"hours": 400.0, "accepted": 9, "sources": sources}))
    card = molab.model_card(tmp_path, args)
    assert ("This run also trained on GTSinger (CC BY-NC-SA 4.0) and ACE-Opencpop (CC BY-NC 4.0) and ACE-KiSing "
            "(CC BY-NC 4.0): **the model is not for commercial use**") in card  # fmt: skip
    assert "renditions by a singing synthesizer (ACE Studio), not recordings of people" in card
    assert "held to 25% of the sung clips drawn" in card
    # a run without them says nothing of them
    summary.write_text(json.dumps({"hours": 400.0, "accepted": 9, "sources": ["raw/vocalset", "raw/gtsinger"]}))
    assert "ACE" not in molab.model_card(tmp_path, args)


def test_the_teacher_never_sings_a_rendition_of_the_ace_sets_or_into_one_of_their_voices(tmp_path, monkeypatch):
    """The teacher's pairs were planned over every sung training clip. With the ACE sets among them, about a fifth
    of the 28,000 pairs of the 2.1 run would have been the published converter singing a synthesizer's takes, or
    singing into a synthesizer's voice: more of what is asked for theirs than the sampler's cap says."""
    import os
    from types import SimpleNamespace

    os.environ.setdefault("HELIX_TINY_PRETRAINED", "1")
    os.environ.setdefault("HELIX_ALLOW_CPU", "1")
    import helix_lm.scripts.tristream_molab as molab
    from helix_lm.audio.data import synthetic_voice, write_wave

    said = []
    monkeypatch.setattr(molab, "log", lambda *parts: said.append(" ".join(map(str, parts))))
    monkeypatch.setattr(molab, "token", lambda: None)
    monkeypatch.setattr(molab, "SESSION", molab.session().__class__(None))
    monkeypatch.setattr(molab, "TRAIN_ON_NONCOMMERCIAL", [True])
    root = tmp_path

    def prepared(name, clips_of):
        folder = root / "prepared" / name
        folder.mkdir(parents=True)
        clips = []
        for stem, singer, technique, domain, f0 in clips_of:
            write_wave(folder / f"{stem}.vocal.wav", 0.5 * synthetic_voice(3.0, SR, f0=f0, seed=len(clips)), SR)
            clips.append({"path": f"/data/{stem}.wav", "seconds": 3.0, "accepted": True, "reason": "",
                          "tags": {"singer": singer, "technique": technique, "domain": domain,
                                   "f0_low": 0.8 * f0, "f0_high": 1.2 * f0}})  # fmt: skip
        (folder / "manifest.json").write_text(json.dumps({"clips": clips}))

    people = []
    for s, f0 in enumerate((120.0, 180.0, 260.0, 330.0)):
        people += [(f"x{s}_take_0", f"x{s}", "belting", "singing", f0), (f"x{s}_take_1", f"x{s}", "plain", "speech",
                                                                         1.1 * f0)]  # fmt: skip
    prepared("raw_vocalset", people)
    prepared("raw_ace-opencpop", [
        (Path(molab.ace_take_name("aceo", f"s{voice:02d}", "2001", [3 * take + 3, 3 * take + 5])).stem,
         f"ace-opencpop/s{voice:02d}", "plain", "singing", 200.0 + 40 * voice)
        for voice in (1, 2, 3, 4, 5, 6) for take in (0, 1, 2)])  # fmt: skip
    assert sum(r["tags"]["singer"].startswith("ace-") for r in molab.prepared_records(root)) == 18
    args = SimpleNamespace(root=str(root), sample_rate=SR, clip_seconds=2.0, units=16, unit_clips=8, allow_cpu=True,
                           hf_repo="", public=False, teacher_hours=0.5, teacher_pairs=8, teacher_speech=0.35,
                           teacher_prompt_seconds=1.0, teacher_batch=2, teacher_steps=2, teacher_drop=0.0,
                           teacher_keep_all=True, size="ts-tiny", release="")  # fmt: skip
    molab.stage_units(args)
    molab.stage_teacher(args)
    rows = [json.loads(line) for line in (root / "teacher" / "pairs.jsonl").read_text().splitlines()]
    assert len(rows) == 8, "\n".join(said)
    sung = {row["source"]["singer"] for row in rows}
    into = {row["voice"]["singer"] for row in rows}
    assert sung <= {"x0", "x1", "x2", "x3"} and into <= {"x0", "x1", "x2", "x3"}, (sung, into)
    assert any("18 clips of the ACE sets are left out of the pairs, as takes and as voices" in line for line in said)
