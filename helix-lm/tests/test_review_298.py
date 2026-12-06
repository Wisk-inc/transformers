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
        return ["English/EN-Alto-1/Breathy/song/Breathy_Group/0000.wav"]

    code, text = _check(tmp_path, monkeypatch, files)
    assert code == 0, text[-2000:]
    assert "AaronZ345/GTSinger" in asked and "check: gtsinger answers (1 files listed" in text
    assert "check: esmuc answers" in text and "check: passed" in text
    assert (tmp_path / "markers" / "check").exists()


def test_a_set_the_hub_does_not_hand_out_stops_the_check_with_what_to_do(tmp_path, monkeypatch):
    def refused(repo):
        raise PermissionError("403 Forbidden")

    code, text = _check(tmp_path / "a", monkeypatch, refused)
    assert code == 2 and not (tmp_path / "a" / "markers" / "check").exists()
    assert "gtsinger (huggingface.co/datasets/AaronZ345/GTSinger)" in text and "--skip gtsinger" in text
    # a list with no sound in it is not an answer either
    code, text = _check(tmp_path / "b", monkeypatch, lambda repo: [])
    assert code == 2 and "no sound file is listed in it" in text
    # and a set that is skipped is not asked for
    asked = []
    code, text = _check(tmp_path / "c", monkeypatch, lambda repo: asked.append(repo) or [], skip=["gtsinger"])
    assert code == 0 and not asked, text[-1500:]
