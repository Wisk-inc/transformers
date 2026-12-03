# Copyright 2026 Nathan. Licensed under the Apache License, Version 2.0.
"""2.9.6: a pick never trades the words or the consonants for the voice, every held-out singer is sung into every
other, and the model is heard against a published converter on those conversions, with a blind listen."""

import json
import math
from pathlib import Path
from types import SimpleNamespace

import torch

from helix_lm.music.listen import (
    Heard,
    Judge,
    Pair,
    better,
    hear,
    keeps_more_of_the_song,
    kept_the_song,
    sounds_better,
    words_kept,
)

SR = 24000


def heard(voice=0.86, words=0.80, onsets=0.90, clarity=15.0, lost=0.05):
    return Heard(voice, 0.70, clarity, lost, [], 0.95, 1.05, 0.10, words, onsets)


def test_a_better_voice_never_buys_blurred_words_or_consonants():
    old = heard(0.80)
    assert better(heard(0.86), old)
    assert not better(heard(0.86, words=0.75), old)  # the voice hidden so hard that the words blur
    assert not better(heard(0.86, onsets=0.70), old)  # or the consonants go soft
    assert better(heard(0.86, words=0.79, onsets=0.85), old)  # within what one draw moves them by
    assert better(heard(0.86, words=math.nan, onsets=math.nan), old)  # not measured: no guard
    # a sampler that sounds cleaner is not chosen when it blurs the words either
    assert sounds_better(heard(0.80, clarity=16.0), old)
    assert not sounds_better(heard(0.80, clarity=16.0, words=0.70), old)
    assert kept_the_song(old, old)


class LogMelCodec:
    """A stand-in for the content model: the shape of the log-mel spectrum, 50 frames a second."""

    mel_basis = torch.zeros(1)
    config = SimpleNamespace(frame_rate=93.75)

    def features(self, wave):
        from helix_lm.bench.metrics.liveliness import log_mel

        lm = log_mel(wave, SR, n_fft=1920)[0]
        return (lm - lm.mean(1, keepdim=True))[None]


def voice(f0, seconds=1.6, seed=0):
    from helix_lm.audio.data import synthetic_voice

    return 0.5 * synthetic_voice(seconds, SR, f0=f0, seed=seed)


def test_the_words_kept_read_the_same_take_as_whole_and_another_sound_as_not():
    codec, take = LogMelCodec(), voice(180.0)
    same = words_kept(codec, take, take)
    near = words_kept(codec, take + 0.01 * torch.randn(take.shape, generator=torch.Generator().manual_seed(1)), take)
    other = words_kept(codec, 0.3 * torch.randn(take.shape, generator=torch.Generator().manual_seed(2)), take)
    assert abs(same - 1.0) < 1e-6 and other < near < same + 1e-9, (same, near, other)
    assert math.isnan(words_kept(SimpleNamespace(), take, take))  # a codec without a content model: not measured


def test_each_conversion_is_heard_for_its_words_and_consonants_and_summed_up_by_voice():
    from helix_lm.bench.metrics.liveliness import log_mel

    class PassThrough:
        codec = LogMelCodec()

        def embed(self, reference, sample_rate):
            return None

        def convert(self, source, f0, speaker, sample_rate, reference=None):
            return source.clone(), "as it came"

    judge = Judge(lambda wave, sr: log_mel(wave, sr)[0].mean(0), "the spectrum's mean")
    pairs = [Pair(voice(150.0, seed=0), voice(200.0, seed=1), voice(210.0, seed=2), "a as b", "female"),
             Pair(voice(200.0, seed=3), voice(110.0, seed=4), voice(115.0, seed=5), "b as c", "male"),
             Pair(voice(110.0, seed=6), voice(150.0, seed=7), voice(155.0, seed=8), "c as a", "female")]  # fmt: skip
    kept = []
    out = hear(PassThrough(), pairs, SR, judge, keep=kept)
    assert len(kept) == 3 and len(out.rows) == 3
    assert abs(out.words - 1.0) < 1e-6  # the take itself keeps all of its words
    assert all(math.isfinite(row["onsets"]) and row["onsets"] <= 1.5 for row in out.rows)
    assert [row["group"] for row in out.rows] == ["female", "male", "female"]
    assert len(out.of("female").rows) == 2 and len(out.of("male").rows) == 1 and not out.of("child").rows
    assert out.of("male").voice == out.rows[1]["voice"]


def make_run(tmp_path, singers, seconds=1.0):
    from helix_lm.audio.data import write_wave

    root = tmp_path / "run"
    folder = root / "prepared" / "raw_vocalset"
    folder.mkdir(parents=True)
    clips = []
    for k, singer in enumerate(singers):
        for i, technique in enumerate(("belting", "plain")):
            stem = f"{singer}_take{i}_{technique}"
            write_wave(folder / f"{stem}.vocal.wav", voice(150.0 + 30 * k + 20 * i, seconds, len(clips)), SR)
            clips.append({"path": f"FULL/{singer}/{technique}/{stem}.wav", "accepted": True,
                          "tags": {"singer": f"vocalset/{singer}", "technique": technique, "f0_high": 300.0,
                                   "f0_low": 150.0, "accent": "unknown", "domain": "singing"}})  # fmt: skip
    (folder / "manifest.json").write_text(json.dumps({"clips": clips}))
    return root


def test_every_held_out_singer_is_sung_into_every_other(tmp_path):
    import helix_lm.scripts.tristream_molab as molab

    root = make_run(tmp_path, ("m1", "f2", "f8", "m3", "m5", "m10"))  # VocalSet's five held out, and one taught
    held = {"vocalset/f2", "vocalset/f8", "vocalset/m3", "vocalset/m5", "vocalset/m10"}
    pairs = molab.listening_pairs(root, SR)
    names = [p.name for p in pairs]
    assert len(pairs) == 20 and len(set(names)) == 20, names  # 5 x 4 ordered pairs, none twice
    assert {part for name in names for part in name.split(" as ")} == held  # the taught singer is never heard
    # the first round has every singer sung once and every voice asked for once: a cap keeps all of the voices
    assert {n.split(" as ")[0] for n in names[:5]} == held == {n.split(" as ")[1] for n in names[:5]}
    groups = [p.group for p in pairs]
    assert groups.count("male") == 12 and groups.count("female") == 8
    assert all(p.group == ("male" if p.name.split(" as ")[1].startswith("vocalset/m") else "female") for p in pairs)
    short = molab.listening_pairs(root, SR, most_pairs=5)
    assert [p.name for p in short] == names[:5]
    assert short[0].source is pairs[0].source or torch.equal(short[0].source, pairs[0].source)


def test_the_model_is_heard_against_the_published_converter_and_laid_out_for_a_blind_listen(tmp_path, monkeypatch):
    monkeypatch.setenv("HELIX_TINY_PRETRAINED", "1")  # the stand-in for SoulX-Singer-SVC: nothing is downloaded
    monkeypatch.setenv("HELIX_LISTEN_JUDGE", "encoder")
    import helix_lm.music.listen as listen
    import helix_lm.scripts.tristream_molab as molab
    from helix_lm.audio import MelCodec, SpeakerEncoder
    from helix_lm.audio.data import read_wave
    from helix_lm.music.tristream import TriStreamConfig, TriStreamForSinging

    said = []
    monkeypatch.setattr(molab, "log", lambda *parts: said.append(" ".join(map(str, parts))))
    root = make_run(tmp_path, ("m1", "f2", "f8", "m3"), seconds=1.6)
    codec = MelCodec.tiny(64)
    molab.save_checkpoint({**codec.state(), "step": 1, "hours": 0.0}, root / "codec" / "codec.pt")
    cfg = TriStreamConfig.named("ts-tiny", frame_dim=codec.config.dim, semantic_codebook=64)
    speaker = SpeakerEncoder(frame_dim=codec.config.dim, embedding_dim=cfg.speaker_dim)
    molab.save_checkpoint({"model": TriStreamForSinging(cfg).state_dict(), "speaker": speaker.state_dict(),
                           "config": vars(cfg), "step": 1, "averaged": True},
                          root / "runs" / "ts-tiny" / "best.pt", backup=False)  # fmt: skip
    made = {}
    real = listen.hear

    def recording(converter, pairs, sample_rate, judge, keep=None):
        out = real(converter, pairs, sample_rate, judge, keep=keep)
        made["soulx-singer-svc" if isinstance(converter, molab._TeacherConverter) else "tristream"] = keep
        return out

    monkeypatch.setattr(listen, "hear", recording)
    results = molab.head_to_head(SimpleNamespace(size="ts-tiny", sample_rate=SR), root, torch.device("cpu"))
    assert list(results) == ["held-out singers"], "\n".join(said)  # SoulX-Singer-Eval only when asked for
    result = results["held-out singers"]
    saved = json.loads((root / "eval" / "head_to_head.json").read_text())
    assert saved["pairs"] == result["pairs"] and len(saved["pairs"]) == 6  # three held out: every ordered pair
    for side in ("tristream", "soulx_singer_svc"):
        summary = saved[side]
        assert summary["pairs"] == 6 and len(saved["rows"][side]) == 6
        assert all(key in summary for key in ("voice", "old_voice", "margin", "clarity_db", "notes_lost", "words",
                                              "onsets", "liveliness"))  # fmt: skip
        assert summary["male"]["pairs"] == 2 and summary["female"]["pairs"] == 4  # into m3, and into f2 and f8
    assert any(line.startswith("[head-to-head] SoulX-Singer-SVC on 6") for line in said), "\n".join(said)
    # the blind listen: the take, the voice, and the two results under A and B, the key saying which is which
    blind = root / "eval" / "blind"
    key = json.loads((blind / "key.json").read_text())
    assert sorted(key) == [f"{i:02d}" for i in range(1, 7)] and (blind / "README.txt").exists()
    for i, (number, row) in enumerate(sorted(key.items())):
        assert {row["A"], row["B"]} == {"tristream", "soulx-singer-svc"} and row["pair"] == saved["pairs"][i]
        for side in ("A", "B"):
            heard_back = read_wave(blind / f"{number}_{side}.wav", SR)
            wanted = made[row[side]][i].clamp(-1, 1)
            assert heard_back.shape == wanted.shape and float((heard_back - wanted).abs().max()) < 1e-3
        assert (blind / f"{number}_take.wav").exists() and (blind / f"{number}_voice.wav").exists()


def test_the_rehearsal_and_the_flag_leave_the_head_to_head_out():
    import helix_lm.scripts.tristream_molab as molab

    assert "--no-head-to-head" in molab.main.__code__.co_consts or any(
        isinstance(c, str) and "--no-head-to-head" in c for c in molab.main.__code__.co_consts
    )


def test_hiding_the_singer_heard_is_dropped_only_when_the_words_or_consonants_gain_and_nothing_is_lost():
    hidden = heard(0.80, words=0.74, onsets=0.85)
    assert keeps_more_of_the_song(heard(0.80, words=0.76, onsets=0.85), hidden)  # the words come through
    assert keeps_more_of_the_song(heard(0.80, words=0.74, onsets=0.95), hidden)  # or the consonants do
    assert not keeps_more_of_the_song(heard(0.80, words=0.745, onsets=0.87), hidden)  # too little to tell
    assert not keeps_more_of_the_song(heard(0.77, words=0.78, onsets=0.85), hidden)  # the voice is given up
    assert not keeps_more_of_the_song(heard(0.80, words=0.78, onsets=0.85, clarity=14.0), hidden)  # the sound
    assert not keeps_more_of_the_song(heard(0.80, words=math.nan, onsets=math.nan), hidden)  # not measured: no


def test_the_converter_hides_the_singer_heard_as_the_end_of_training_found_best():
    from helix_lm.audio import MelCodec, SpeakerEncoder
    from helix_lm.music.conversion import converter_from_state
    from helix_lm.music.tristream import TriStreamConfig, TriStreamForSinging

    codec = MelCodec.tiny(64)
    cfg = TriStreamConfig.named("ts-tiny", frame_dim=codec.config.dim, semantic_codebook=64)
    speaker = SpeakerEncoder(frame_dim=codec.config.dim, embedding_dim=cfg.speaker_dim)
    state = {"model": TriStreamForSinging(cfg).state_dict(), "speaker": speaker.state_dict(), "config": vars(cfg)}
    assert converter_from_state(state, codec, "cpu").hide_voice is True  # as before when nothing was saved
    assert converter_from_state({**state, "hide_voice": False}, codec, "cpu").hide_voice is False


def test_soulx_singer_eval_pairs_every_singer_once_and_groups_the_voices_by_their_pitch(tmp_path, monkeypatch):
    import huggingface_hub

    import helix_lm.scripts.tristream_molab as molab
    from helix_lm.audio.data import write_wave

    fetched = []

    def fetch(repo, repo_type=None, local_dir=None, token=None, allow_patterns=None):  # the set as it is laid out
        fetched.append((repo, repo_type, tuple(allow_patterns)))
        folder = Path(local_dir) / "soulx-singer-eval" / "audio" / "prompt"
        folder.mkdir(parents=True, exist_ok=True)
        for k, (lang, number, f0) in enumerate((("EN", 0, 120.0), ("EN", 1, 300.0), ("EN", 10, 140.0),
                                                ("ZH", 2, 330.0))):  # fmt: skip
            for take in (0, 1):
                write_wave(folder / f"{lang}_SPK_{number}_{take}.wav", voice(f0, 1.2, 2 * k + take), SR)
        (folder / "EN_SPK_7_0.wav").write_bytes(b"")  # a singer with one segment: left out
        return str(local_dir)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fetch)
    pairs = molab.soulx_eval_pairs(tmp_path / "run", SR)
    assert fetched and fetched[0][:2] == (molab.SOULX_EVAL_REPO, "dataset")
    assert all(pattern.startswith(("README", "soulx-singer-eval/audio/prompt/")) for pattern in fetched[0][2])
    names = [p.name for p in pairs]
    assert names[:4] == ["EN_SPK_00 as EN_SPK_01", "EN_SPK_01 as EN_SPK_10", "EN_SPK_10 as ZH_SPK_02",
                         "ZH_SPK_02 as EN_SPK_00"] and len(pairs) == 12  # fmt: skip
    group = {p.name.split(" as ")[1]: p.group for p in pairs}
    assert group == {"EN_SPK_00": "low", "EN_SPK_01": "high", "EN_SPK_10": "low", "ZH_SPK_02": "high"}
    assert len(molab.soulx_eval_pairs(tmp_path / "run", SR, most_pairs=4)) == 4
