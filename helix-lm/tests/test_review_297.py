# Copyright 2026 Nathan. Licensed under the Apache License, Version 2.0.
"""2.9.7: what a real song showed (TRISTREAM.md section 23), each fix with the fault it mends."""

from __future__ import annotations

import math
from pathlib import Path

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


# ------------------------------------------------------------------------------------------- the judge --
SR = 24000


def _voice(f0, seconds=1.6, seed=0):
    from helix_lm.audio.data import synthetic_voice

    return 0.5 * synthetic_voice(seconds, SR, f0=f0, seed=seed)


def _run_with_a_model(tmp_path, singers=("m1", "f2", "f8", "m3")):
    """A run folder with prepared clips of ``singers`` (two each), a codec and a best.pt of untrained weights."""
    import json

    import helix_lm.scripts.tristream_molab as molab
    from helix_lm.audio import MelCodec, SpeakerEncoder
    from helix_lm.audio.data import write_wave
    from helix_lm.music.tristream import TriStreamConfig, TriStreamForSinging

    root = tmp_path / "run"
    folder = root / "prepared" / "raw_vocalset"
    folder.mkdir(parents=True)
    clips = []
    for k, singer in enumerate(singers):
        for i, technique in enumerate(("belting", "plain")):
            stem = f"{singer}_take{i}_{technique}"
            write_wave(folder / f"{stem}.vocal.wav", _voice(150.0 + 30 * k + 20 * i, seed=len(clips)), SR)
            clips.append({"path": f"FULL/{singer}/{technique}/{stem}.wav", "accepted": True,
                          "tags": {"singer": f"vocalset/{singer}", "technique": technique, "f0_high": 300.0,
                                   "f0_low": 150.0, "accent": "unknown", "domain": "singing"}})  # fmt: skip
    (folder / "manifest.json").write_text(json.dumps({"clips": clips}))
    codec = MelCodec.tiny(64)
    molab.save_checkpoint({**codec.state(), "step": 1, "hours": 0.0}, root / "codec" / "codec.pt")
    cfg = TriStreamConfig.named("ts-tiny", frame_dim=codec.config.dim, semantic_codebook=64)
    speaker = SpeakerEncoder(frame_dim=codec.config.dim, embedding_dim=cfg.speaker_dim)
    molab.save_checkpoint({"model": TriStreamForSinging(cfg).state_dict(), "speaker": speaker.state_dict(),
                           "config": vars(cfg), "step": 1, "averaged": True},
                          root / "runs" / "ts-tiny" / "best.pt", backup=False)  # fmt: skip
    return root


def _no_judge(monkeypatch, reason="OSError: no route to huggingface.co"):
    """The voice judge cannot be loaded on this machine, and nobody asked for another."""
    import helix_lm.music.listen as listen

    monkeypatch.delenv("HELIX_LISTEN_JUDGE", raising=False)

    def refuse(cls, device=None):
        raise listen.JudgeUnavailable(f"the voice judge {listen.SV_MODEL} could not be loaded ({reason})")

    monkeypatch.setattr(listen.Judge, "speaker_verification", classmethod(refuse))


def test_the_voice_judge_needs_no_torchaudio_and_says_why_it_cannot_be_loaded(monkeypatch):
    """The second B300 run: the judge came back as None (the failure was caught and dropped), and the model's own
    speaker encoder heard the voices instead, on another scale. torchaudio is one thing that machine could lack."""
    import sys
    import types

    import helix_lm.music.listen as listen

    monkeypatch.delenv("HELIX_LISTEN_JUDGE", raising=False)
    monkeypatch.setitem(sys.modules, "torchaudio", None)  # importing it now fails, as on a machine without it
    transformers = types.SimpleNamespace(AutoFeatureExtractor=types.SimpleNamespace(),
                                         WavLMForXVector=types.SimpleNamespace())  # fmt: skip
    monkeypatch.setitem(sys.modules, "transformers", transformers)  # stand-ins: nothing is downloaded
    heard_at = []

    class Extractor:
        def __call__(self, wave, sampling_rate, return_tensors):
            heard_at.append((sampling_rate, len(wave)))
            return {"input_values": torch.as_tensor(wave)[None]}

    class Model:
        device = torch.device("cpu")

        def eval(self):
            return self

        def to(self, device):
            return self

        def __call__(self, input_values):
            spectrum = torch.fft.rfft(input_values[0])[:64].abs()
            return type("Out", (), {"embeddings": spectrum[None]})()

    transformers.AutoFeatureExtractor.from_pretrained = lambda name: Extractor()
    transformers.WavLMForXVector.from_pretrained = lambda name: Model()
    judge = listen.Judge.speaker_verification("cpu")
    wave = _voice(200.0, 1.0)
    assert judge.similarity(wave, wave, SR) == pytest.approx(1.0, abs=1e-5)
    assert heard_at[0] == (16000, 16000)  # a second at 24 kHz reaches the model as a second at 16 kHz

    def offline(name):
        raise OSError("We couldn't connect to 'https://huggingface.co' to load this file")

    transformers.WavLMForXVector.from_pretrained = offline
    with pytest.raises(listen.JudgeUnavailable, match="could not be loaded .OSError: We couldn't connect"):
        listen.Judge.speaker_verification("cpu")


def test_without_the_judge_nothing_is_picked_and_nothing_is_compared_and_both_say_so(tmp_path, monkeypatch):
    """Until 2.9.7 both went on with the model's own speaker encoder and did not say so."""
    from types import SimpleNamespace

    import helix_lm.music.listen as listen
    import helix_lm.scripts.tristream_molab as molab

    monkeypatch.setenv("HELIX_SESSION_HOURS", "0")
    said = []
    monkeypatch.setattr(molab, "log", lambda *parts: said.append(" ".join(map(str, parts))))
    root = _run_with_a_model(tmp_path)
    _no_judge(monkeypatch)
    cpu = torch.device("cpu")
    before = (root / "runs" / "ts-tiny" / "best.pt").read_bytes()
    molab.pick_by_listening(SimpleNamespace(size="ts-tiny", sample_rate=SR), root, molab.load_codec(root, cpu), cpu)
    assert any(line.startswith("!! train: the pick by listening failed (JudgeUnavailable") for line in said), said
    assert not any("listened to" in line for line in said) and not (root / "eval" / "pick.json").exists()
    assert (root / "runs" / "ts-tiny" / "best.pt").read_bytes() == before  # best.pt stays as it is
    with pytest.raises(listen.JudgeUnavailable):
        molab.head_to_head(SimpleNamespace(size="ts-tiny", sample_rate=SR), root, cpu)
    assert not (root / "eval" / "head_to_head.json").exists()
    with pytest.raises(listen.JudgeUnavailable):
        molab.judge_test(cpu)  # the check stage finds it before anything is spent


def test_the_pick_says_who_heard_the_voices(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    import helix_lm.scripts.tristream_molab as molab

    monkeypatch.setenv("HELIX_SESSION_HOURS", "0")
    monkeypatch.setenv("HELIX_LISTEN_JUDGE", "encoder")  # asked for by name: said, and written with the verdict
    said = []
    monkeypatch.setattr(molab, "log", lambda *parts: said.append(" ".join(map(str, parts))))
    root = _run_with_a_model(tmp_path)
    cpu = torch.device("cpu")
    molab.pick_by_listening(SimpleNamespace(size="ts-tiny", sample_rate=SR), root, molab.load_codec(root, cpu), cpu)
    assert any("HELIX_LISTEN_JUDGE=encoder: the voice is heard by the model's speaker encoder" in line
               for line in said), said  # fmt: skip
    # (named with its weights: what one copy of the encoder heard is never held against another's)
    assert json.loads((root / "eval" / "pick.json").read_text())["judge"].startswith("the model's speaker encoder (")


class _Scripted:
    """A judge that hears each try's voice as the next number of a list."""

    name = "a scripted judge"

    def __init__(self, scores):
        self.scores, self.heard = list(scores), 0

    def similarity(self, a, b, sample_rate):
        self.heard += 1
        return self.scores[(self.heard - 1) % len(self.scores)]


def _a_converter():
    import helix_lm.scripts.tristream_molab as molab  # noqa: F401  (the tiny pretrained stand-ins are set up)
    from helix_lm.audio import MelCodec, SpeakerEncoder
    from helix_lm.music.conversion import converter_from_state
    from helix_lm.music.tristream import TriStreamConfig, TriStreamForSinging

    torch.manual_seed(0)
    codec = MelCodec.tiny(64)
    cfg = TriStreamConfig.named("ts-tiny", frame_dim=codec.config.dim, semantic_codebook=64)
    speaker = SpeakerEncoder(frame_dim=codec.config.dim, embedding_dim=cfg.speaker_dim)
    state = {"model": TriStreamForSinging(cfg).state_dict(), "speaker": speaker.state_dict(), "config": vars(cfg)}
    return converter_from_state(state, codec, "cpu")


def test_tries_are_picked_by_the_judge_and_never_by_the_models_own_speaker_encoder(monkeypatch):
    """Measured on the second run's weights: the best of three by the model's own encoder was heard worse by WavLM
    (0.67) than a single take (0.71). The encoder no longer has a say in which try is kept."""
    from helix_lm.audio.singing import estimate_f0

    converter = _a_converter()
    assert converter.judge == "auto" and converter.candidates == 3  # WavLM, loaded when tries are first picked
    take, voice = _voice(180.0, 1.0, 1), _voice(240.0, 1.5, 2)
    f0 = estimate_f0(take[None], SR, float(converter.codec.config.frame_rate))[0]
    speaker = converter.embed(voice, SR)
    drawn = []
    sample = converter.model.sample

    def recording(*args, **kwargs):
        frames = sample(*args, **kwargs)
        drawn.append(frames)
        return frames

    monkeypatch.setattr(converter.model, "sample", recording)

    def never(*args, **kwargs):
        raise AssertionError("the model's own speaker encoder was asked which try to keep")

    monkeypatch.setattr(converter.speaker_encoder, "forward", never)
    # the three tries differ in nothing but the judge's verdict here: the second is heard nearest the voice
    monkeypatch.setattr(converter, "_heard", lambda *args, **kwargs: 0.0)
    converter.judge = _Scripted([0.2, 0.9, 0.5])
    converter.judge_weight = 100.0
    converter.calm = False  # the frames drawn are the frames heard: which try is kept can be told by the tensor
    decoded = []
    decode = converter.codec.decode_frames

    def decoding(frames):
        decoded.append(frames)
        return decode(frames)

    monkeypatch.setattr(converter.codec, "decode_frames", decoding)
    made, how = converter.convert(take, f0, speaker, SR, steps=2, reference=voice)
    assert len(drawn) == 3 and converter.judge.heard == 3
    assert decoded[-1] is drawn[1]  # the sound given back is the second try's
    assert bool(torch.isfinite(made).all())
    assert "the best of 3 tries" in how and "the voice heard by a scripted judge" in how


def test_a_judge_that_cannot_be_loaded_is_said_in_the_report_and_no_voice_picks(monkeypatch):
    from helix_lm.audio.singing import estimate_f0

    converter = _a_converter()
    _no_judge(monkeypatch)
    take, voice = _voice(180.0, 1.0, 1), _voice(240.0, 1.5, 2)
    f0 = estimate_f0(take[None], SR, float(converter.codec.config.frame_rate))[0]
    speaker = converter.embed(voice, SR)

    def never(*args, **kwargs):
        raise AssertionError("the model's own speaker encoder was asked which try to keep")

    monkeypatch.setattr(converter.speaker_encoder, "forward", never)
    made, how = converter.convert(take, f0, speaker, SR, steps=2, reference=voice)
    assert bool(torch.isfinite(made).all()) and converter.judge is None
    assert "the voice not heard: the voice judge microsoft/wavlm-base-plus-sv could not be loaded" in how


def test_the_fail_safe_loop_picks_its_first_draws_by_the_judge_or_by_pitch_alone(monkeypatch):
    from helix_lm.audio.singing import estimate_f0
    from helix_lm.music import failsafe
    from helix_lm.music.inputs import clip_inputs

    converter = _a_converter()
    take, voice = _voice(180.0, 1.0, 1), _voice(240.0, 1.5, 2)
    made = clip_inputs(converter.codec, converter.model.config, take[None], SR)
    batch = {"source": made["source"], "noise": made["noise"], "frames": made["frames"],
             "phonemes": torch.full((1, 1), -1, dtype=torch.long), "speaker": converter.embed(voice, SR),
             "semantic": made["semantic"]}  # fmt: skip
    f0 = estimate_f0(take[None], SR, float(converter.codec.config.frame_rate))[0][: made["frames"].shape[1]]
    asked = []

    def counting(codec, speaker_encoder, wave, reference):
        asked.append(1)
        return 0.9

    monkeypatch.setattr(failsafe, "voice_similarity", counting)
    gates = failsafe.Gates(max_rounds=1, steps=2, min_similarity=None, use_sketch_fallback=False,
                           frame_rate=float(converter.codec.config.frame_rate))  # fmt: skip
    judge = _Scripted([0.1, 0.8])
    failsafe.synthesize_with_gates(converter.model, converter.codec, batch, SR, f0, reference_wave=voice,
                                   source_wave=take, gates=gates, tries=2, judge=judge,
                                   speaker_encoder=converter.speaker_encoder)  # fmt: skip
    assert judge.heard == 2 and not asked  # each draw heard by the judge; the encoder not asked
    failsafe.synthesize_with_gates(converter.model, converter.codec, batch, SR, f0, reference_wave=voice,
                                   source_wave=take, gates=gates, tries=2, judge=None,
                                   speaker_encoder=converter.speaker_encoder)  # fmt: skip
    assert not asked  # without a judge the pitch picks alone: the encoder is still not asked


# ------------------------------------------------------------------ the lock: a score that was reached stays --
def _heard(voice=0.74, male=None, female=None, words=0.87, onsets=0.93, clarity=17.9, lost=0.039, tone=0.20):
    """A listening of two conversions, one into a man's voice and one into a woman's."""
    from helix_lm.music.listen import heard_from

    male, female = (voice if male is None else male), (voice if female is None else female)
    row = {"old_voice": 0.30, "clarity_db": clarity, "notes_lost": lost, "words": words, "onsets": onsets,
           "liveliness": tone, "top_movement": 0.95, "warble": 1.05}  # fmt: skip
    return heard_from([{**row, "group": "male", "voice": male}, {**row, "group": "female", "voice": female}])


def test_weights_are_kept_only_when_no_score_falls_and_one_rises():
    """The owner, 6 December 2026: "one score keeps going up while one goes down, it's like rolling a dice. I want
    each high score to stay locked and continue to grow". best.pt was kept by the flow score, which says nothing
    of these, and the end of training chose between two sets of weights by the voice alone."""
    from helix_lm.music.listen import falls_said, measures, ratchet

    kept, records, fell, rose = ratchet(_heard(), None)
    assert kept and not fell and records == measures(_heard())  # the first listening sets the highs
    # the voice up and the sound down: not kept, and what fell is named with the high it fell from
    worse = _heard(voice=0.80, clarity=17.0)
    kept, after, fell, rose = ratchet(worse, records)
    assert not kept and after == records and fell == ["clarity_db"] and "voice" in rose
    assert falls_said(measures(worse), records, fell) == "clarity 17.0 dB (its high 17.9 dB)"
    # the men's voices down under a mean that rose: not kept either
    kept, _, fell, _ = ratchet(_heard(male=0.70, female=0.84), records)
    assert not kept and fell == ["voice:male"]
    # nothing down and nothing up: the weights locked stay
    kept, _, fell, rose = ratchet(_heard(voice=0.745, clarity=18.1), records)
    assert not kept and not fell and not rose
    # everything held and the voice up: kept, and each high is the best of the two
    kept, after, fell, rose = ratchet(_heard(voice=0.78, clarity=17.6), records)
    assert kept and not fell and {"voice", "margin", "voice:male", "voice:female"} == set(rose)
    assert after["voice"] == pytest.approx(0.78) and after["clarity_db"] == pytest.approx(17.9)
    # a measure cannot slide down a little at a time: the next weights are held to the high, not to the last kept
    kept, _, fell, _ = ratchet(_heard(voice=0.80, clarity=17.3), after)
    assert not kept and fell == ["clarity_db"]


def test_what_is_locked_never_goes_down_whatever_the_weights_do():
    import random

    from helix_lm.music.listen import GROUP_LOCK, LOCKS, measures, ratchet

    draw = random.Random(7)
    records, kept_count = None, 0
    for _ in range(400):  # weights that wander: every measure up or down by a little, as from one save to the next
        heard = _heard(male=0.70 + draw.uniform(-0.08, 0.12), female=0.80 + draw.uniform(-0.08, 0.1),
                       words=0.87 + draw.uniform(-0.03, 0.03), onsets=0.93 + draw.uniform(-0.08, 0.06),
                       clarity=17.9 + draw.uniform(-1.5, 1.5), lost=0.039 + draw.uniform(-0.02, 0.02),
                       tone=0.2 + draw.uniform(-0.1, 0.1))  # fmt: skip
        kept, after, _, _ = ratchet(heard, records)
        if kept:
            kept_count += 1
            now = measures(heard)
            for name, high in (records or {}).items():  # what is handed on holds every high from before
                way, least = GROUP_LOCK if name.startswith("voice:") else LOCKS[name]
                assert way * (now[name] - high) >= -least - 1e-9, (name, now[name], high)
                assert way * (after[name] - high) >= -1e-12  # and no high is ever lowered
            records = after
        else:
            assert after == records
    assert kept_count >= 3  # and it still grows: some weights did hold everything and raise something


def test_a_high_that_cannot_be_shown_to_hold_is_not_held_and_onsets_count_up_to_all_of_them():
    import math

    from helix_lm.music.listen import measures, ratchet

    records = measures(_heard())
    unread = _heard(voice=0.80, words=math.nan)  # the words could not be measured this time
    kept, _, fell, _ = ratchet(unread, records)
    assert not kept and fell == ["words"]
    # more than all of the take's onsets is not more of them kept: a high above 1 would never be held again
    assert measures(_heard(onsets=1.4))["onsets"] == 1.0
    kept, _, fell, _ = ratchet(_heard(voice=0.80, onsets=1.0), measures(_heard(onsets=1.4)))
    assert kept and not fell


def _weights(root, name, step, mark, **more):
    """Averaged weights in ``runs/ts-tiny/<name>`` whose first number is ``mark`` (so a test can tell them apart);
    ``latest.pt`` holds them as a run's last averaged weights."""
    import helix_lm.scripts.tristream_molab as molab

    run = root / "runs" / "ts-tiny"
    state = torch.load(run / "best.pt", map_location="cpu") if (run / "best.pt").exists() else None
    if state is None:
        state = torch.load(run / "voice.pt", map_location="cpu")
    model = {k: v.clone() for k, v in state["model"].items()}
    first = next(iter(model))
    model[first].view(-1)[0] = float(mark)
    made = {"speaker": state["speaker"], "config": state["config"], "step": step, "hours": step / 1000.0, **more}
    if name == "latest.pt":
        made.update(model=model, ema_model=model, ema_speaker=state["speaker"])
    else:
        made.update(model=model, averaged=True)
    molab.save_checkpoint(made, run / name, backup=False)


def _scripted_hear(monkeypatch, script, heard_as):
    """Every listening returns what ``script`` says of the weights (their mark), the strength, whether the singer
    heard is hidden and where the flow finishes; ``heard_as`` is given each key in the order it was heard."""
    import helix_lm.music.listen as listen

    def hear(converter, pairs, sample_rate, judge, keep=None):
        mark = int(round(float(next(iter(converter.model.state_dict().values())).view(-1)[0])))
        key = (mark, converter.base_strength, converter.hide_voice, converter.finish_at)
        heard_as.append(key)
        for want, result in script.items():
            if all(a is None or a == b for a, b in zip(want, key, strict=True)):
                return result
        raise AssertionError(f"nothing scripted for {key}")

    monkeypatch.setattr(listen, "hear", hear)


def _pick(root):
    from types import SimpleNamespace

    import helix_lm.scripts.tristream_molab as molab

    cpu = torch.device("cpu")
    molab.pick_by_listening(SimpleNamespace(size="ts-tiny", sample_rate=SR), root, molab.load_codec(root, cpu), cpu)


def _mark_of(path):
    return int(round(float(next(iter(torch.load(path, map_location="cpu")["model"].values())).view(-1)[0])))


def test_the_end_of_training_hands_on_the_locked_weights_unless_others_hold_every_high_and_raise_one(
    tmp_path, monkeypatch
):
    import json

    import helix_lm.scripts.tristream_molab as molab

    monkeypatch.setenv("HELIX_SESSION_HOURS", "0")
    monkeypatch.setenv("HELIX_LISTEN_JUDGE", "encoder")
    said = []
    monkeypatch.setattr(molab, "log", lambda *parts: said.append(" ".join(map(str, parts))))
    root = _run_with_a_model(tmp_path)
    run = root / "runs" / "ts-tiny"
    _weights(root, "voice.pt", 40, mark=1)   # the weights handed on before
    _weights(root, "best.pt", 60, mark=2)    # the flow's best: a better voice, a worse sound
    _weights(root, "latest.pt", 70, mark=3)  # the last ones: a better voice again, and words lost
    heard_as = []
    plain = (None, None, None)
    _scripted_hear(monkeypatch, {(1, *plain): _heard(), (2, *plain): _heard(voice=0.80, clarity=16.9),
                                 (3, *plain): _heard(voice=0.82, words=0.84)}, heard_as)  # fmt: skip
    _pick(root)
    text = "\n".join(said)
    assert [key[0] for key in heard_as[:3]] == [1, 2, 3], text  # the locked ones first, the others against them
    assert "best.pt (step 60) is not kept (clarity 16.9 dB (its high 17.9 dB))" in text, text
    assert "the last averaged weights (step 70) is not kept (words 0.840 (its high 0.870))" in text, text
    # what is handed on is the weights that hold every high: best.pt is them, by a second name for the file
    assert _mark_of(run / "best.pt") == 1 and (run / "best.pt").samefile(run / "voice.pt")
    side = json.loads((run / "best.json").read_text())
    assert side["step"] == 40 and side["records"]["voice"] == pytest.approx(0.74)
    # older than the best.pt they replace: said beside them, or the push is refused and a pull brings 60 back
    assert side["supersedes"] == 60 and "supersedes" not in json.loads((run / "voice.json").read_text())
    verdict = json.loads((root / "eval" / "pick.json").read_text())
    assert verdict["kept"] == "locked" and verdict["step"] == 40
    assert [e["kept"] for e in verdict["listenings"][:3]] == [True, False, False]
    assert verdict["listenings"][1]["fell"] == ["clarity_db"] and "voice" in verdict["listenings"][1]["rose"]
    # the story of the listenings goes to the Hub with the scores
    story = json.loads((root / "eval" / "listen.json").read_text())
    assert story["locked_step"] == 40 and story["records"]["voice"] == pytest.approx(0.74)
    assert [e["what"] for e in story["heard"][:3]] == ["voice.pt", "best.pt", "the last averaged weights"]

    # weights that hold everything and raise the voice take their place, and the highs go up with them
    _weights(root, "latest.pt", 90, mark=4)
    heard_as.clear()
    said.clear()
    _scripted_hear(monkeypatch, {(1, *plain): _heard(), (4, *plain): _heard(voice=0.79, clarity=17.7)}, heard_as)
    _pick(root)
    text = "\n".join(said)
    assert "the last averaged weights (step 90) holds every high and raises" in text, text
    assert _mark_of(run / "best.pt") == 4 and (run / "best.pt").samefile(run / "voice.pt")
    side = json.loads((run / "voice.json").read_text())
    assert side["step"] == 90 and side["records"]["voice"] == pytest.approx(0.79)
    assert side["records"]["clarity_db"] == pytest.approx(17.9)  # each high is the best over everything kept
    assert "supersedes" not in json.loads((run / "best.json").read_text())


def test_older_weights_handed_on_are_not_refused_by_the_push_nor_brought_back_by_a_pull(tmp_path):
    """The push is refused when the Hub holds a checkpoint further on than this machine's (hub_ahead), and a pull
    brings a checkpoint with more steps back: both would undo a pick of older weights."""
    import json
    from types import SimpleNamespace

    import helix_lm.scripts.tristream_molab as molab

    root = tmp_path / "run"
    run = root / "runs" / "ts-tiny"
    run.mkdir(parents=True)
    tiny = {"model": {"w": torch.zeros(2)}, "speaker": {}, "config": {}, "averaged": True}
    molab.save_checkpoint({**tiny, "step": 60}, run / "best.pt", backup=False)
    assert molab.superseding(run / "best.pt", 70) == {}  # going on: nothing to say
    assert molab.superseding(run / "best.pt", 40) == {"supersedes": 60}
    molab.save_checkpoint({**tiny, "step": 40, **molab.superseding(run / "best.pt", 40)}, run / "best.pt",
                          backup=False)  # fmt: skip
    assert molab.superseding(run / "best.pt", 40) == {"supersedes": 60}  # written again at its step: still said
    hub = tmp_path / "hub" / "checkpoints" / "runs" / "ts-tiny"
    hub.mkdir(parents=True)
    (hub / "best.json").write_text(json.dumps({"step": 60, "hours": 0.06}))

    class Api:
        def get_paths_info(self, repo, names):
            return [SimpleNamespace(path=name) for name in names if (tmp_path / "hub" / name).exists()]

        def hf_hub_download(self, repo, name, local_dir=None):
            return str(tmp_path / "hub" / name)

    files = [(run / "best.pt", "checkpoints/runs/ts-tiny/best.pt"),
             (run / "best.json", "checkpoints/runs/ts-tiny/best.json")]  # fmt: skip
    assert molab.hub_ahead(Api(), "owner/repo", root, files) is None
    (run / "best.json").write_text(json.dumps({"step": 40, "hours": 0.04}))  # without it: refused
    assert "step 60 on the Hub" in molab.hub_ahead(Api(), "owner/repo", root, files)
    # and the locked weights travel with the others
    names = [remote for _, remote in molab.checkpoint_files(root, "ts-tiny")]
    assert names[-3:] == ["checkpoints/runs/ts-tiny/best.pt", "checkpoints/runs/ts-tiny/voice.pt",
                          "checkpoints/runs/ts-tiny/contender.pt"]  # (2.9.8: and the contender)


def test_a_setting_is_saved_with_the_weights_only_when_it_is_better_and_no_high_falls(tmp_path, monkeypatch):
    import json

    import helix_lm.scripts.tristream_molab as molab
    from helix_lm.music.conversion import converter_from_state
    from helix_lm.music.style import VoiceStyle

    monkeypatch.setenv("HELIX_SESSION_HOURS", "0")
    monkeypatch.setenv("HELIX_LISTEN_JUDGE", "encoder")
    said = []
    monkeypatch.setattr(molab, "log", lambda *parts: said.append(" ".join(map(str, parts))))
    root = _run_with_a_model(tmp_path)
    run = root / "runs" / "ts-tiny"
    state = torch.load(run / "best.pt", map_location="cpu")
    state["config"]["guide_prompt"] = True  # a model taught for guidance: the strength scales it
    molab.save_checkpoint(state, run / "best.pt", backup=False)
    _weights(root, "best.pt", 50, mark=1)
    heard_as = []
    base = _heard()
    _scripted_hear(monkeypatch, {
        (1, 1.0, True, 0.7): base,
        (1, 1.0, True, 1.0): base,                                    # the other samplers: no better
        (1, 1.0, False, None): _heard(words=0.90, male=0.71, female=0.77),  # more words; the men's voices lost
        (1, 1.5, True, None): _heard(voice=0.78, onsets=0.85),        # a better voice, and consonants lost
        (1, 2.0, True, None): _heard(voice=0.77, clarity=18.0),       # a better voice, nothing lost
    }, heard_as)  # fmt: skip
    _pick(root)
    text = "\n".join(said)
    assert [key[1:3] for key in heard_as] == [(1.0, True)] * 3 + [(1.0, False), (1.5, True), (2.0, True)], heard_as
    # the rule of 2.9.6 looks at the mean of the voice, which is where it was: the lock sees the men's voices fall
    assert ("the singer heard not hidden is better by its own rule and is not taken: voice into a male voice 0.710 "
            "(its high 0.740)") in text, text  # fmt: skip
    assert "strength 1.5 is better by its own rule and is not taken: onsets 0.85 (its high 0.93)" in text, text
    assert "strength 2 is better and no high falls" in text, text
    kept = torch.load(run / "best.pt", map_location="cpu")
    assert (kept["strength"], kept["hide_voice"], kept["sampler"]) == (2.0, True, dict(molab.SAMPLERS[0]))
    assert kept["records"]["voice"] == pytest.approx(0.77) and kept["records"]["onsets"] == pytest.approx(0.93)
    side = json.loads((run / "best.json").read_text())
    assert side["strength"] == 2.0 and side["hide_voice"] is True and side["listened"]["judge"].startswith("the model")
    # the converter reads it: the guidance on the voice, 2 at strength 1, is 3 at strength 2
    codec = molab.load_codec(root, torch.device("cpu"))
    converter = converter_from_state(kept, codec, "cpu")
    assert converter.base_strength == 2.0 and converter.guidance == pytest.approx(3.0)
    plain = converter_from_state({k: v for k, v in kept.items() if k != "strength"}, codec, "cpu")
    assert plain.base_strength == 1.0 and plain.guidance == pytest.approx(2.0)
    # a style asked for presses on that strength, and the two together never pass 2
    half = converter_from_state({**kept, "strength": 1.5}, codec, "cpu")
    VoiceStyle(strength=1.0).apply(half)
    assert half.guidance == pytest.approx(2.5)
    VoiceStyle(strength=2.0).apply(half)
    assert half.guidance == pytest.approx(3.0)
    VoiceStyle(strength=0.5).apply(half)
    assert half.guidance == pytest.approx(1.75)
    with pytest.raises(ValueError, match="strength of 3"):
        converter_from_state({**kept, "strength": 3.0}, codec, "cpu")


def test_a_pick_that_cannot_listen_hands_on_the_locked_weights_and_not_the_flows_best(tmp_path, monkeypatch):
    import helix_lm.scripts.tristream_molab as molab

    monkeypatch.setenv("HELIX_SESSION_HOURS", "0")
    said = []
    monkeypatch.setattr(molab, "log", lambda *parts: said.append(" ".join(map(str, parts))))
    root = _run_with_a_model(tmp_path)
    run = root / "runs" / "ts-tiny"
    _weights(root, "voice.pt", 40, mark=1, records={"voice": 0.74}, listened={"pairs": "x", "judge": "y"})
    _weights(root, "best.pt", 60, mark=2)
    _no_judge(monkeypatch)
    _pick(root)
    text = "\n".join(said)
    assert "!! train: the pick by listening failed (JudgeUnavailable" in text, text
    assert "voice.pt (step 40), the weights whose highs are locked, is handed on as best.pt" in text, text
    assert _mark_of(run / "best.pt") == 1 and molab.checkpoint_meta(run / "best.pt")["supersedes"] == 60


def _one_judge(monkeypatch):
    """The encoder judge of the tests under one name whatever weights it holds. It is named with a hash of its
    weights (what one judge heard is never held against what another heard), and the averaged speaker encoder
    moves every few steps: whether the weights a listening kept had the judge's own weights depended on how many
    steps a machine took in a few seconds, and with it whether the end of the stage read the highs or measured
    them again. The paid run's judge is WavLM, which has one name."""
    import helix_lm.scripts.tristream_molab as molab

    named_by_weights = molab.listening_judge

    def listening_judge(device, codec, encoder):
        judge = named_by_weights(device, codec, encoder)
        judge.name = "the model's speaker encoder (the tests' one judge)"
        return judge

    monkeypatch.setattr(molab, "listening_judge", listening_judge)


def test_training_locks_the_weights_handed_on_and_takes_only_weights_that_hold_every_high(tmp_path, monkeypatch):
    """The paid run's path: a run that ended before (best.pt, a train marker, no voice.pt, as 2.9.6 left it) goes
    on. The weights handed on are kept and heard first; then the averaged weights are heard as training goes, and
    kept only when nothing they score falls."""
    import json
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
    # a first run locks nothing while it trains, and its end sets the highs
    text = "\n".join(said)
    assert "no weights were handed on before this stage, so nothing is locked yet" in text, text
    assert json.loads((run / "voice.json").read_text())["records"]["voice"] == pytest.approx(0.74)
    # as 2.9.6 left a run: best.pt and the train marker, and nothing locked. Its weights are marked to be told
    handed_on = molab.checkpoint_meta(run / "best.pt")["step"]
    _weights(root, "best.pt", handed_on, mark=1)
    for name in ("voice.pt", "voice.json"):
        (run / name).unlink()
    (root / "eval" / "listen.json").unlink()
    later = iter([_heard(voice=0.80, clarity=16.9),   # a better voice and a worse sound: not kept
                  _heard(voice=0.78, clarity=17.7)])  # a better voice, the sound held: kept
    after = _heard(voice=0.78, clarity=17.7)          # and from then on the same: nothing rises

    def hear(converter, pairs, sample_rate, judge, keep=None):
        mark = int(round(float(next(iter(converter.model.state_dict().values())).view(-1)[0])))
        return base if mark == 1 else next(later, after)

    monkeypatch.setattr(listen, "hear", hear)
    said.clear()
    assert train(0.006, "--listen-hours", "0.000001") == 0, "\n".join(said[-20:])
    text = "\n".join(said)
    assert f"best.pt (step {handed_on}), the weights handed on before this stage, is kept as voice.pt" in text, text
    assert f"train: locked at step {handed_on}: voice 0.740" in text, text
    story = json.loads((root / "eval" / "listen.json").read_text())
    heard = story["heard"]
    assert heard[0]["what"] == "voice.pt" and heard[0]["heard"]["voice"] == pytest.approx(0.74)
    during = [e for e in heard if e["what"] == "the averaged weights"]
    assert len(during) >= 3, text  # one after every step
    assert during[0]["kept"] is False and during[0]["fell"] == ["clarity_db"] and "voice" in during[0]["rose"]
    assert f"not kept (clarity 16.9 dB (its high 17.9 dB)): voice.pt stays at step {handed_on}" in text, text
    assert during[1]["kept"] is True and "voice" in during[1]["rose"]
    assert f"rose: kept as voice.pt (it was step {handed_on})" in text, text
    assert all(e["kept"] is False and not e["fell"] for e in during[2:])  # nothing rose again
    assert "not kept (nothing rose over its high)" in text, text
    # what the stage hands on is the weights the second listening kept: every high held, the voice up
    locked = during[1]["step"]
    assert story["locked_step"] == locked and story["records"]["voice"] == pytest.approx(0.78)
    assert story["records"]["clarity_db"] == pytest.approx(17.9)  # the best of everything kept
    side = json.loads((run / "best.json").read_text())
    assert side["step"] == locked and (run / "best.pt").samefile(run / "voice.pt") and _mark_of(run / "best.pt") != 1
    assert side["records"]["voice"] == pytest.approx(0.78)


# ------------------------------------------------- the next model of the family: trained on from the one handed on --
def test_a_new_release_goes_back_to_best_pt_once_more_and_a_restart_in_its_hours_does_not(tmp_path, monkeypatch):
    """The plan of the next run (TRISTREAM_HANDOVER.md, 4): training from best.pt, with new lessons. The run it
    goes on from went back to best.pt once before (step 7,645, in 2.9.3), and --from-best works once per run: the
    next model would have been trained on from latest.pt, the steps after the weights handed on."""
    from types import SimpleNamespace

    import helix_lm.scripts.tristream_molab as molab

    said = []
    monkeypatch.setattr(molab, "log", lambda *parts: said.append(" ".join(map(str, parts))))
    run = tmp_path / "runs" / "ts-tiny"
    cpu = torch.device("cpu")

    def checkpoint(path, step, **more):
        molab.save_checkpoint({"model": {"w": torch.zeros(2)}, "speaker": {"w": torch.zeros(2)}, "step": step,
                               "hours": step / 1000, **more}, path, backup=False)  # fmt: skip
        return molab.load_checkpoint(path, cpu, "test")

    latest = checkpoint(run / "latest.pt", 45400, restarted_from=7645)  # as the run of 2.9.6 left it
    checkpoint(run / "best.pt", 44313, averaged=True)
    best_file = run / "best.pt"
    # the same cell again: not again, as before
    assert molab.best_to_go_on_from(SimpleNamespace(from_best=True), latest, best_file, cpu) is None
    assert molab.best_to_go_on_from(SimpleNamespace(from_best=True, release=""), latest, best_file, cpu) is None
    # the next release: once more, to the weights handed on
    next_one = SimpleNamespace(from_best=True, release="2.1", size="ts-tiny")
    assert molab.new_release(tmp_path, next_one)
    kept = molab.best_to_go_on_from(next_one, latest, best_file, cpu)
    assert kept is not None and kept["step"] == 44313
    assert any("release 2.1 is asked for" in line and "goes back to best.pt once more" in line for line in said)
    # the flag alone does nothing, and a release is not a reason to go back without it
    assert molab.best_to_go_on_from(SimpleNamespace(from_best=False, release="2.1"), latest, best_file, cpu) is None
    # once it trains as 2.1 (its checkpoint says so), a start in the middle of its hours goes on from latest.pt
    going = checkpoint(run / "latest.pt", 46000, restarted_from=44313, release="2.1")
    assert molab.checkpoint_meta(run / "latest.pt")["release"] == "2.1" and not molab.new_release(tmp_path, next_one)
    assert molab.best_to_go_on_from(next_one, going, best_file, cpu) is None
    # and the release after that goes back once more
    later = SimpleNamespace(from_best=True, release="2.2", size="ts-tiny")
    assert molab.new_release(tmp_path, later) and molab.best_to_go_on_from(later, going, best_file, cpu) is not None
    assert not molab.new_release(tmp_path, SimpleNamespace(release="", size="ts-tiny"))  # no release asked for


def test_the_teacher_plans_again_for_a_new_release_and_not_for_a_run_in_the_middle_of_its_hours(tmp_path, monkeypatch):
    """The next run's plan gives the teacher hours for more pairs. A run that had trained got none, whatever the
    hours: its stage was done for good (the first plan was made whole), and "the singing model has trained
    already". On the Hub: 16,098 pairs made in 0.56 h of the 2 h given, exhausted."""
    import json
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
    root = tmp_path
    folder = root / "prepared" / "raw_vocalset"
    folder.mkdir(parents=True)
    clips = []
    for s, f0 in enumerate((120.0, 180.0, 260.0, 330.0)):
        for k, (technique, domain) in enumerate((("belting", "singing"), ("plain", "speech"))):
            stem = f"x{s}_take_{k}"
            write_wave(folder / f"{stem}.vocal.wav", 0.5 * synthetic_voice(3.0, SR, f0=f0 * (1 + 0.1 * k), seed=s), SR)
            clips.append({"path": f"/data/{stem}.wav", "seconds": 3.0, "accepted": True, "reason": "",
                          "tags": {"singer": f"x{s}", "technique": technique, "domain": domain,
                                   "f0_low": 0.8 * f0, "f0_high": 1.2 * f0}})  # fmt: skip
    (folder / "manifest.json").write_text(json.dumps({"clips": clips}))
    args = SimpleNamespace(root=str(root), sample_rate=SR, clip_seconds=2.0, units=16, unit_clips=8, allow_cpu=True,
                           hf_repo="", public=False, teacher_hours=0.5, teacher_pairs=4, teacher_speech=0.35,
                           teacher_prompt_seconds=1.0, teacher_batch=2, teacher_steps=2, teacher_drop=0.0,
                           teacher_keep_all=True, size="ts-tiny", release="")  # fmt: skip
    molab.stage_units(args)
    molab.stage_teacher(args)
    rows = lambda: len((root / "teacher" / "pairs.jsonl").read_text().splitlines())  # noqa: E731
    assert rows() == 4 and molab.complete(root, "teacher", args)
    # the model trains, and a later start asks for more pairs: none are made (as before)
    molab.save_checkpoint({"step": 10, "hours": 0.1}, root / "runs" / "ts-tiny" / "latest.pt", backup=False)
    args.teacher_pairs = 8
    assert molab.complete(root, "teacher", args)
    molab.stage_teacher(args)
    assert rows() == 4 and any("has trained already; no more pairs are made" in line for line in said), said
    # the next release asks for them: the stage is open again, and makes the pairs it did not have
    args.release = "2.1"
    assert not molab.complete(root, "teacher", args)
    molab.stage_teacher(args)
    assert rows() == 8, "\n".join(said)
    assert json.loads((root / "teacher" / "state.json").read_text())["release"] == "2.1"
    assert molab.complete(root, "teacher", args)  # planned for 2.1, and made whole
    assert len(json.loads((root / "teacher" / "manifest.json").read_text())["pairs"]) == 8  # the old ones are kept
    # once the model trains as 2.1, the pairs are settled again
    molab.save_checkpoint({"step": 20, "hours": 0.2, "release": "2.1"}, root / "runs" / "ts-tiny" / "latest.pt",
                          backup=False)  # fmt: skip
    args.teacher_pairs = 12
    assert molab.complete(root, "teacher", args)
    molab.stage_teacher(args)
    assert rows() == 8


# --------------------------------------------------------------- GTSinger: 20 more voices that sing songs --
def _gtsinger_on_the_hub(folder):
    """A few takes laid out as the set is on the Hub, and what is there besides them."""
    from helix_lm.audio.data import write_wave

    takes = [
        ("English/EN-Alto-1/Breathy/all is found/Breathy_Group/0000.wav", 220.0),
        ("English/EN-Alto-1/Breathy/all is found/Control_Group/0000.wav", 220.0),
        ("English/EN-Alto-1/Breathy/all is found/Paired_Speech_Group/0000.wav", 200.0),
        ("English/EN-Alto-1/Vibrato/all is found/Control_Group/0000.wav", 230.0),  # the same song, another folder
        ("English/EN-Alto-2/Mixed_Voice_and_Falsetto/A Thousand Years/Falsetto_Group/0000.wav", 330.0),
        ("English/EN-Alto-2/Mixed_Voice_and_Falsetto/A Thousand Years/Mixed_Voice_Group/0000.wav", 300.0),
        ("Korean/KO-Tenor-1/Breathy/EYES, NOSE, LIPS/Breathy_Group/0001.wav", 150.0),
        ("Italian/IT-Bass-1/Breathy/Con ardore/Paired_Speech_Group/0003.wav", 110.0),
        ("processed/English/EN-Alto-1/0000.wav", 220.0),  # not a take: left where it is
    ]
    for k, (name, f0) in enumerate(takes):
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        write_wave(path, _voice(f0, seconds=1.0, seed=k), SR)
    return takes


def test_every_gtsinger_take_gets_a_name_of_its_own_that_says_who_sings_and_how(tmp_path, monkeypatch):
    """GTSinger names every take 0000.wav on, in a folder for its singer, technique, song and group. The prepare
    stage keeps a clip by its file name: read as it is laid out, all but the first 0000.wav would be turned away
    as "same file name"."""
    import huggingface_hub

    import helix_lm.scripts.tristream_molab as molab

    said = []
    monkeypatch.setattr(molab, "log", lambda *parts: said.append(" ".join(map(str, parts))))
    monkeypatch.setattr(molab, "token", lambda: None)
    cache, folder = tmp_path / "hf" / "gtsinger", tmp_path / "raw" / "gtsinger"
    asked = []

    def fetch(repo, **how):
        asked.append((repo, how))
        _gtsinger_on_the_hub(cache)
        return str(cache)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fetch)
    # a set that came in part (a Hub that could not be reached) is not whole: said, and fetched again next time
    assert molab.fetch_gtsinger(folder, "AaronZ345/GTSinger", cache) == 0
    assert any(line.startswith("!! gtsinger: 8 takes of 4 singers") and "not whole" in line for line in said), said
    assert not (folder / ".fetched").exists() and not molab.source_on_disk(tmp_path / "raw" / "nothing")
    assert asked[0][1]["allow_patterns"] == ["*.wav"] and asked[0][1]["ignore_patterns"] == ["processed/*"]
    monkeypatch.setattr(molab, "GTSINGER_LEAST", (4, 8))
    assert molab.fetch_gtsinger(folder, "AaronZ345/GTSinger", cache) == 8
    names = sorted(p.name for p in folder.glob("*.wav"))
    assert len(names) == 8 == len(set(names)), names  # every take once, and nothing of processed/
    assert all(" " not in name and "," not in name for name in names)
    assert (folder / names[0]).samefile(next(p for p in cache.rglob("*.wav") if p.stat().st_ino ==
                                             (folder / names[0]).stat().st_ino and p.parent != folder))  # fmt: skip
    # whole: not fetched a second time
    assert molab.fetch_gtsinger(folder, "AaronZ345/GTSinger", cache) == 8 and len(asked) == 2
    assert molab.source_on_disk(folder)
    by_name = {name: (molab.gtsinger_singer(folder / name), molab.gtsinger_technique(folder / name),
                      molab.spoken_take(folder / name)) for name in names}  # fmt: skip
    assert sorted(set(by_name.values())) == [
        ("gtsinger/EN-Alto-1", "breathy", False), ("gtsinger/EN-Alto-1", "plain", False),
        ("gtsinger/EN-Alto-1", "plain", True), ("gtsinger/EN-Alto-2", "falsetto", False),
        ("gtsinger/EN-Alto-2", "mixedvoice", False), ("gtsinger/IT-Bass-1", "plain", True),
        ("gtsinger/KO-Tenor-1", "breathy", False),
    ]  # fmt: skip
    # the two plain takes of one song, one from each technique's folder, are two clips
    assert sum(value == ("gtsinger/EN-Alto-1", "plain", False) for value in by_name.values()) == 2
    assert molab.gtsinger_name(Path("processed/English/EN-Alto-1/Breathy/x/y/0000.wav")) is None
    assert molab.gtsinger_name(Path("English/EN-Alto-1/Breathy/song/Breathy_Group/0000.json")) is None
    # the listenings sum the voice up for men and women apart: the name says which
    assert [molab.voice_group(s) for s in ("gtsinger/IT-Bass-1", "gtsinger/KO-Tenor-1", "gtsinger/EN-Alto-2",
                                           "gtsinger/ES-Soprano-1", "vocalset/m3", "vocalset/f2", "upload")] == [
        "male", "male", "female", "female", "male", "female", ""]  # fmt: skip


def test_gtsinger_is_trained_on_only_when_the_run_takes_non_commercial_sets(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    import helix_lm.scripts.tristream_molab as molab

    assert "raw/gtsinger" in molab.NONCOMMERCIAL_FOLDERS and "raw/gtsinger" in molab.PREPARE_FOLDERS
    assert "gtsinger" not in molab.RESEARCH_SOURCES and "gtsinger" not in molab.CLEAN_SOURCES
    closed = SimpleNamespace(train_on_noncommercial=False, skip=[], emilia_hours=0)
    taken = SimpleNamespace(train_on_noncommercial=True, skip=["dagstuhl-choirset", "esmuc"], emilia_hours=0)
    assert "gtsinger" not in molab.wanted_sources(tmp_path, closed)
    assert molab.wanted_sources(tmp_path, taken) == ["vocalset", "gtsinger", "m4singer", "opensinger"]  # (2.9.9)
    # prepared by a run that took it, and met by one that does not: left out, as the other such sets are
    folder = tmp_path / "prepared" / "raw_gtsinger"
    folder.mkdir(parents=True)
    from helix_lm.audio.data import write_wave

    stem = "EN-Alto-1_breathy_0ec1a006_0000"
    write_wave(folder / f"{stem}.vocal.wav", _voice(220.0, seconds=1.0), SR)
    (folder / "manifest.json").write_text(json.dumps({"clips": [
        {"path": f"/data/raw/gtsinger/{stem}.wav", "accepted": True,
         "tags": {"singer": "gtsinger/EN-Alto-1", "technique": "breathy", "domain": "singing"}}]}))  # fmt: skip
    monkeypatch.setattr(molab, "SAID", set())
    monkeypatch.setattr(molab, "log", lambda *parts: None)
    assert molab.prepared_records(tmp_path, closed) == []
    assert [r["tags"]["singer"] for r in molab.prepared_records(tmp_path, taken)] == ["gtsinger/EN-Alto-1"]
    # the disk the run asks for counts the set, its prepared takes, and the pairs asked for
    more = ["m4singer", "opensinger"]  # (2.9.9's sets have their own sum in test_review_299)
    plan = SimpleNamespace(emilia_hours=0.0, teacher_hours=1.0, teacher_pairs=0, size="ts-765m", skip=more,
                           train_on_noncommercial=False)  # fmt: skip
    plain = molab.disk_needed_gb(plan)
    plan.train_on_noncommercial = True
    assert molab.disk_needed_gb(plan) == pytest.approx(plain + 36.0 + 0.18 * 97)
    plan.teacher_pairs = 2 * 16098
    assert molab.disk_needed_gb(plan) == pytest.approx(plain + 36.0 + 0.18 * 97 + 12.9)
    plan.skip = ["gtsinger", *more]
    assert molab.disk_needed_gb(plan) == pytest.approx(plain + 12.9)


def test_a_voice_score_is_read_against_what_two_real_takes_of_the_voice_score(tmp_path, monkeypatch):
    """The owner's bar is a voice match of 0.90. Nothing said what the judge gives two real takes of one singer:
    on VocalSet, 0.81 at the median. The head-to-head now measures it on its own pairs, beside both converters."""
    import json
    from types import SimpleNamespace

    import helix_lm.scripts.tristream_molab as molab
    from helix_lm.music.listen import Pair, real_voice

    class Heard:
        name = "a judge"

        def similarity(self, a, b, sample_rate):  # the two clips' first samples say what it hears
            return round(float(a[0]) * float(b[0]), 6)

    clip = lambda value: torch.full((8,), float(value))  # noqa: E731
    pairs = [Pair(clip(0), clip(0.9), clip(1.0), "a as m", "male"),
             Pair(clip(0), clip(0.7), clip(1.0), "b as m", "male"),
             Pair(clip(0), clip(0.6), clip(1.0), "c as f", "female")]  # fmt: skip
    real = real_voice(pairs, SR, Heard())
    assert real == {"all": pytest.approx((0.9 + 0.7 + 0.6) / 3), "male": pytest.approx(0.8),
                    "female": pytest.approx(0.6)}  # fmt: skip
    numbers, line = molab.real_voice_said(pairs, SR, Heard())
    assert numbers == real and line.startswith("two real takes of each voice asked for score 0.733 by this judge "
                                               "(female 0.600, male 0.800)")  # fmt: skip
    # and the head-to-head writes it beside the two converters' numbers
    monkeypatch.setenv("HELIX_TINY_PRETRAINED", "1")
    monkeypatch.setenv("HELIX_LISTEN_JUDGE", "encoder")
    said = []
    monkeypatch.setattr(molab, "log", lambda *parts: said.append(" ".join(map(str, parts))))
    root = _run_with_a_model(tmp_path)
    results = molab.head_to_head(SimpleNamespace(size="ts-tiny", sample_rate=SR), root, torch.device("cpu"))
    saved = json.loads((root / "eval" / "head_to_head.json").read_text())
    assert set(saved["real_takes"]) == {"all", "male", "female"} and results["held-out singers"]["real_takes"]
    assert any(line.startswith("[head-to-head] held-out singers: two real takes of each voice asked for score")
               for line in said), said  # fmt: skip
