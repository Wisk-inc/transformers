# Copyright 2026 Nathan. Licensed under the Apache License, Version 2.0.
"""What listening to best.pt of the B300 run showed, and the controls that mend it: a steadier melody for the model
to sing, a flow sampler that does not end in the stretch of the path training skipped, voice hiding at conversion,
and flow times for the next run that cover the end of the path."""

import math

import pytest
import torch

from helix_lm.music.inputs import steady_melody
from helix_lm.music.tristream import TriStreamConfig, TriStreamForSinging, noise_features, source_features

RATE = 93.75


def cents(f, ref=220.0):
    return 1200 * torch.log2(f / ref)


def test_the_melody_loses_the_trackers_jitter_and_keeps_its_vibrato_and_its_steps():
    torch.manual_seed(0)
    t = torch.arange(600) / RATE
    vibrato = 220 * 2 ** (50 * torch.sin(2 * math.pi * 6 * t) / 1200)  # 6 Hz, 50 cents deep
    jittery = vibrato * 2 ** (torch.randn(600) * 12 / 1200)  # what the tracker adds: 12 cents a frame
    out = steady_melody(jittery[None], RATE)[0]
    before = float((cents(jittery) - cents(vibrato)).pow(2).mean().sqrt())
    after = float((cents(out) - cents(vibrato)).pow(2).mean().sqrt())
    assert after < 0.7 * before, (before, after)
    assert 0.85 < float(cents(out).std() / cents(vibrato).std()) < 1.05  # the vibrato's depth stays
    # a step from one note to the next stays a step, and an unvoiced gap stays unvoiced
    notes = torch.cat([torch.full((40,), 220.0), torch.full((40,), 330.0), torch.zeros(10), torch.full((30,), 247.0)])
    kept = steady_melody(notes[None], RATE)[0]
    assert torch.allclose(kept[:38], torch.full((38,), 220.0))
    assert torch.allclose(kept[42:80], torch.full((38,), 330.0))
    assert bool((kept[80:90] == 0).all()) and torch.allclose(kept[90:], torch.full((30,), 247.0))
    # a run too short to filter is left as it is
    short = torch.tensor([[0.0, 200.0, 210.0, 0.0]])
    assert torch.equal(steady_melody(short, RATE), short)


def tiny_batch(cfg, b=1, t=24):
    torch.manual_seed(1)
    f0 = torch.full((b, t), 220.0)
    frames = torch.randn(b, t, cfg.frame_dim)
    return {"source": source_features(f0, torch.rand(b, t)), "noise": noise_features(frames), "frames": frames,
            "phonemes": torch.full((b, 1), -1), "speaker": torch.randn(b, cfg.speaker_dim)}  # fmt: skip


def test_the_sampler_controls_change_nothing_unless_asked():
    cfg = TriStreamConfig.named("ts-tiny")
    torch.manual_seed(0)
    model = TriStreamForSinging(cfg).eval()
    batch = tiny_batch(cfg)
    g = lambda: torch.Generator().manual_seed(3)  # noqa: E731
    base = model.sample(batch, steps=16, generator=g())
    assert torch.allclose(base, model.sample(batch, steps=16, generator=g(), temperature=1.0, solver="euler",
                                             finish_at=1.0))  # fmt: skip
    for asked in ({"temperature": 0.6}, {"solver": "midpoint"}, {"finish_at": 0.8}):
        out = model.sample(batch, steps=16, generator=g(), **asked)
        assert bool(torch.isfinite(out).all()) and not torch.allclose(out, base), asked
    # finishing early is one step from where the field is known: it takes fewer steps than the grid has
    model.sample(batch, steps=16, generator=g(), finish_at=0.7)
    assert model.last_steps < 16
    # a colder start is a smaller one
    cold = model.sample(batch, steps=1, generator=g(), temperature=0.0)
    warm = model.sample(batch, steps=1, generator=g(), temperature=1.0)
    assert not torch.allclose(cold, warm)


def test_every_flow_time_sampling_trains():
    for how in ("uniform", "logit_normal", "mixed"):
        cfg = TriStreamConfig.named("ts-tiny", time_sampling=how)
        torch.manual_seed(0)
        model = TriStreamForSinging(cfg).train()
        batch = tiny_batch(cfg, b=2)
        losses = model({**batch, "target_frames": batch["frames"], "mask_all": True})
        assert torch.isfinite(losses["total"]), how
        losses["total"].backward()


def test_the_next_run_trains_the_end_of_the_flow_path():
    import helix_lm.scripts.tristream_molab as molab

    parser_defaults = molab.main.__code__.co_consts  # the flag is there, and uniform is its default
    assert any(isinstance(c, str) and c == "--flow-times" for c in parser_defaults)
    # uniform puts about a tenth of the lessons past 0.9, where logit-normal put 1.4%
    torch.manual_seed(0)
    logit = torch.sigmoid(torch.randn(200000))
    assert float((logit > 0.9).float().mean()) < 0.02 and float((torch.rand(200000) > 0.9).float().mean()) > 0.09


def test_voice_hiding_stays_inside_the_range_training_used():
    from helix_lm.music.conversion import HIDE_MOST

    assert abs(HIDE_MOST - math.exp(0.18)) < 1e-3  # the +-20% the conversion lessons move a voice by


def test_the_end_of_training_listens_to_both_weights_and_keeps_the_better_voice(tmp_path, monkeypatch):
    import json
    import os

    os.environ.setdefault("HELIX_TINY_PRETRAINED", "1")
    os.environ.setdefault("HELIX_ALLOW_CPU", "1")
    import helix_lm.scripts.tristream_molab as molab
    from helix_lm.audio import MelCodec
    from helix_lm.audio.data import synthetic_voice, write_wave

    monkeypatch.setenv("HELIX_LISTEN_JUDGE", "encoder")  # no download in a test: the model's own encoder hears
    monkeypatch.setenv("HELIX_SESSION_HOURS", "0")
    monkeypatch.setattr(molab, "SAVE_SECONDS", 0.5)
    said = []
    monkeypatch.setattr(molab, "log", lambda *parts: said.append(" ".join(map(str, parts))))
    sr = 24000
    root = tmp_path / "run"
    codec = MelCodec.tiny(64)
    molab.save_checkpoint({**codec.state(), "step": 1, "hours": 0.0}, root / "codec" / "codec.pt")
    folder = root / "prepared" / "raw_vocalset"
    folder.mkdir(parents=True)
    clips = []
    for k, singer in enumerate(("f2", "f8", "m3", "m1")):  # three the model is never taught, one it is
        for i, technique in enumerate(("belting", "plain")):
            stem = f"{singer}_take{i}_{technique}"
            write_wave(folder / f"{stem}.vocal.wav", 0.5 * synthetic_voice(1.6, sr, f0=150.0 + 40 * k + 20 * i,
                                                                            seed=len(clips)), sr)  # fmt: skip
            clips.append({"path": f"FULL/{singer}/{technique}/{stem}.wav", "accepted": True,
                          "tags": {"singer": f"vocalset/{singer}", "technique": technique, "f0_high": 300.0,
                                   "f0_low": 150.0, "accent": "unknown", "domain": "singing"}})  # fmt: skip
    (folder / "manifest.json").write_text(json.dumps({"clips": clips}))
    for stage in ("setup", "check", "data", "prepare", "codec", "refiner", "air", "teacher"):
        molab.mark(root, stage)
    pairs = molab.listening_pairs(root, sr)
    assert len(pairs) == 6 and pairs[0].name == "vocalset/f2 as vocalset/f8"  # every ordered pair (2.9.6)

    def train(hours, *more):
        return molab.main(["--root", str(root), "--hf-repo", "", "--emilia-hours", "0", "--allow-cpu", "--size",
                           "ts-tiny", "--batch", "2", "--loader-mode", "thread", "--loader-workers", "1",
                           "--backend", "pretrained", "--codec-hours", "0", "--refiner-hours", "0",
                           "--clip-seconds", "2", "--train-hours", str(hours), "--val-clips", "2", "--stage",
                           "train", *more])  # fmt: skip

    assert train(0.003, "--no-pick") == 0, "\n".join(said[-20:])
    run = root / "runs" / "ts-tiny"
    if molab.checkpoint_meta(run / "best.pt").get("step", 0) >= molab.checkpoint_meta(run / "latest.pt")["step"]:
        # best.pt is the last step: an earlier one stands in for it, so that there are two to listen to
        latest = torch.load(run / "latest.pt", map_location="cpu")
        molab.save_checkpoint({"model": latest["ema_model"], "speaker": latest["ema_speaker"], "averaged": True,
                               "step": 1, "config": latest["config"], "hours": 0.0001},
                              run / "best.pt", backup=False)  # fmt: skip
    said.clear()
    molab.pick_by_listening(molab.argparse.Namespace(size="ts-tiny", sample_rate=sr), root,
                            molab.load_codec(root, torch.device("cpu")), torch.device("cpu"))  # fmt: skip
    heard = [line for line in said if line.startswith("train: listened to")]
    # both weights on the default sampler, then the weights kept on each other sampler of the list, then on the
    # sampler kept without hiding the singer heard (2.9.6), then at each other strength (2.9.7)
    assert len(heard) == 2 + len(molab.SAMPLERS) + len(molab.STRENGTHS), "\n".join(said)
    assert "best.pt (step" in heard[0] and "the last averaged weights" in heard[1], "\n".join(said)
    assert all("the weights kept (temperature" in line for line in heard[2 : 1 + len(molab.SAMPLERS)]), "\n".join(said)
    assert "the singer heard not hidden" in heard[1 + len(molab.SAMPLERS)], "\n".join(said)
    assert all(f"(strength {strength:g})" in line
               for strength, line in zip(molab.STRENGTHS, heard[-len(molab.STRENGTHS):], strict=True))  # fmt: skip
    verdict = json.loads((root / "eval" / "pick.json").read_text())
    assert verdict["kept"] in ("best", "last") and "margin" in verdict["best"] and "margin" in verdict["last"]
    assert verdict["sampler"] in [dict(x) for x in molab.SAMPLERS]
    assert all(key in verdict["best"] for key in ("top_movement", "warble", "liveliness"))  # how alive, too
    kept = torch.load(run / "best.pt", map_location="cpu")
    assert kept["picked"] == "listening"  # best.pt says how it was picked, whichever weights it holds (2.9.7)
    # the sampler heard best is the converter's, and so are the hiding and the strength (2.9.7: all are written)
    assert kept["sampler"] == verdict["sampler"] and kept["strength"] == verdict["strength"]
    assert kept["hide_voice"] == verdict["hide_voice"] and "words" in verdict["not_hidden"]
    # and what best.pt scored is locked with it: the next weights are held to it (2.9.7)
    assert kept["records"] == verdict["records"] and (run / "best.pt").samefile(run / "voice.pt")


def test_the_converter_sings_with_the_sampler_saved_with_its_weights():
    import helix_lm.scripts.tristream_molab as molab
    from helix_lm.audio import MelCodec
    from helix_lm.music.conversion import converter_from_state
    from helix_lm.music.inputs import band_temperature
    from helix_lm.music.tristream import SAMPLE_FINISH_AT, SAMPLE_TEMPERATURE, SAMPLE_TEMPERATURE_TOP

    assert molab.SAMPLERS[0] == {"temperature": SAMPLE_TEMPERATURE, "top": SAMPLE_TEMPERATURE_TOP,
                                 "finish_at": SAMPLE_FINISH_AT}  # fmt: skip
    codec = MelCodec.tiny(64)
    cfg = TriStreamConfig.named("ts-tiny", frame_dim=codec.config.dim, semantic_codebook=64)
    model = TriStreamForSinging(cfg)
    from helix_lm.audio import SpeakerEncoder

    speaker = SpeakerEncoder(frame_dim=codec.config.dim, embedding_dim=cfg.speaker_dim)
    state = {"model": model.state_dict(), "speaker": speaker.state_dict(), "config": vars(cfg)}
    plain = converter_from_state(state, codec, "cpu")
    # the low bands start at SAMPLE_TEMPERATURE, the top band at SAMPLE_TEMPERATURE_TOP
    low = band_temperature(codec, SAMPLE_TEMPERATURE, SAMPLE_TEMPERATURE_TOP)
    assert torch.allclose(plain.temperature, low) and plain.finish_at == SAMPLE_FINISH_AT
    assert float(low[0]) == SAMPLE_TEMPERATURE and float(low[-1]) == pytest.approx(SAMPLE_TEMPERATURE_TOP)
    assert plain.calm is True and plain.steady is True and plain.hide_voice is True
    picked = converter_from_state({**state, "sampler": {"temperature": 0.8, "top": 0.8, "finish_at": 1.0}}, codec,
                                  "cpu")  # fmt: skip
    assert (picked.temperature, picked.finish_at) == (0.8, 1.0)  # the same start throughout: a plain number
    older = converter_from_state({**state, "sampler": {"temperature": 0.7, "finish_at": 0.9}}, codec, "cpu")
    assert (older.temperature, older.finish_at) == (0.7, 0.9)  # a sampler saved without a top band's start


# ------------------------------------------------------------------------------------- how alive the tone is --
def lively_voice(seconds=3.0, sr=24000, bursts=True, wavy=False, seed=0):
    """A sung tone with breaths and consonant-like noise in the top band: in bursts that come and go (as a singer's
    do), or spread evenly at the same mean power (as a cold sampler leaves them); ``wavy`` makes the upper
    harmonics swell and fade six times a second."""
    g = torch.Generator().manual_seed(seed)
    t = torch.arange(int(seconds * sr)) / sr
    phase = 2 * torch.pi * torch.cumsum(220 * (1 + 0.01 * torch.sin(2 * torch.pi * 5.5 * t)), 0) / sr
    swell = (1 + 0.6 * torch.sin(2 * torch.pi * 6 * t)) if wavy else torch.ones_like(t)
    tone = sum(torch.sin(k * phase) / k * (swell if k > 4 else 1) for k in range(1, 13))
    hiss = torch.randn(t.shape, generator=g)
    hiss = hiss - torch.nn.functional.avg_pool1d(hiss[None, None], 5, 1, 2, count_include_pad=False)[0, 0]  # top only
    gate = ((t * 3.3) % 1.0 < 0.2).float() if bursts else torch.full_like(t, 0.2)
    return 0.3 * tone + 0.25 * hiss * gate.sqrt() / 0.2**0.5 * 0.45


def test_a_flat_top_band_and_a_warbling_envelope_are_both_read_against_the_real_singer():
    from helix_lm.bench.metrics.liveliness import liveliness_metrics, tone_movement, warble

    sr = 24000
    real, flat = lively_voice(), lively_voice(bursts=False)
    steady, wavy = lively_voice(bursts=False), lively_voice(bursts=False, wavy=True)
    assert tone_movement(flat, sr)["top"] < 0.8 * tone_movement(real, sr)["top"]
    same = liveliness_metrics(real, real, sr)
    assert abs(same["top_movement_ratio"] - 1) < 1e-6 and abs(same["warble_ratio"] - 1) < 1e-6
    assert same["liveliness_error"] < 1e-6
    assert liveliness_metrics(flat, real, sr)["top_movement_ratio"] < 0.8  # flat reads below 1
    assert warble(wavy, sr) > 1.2 * warble(steady, sr)
    assert liveliness_metrics(wavy, steady, sr)["warble_ratio"] > 1.2  # wavy reads above 1
    # silence cannot be read: not a number, never a perfect 0
    assert math.isnan(liveliness_metrics(torch.zeros(sr), real, sr)["liveliness_error"])


def test_a_new_pick_that_sounds_flatter_is_not_a_better_one():
    from helix_lm.music.listen import Heard, better

    old = Heard(0.80, 0.70, 15.0, 0.05, [], 0.95, 1.05, 0.10)
    voice_better = Heard(0.86, 0.70, 15.0, 0.05, [], 0.95, 1.05, 0.10)
    assert better(voice_better, old)
    flatter = Heard(0.86, 0.70, 15.0, 0.05, [], 0.70, 1.05, 0.40)
    assert not better(flatter, old)
    unknown = Heard(0.86, 0.70, 15.0, 0.05, [], math.nan, math.nan, math.nan)  # not measured: no guard
    assert better(unknown, old)


# ------------------------------------------------------------------------------------- the low voice's bands --
def test_the_low_bands_of_a_low_voice_count_more_and_the_loss_keeps_its_scale():
    from helix_lm.music.tristream import low_voice_weighted

    f0 = torch.tensor([[100.0, 200.0, 400.0, 0.0]])
    source = source_features(f0, torch.ones(1, 4))
    error = torch.ones(1, 4, 10)
    out = low_voice_weighted(error, source, bands=3, weight=3.0)
    # 100 Hz: three bands at 3; 200 Hz: at 1 + 2 * 2/3; 400 Hz and unvoiced: plain; all over the mean weight 1.25
    assert torch.allclose(out, torch.tensor([[1.28, 1.12, 0.8, 0.8]]), atol=1e-4), out
    assert torch.equal(low_voice_weighted(error, source, bands=0, weight=3.0), error.mean(-1))
    assert torch.equal(low_voice_weighted(error, source, bands=3, weight=1.0), error.mean(-1))
    # the weighted loss trains
    cfg = TriStreamConfig.named("ts-tiny", low_bands=8, low_band_weight=2.0)
    torch.manual_seed(0)
    model = TriStreamForSinging(cfg).train()
    batch = tiny_batch(cfg, b=2)
    batch["source"] = source_features(torch.full((2, 24), 120.0), torch.rand(2, 24))
    losses = model({**batch, "target_frames": batch["frames"], "mask_all": True})
    assert torch.isfinite(losses["total"])
    losses["total"].backward()


def test_the_low_bands_are_counted_on_the_pretrained_backends_mel_and_never_on_a_learned_codec():
    import helix_lm.scripts.tristream_molab as molab
    from helix_lm.audio import MelCodec

    codec = MelCodec.tiny(64)
    n = molab.low_bands_of(codec)
    assert 0 < n < codec.config.dim
    assert molab.low_bands_of(codec, below_hz=100000.0) == codec.config.dim

    class Learned:
        backend = "own"

    assert molab.low_bands_of(Learned()) == 0


def test_soft_consonants_alone_never_hand_back_the_unconverted_voice(monkeypatch):
    """A female voice sung as a male one keeps less of the onsets' flux by nature: the consonant check failed in all
    three rounds, and until 2.9.4 the swap then returned the input voice itself. Soft onsets are now said, and the
    model's singing (with the input's transients put in) is kept; a failure of the sound itself still falls back."""
    import helix_lm.music.failsafe as failsafe
    from helix_lm.audio import AudioCodec, CodecConfig, SpeakerEncoder
    from helix_lm.audio.data import synthetic_voice
    from helix_lm.audio.singing import estimate_f0

    torch.manual_seed(0)
    sr = 8000
    codec = AudioCodec(CodecConfig(sample_rate=sr, dim=32, channels=8, strides=(2, 4, 5, 8), num_codebooks=4,
                                   codebook_size=64, code_dim=4)).eval()  # fmt: skip
    cfg = TriStreamConfig.named("ts-tiny", frame_dim=32, speaker_dim=16, sample_rate=sr)
    model = TriStreamForSinging(cfg).eval()
    speaker = SpeakerEncoder(frame_dim=32, embedding_dim=16).eval()
    voice = synthetic_voice(0.8, sr)
    frames = codec.listen(voice[None])
    t = frames.shape[1]
    f0 = estimate_f0(voice[None], sr, frame_rate=25)[0][:t]
    f0 = torch.nn.functional.pad(f0, (0, t - f0.numel()))
    batch = {"source": source_features(f0[None], frames.pow(2).mean(-1)), "noise": noise_features(frames),
             "frames": frames, "phonemes": torch.full((1, 1), -1, dtype=torch.long),
             "speaker": speaker(frames)}  # fmt: skip
    gates = failsafe.Gates(max_rounds=2, steps=2, min_similarity=None, max_f0_rmse_cents=1e9, max_f0_gross=1.0,
                           max_f0_missing=1.0)  # fmt: skip

    def heard_as(failed):
        def report(*args, **kw):
            glitches = {"clicks": torch.zeros(0), "dropouts": torch.zeros(0), "ok": True}
            parts = {name: {"ok": False} for name in failed}
            return {"glitches": glitches, **parts, "failed": list(failed), "ok": not failed}

        return report

    monkeypatch.setattr(failsafe, "detect_glitches", lambda wave, rate: {"ok": True})
    monkeypatch.setattr(failsafe, "artifact_report", heard_as(["consonants"]))
    wave, report = failsafe.synthesize_with_gates(model, codec, batch, sr, f0, source_wave=voice, gates=gates)
    assert report.final.get("fallback") != "source" and not any(a.startswith("fell back") for a in report.applied)
    assert not any("sketch" in a for a in report.applied) and "consonants" in report.final["failed"]
    assert not torch.allclose(wave[: voice.numel()], voice[: wave.numel()], atol=1e-3)  # the model's, not the take
    monkeypatch.setattr(failsafe, "artifact_report", heard_as(["buzz"]))  # the sound itself: handed back, as before
    no_sketch = failsafe.Gates(**{**vars(gates), "use_sketch_fallback": False})
    wave, report = failsafe.synthesize_with_gates(model, codec, batch, sr, f0, source_wave=voice, gates=no_sketch)
    assert report.final.get("fallback") == "source"
