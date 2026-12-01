# Copyright 2026 Nathan. Licensed under the Apache License, Version 2.0.
"""What the 2.9.2 review (18 reviewers, before the first paid run) found. Each test failed on 2.9.1; nothing is
downloaded and everything runs on the CPU, with the GPU's behaviour stood in for where it differs."""

import torch
import torch.nn.functional as F

from helix_lm.music.tristream import TriStreamConfig, TriStreamForSinging


def kernel_without_safe_softmax(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, **kw):
    """Scaled dot-product attention as CUDA's memory-efficient kernel answers it: a row whose keys are all masked
    comes out NaN (the CPU's own kernel has given 0 there since torch 2.5, so the CPU never showed it). Under
    autocast a float mask is cast to the autocast type first, as the real wrapper does."""
    if attn_mask is not None and attn_mask.dtype != torch.bool and torch.is_autocast_enabled("cpu"):
        attn_mask = attn_mask.to(torch.get_autocast_dtype("cpu"))
    if attn_mask is not None and attn_mask.dtype == torch.bool:
        attn_mask = torch.zeros(attn_mask.shape, dtype=q.dtype).masked_fill(~attn_mask, float("-inf"))
    if kw.get("enable_gqa") and k.shape[-3] != q.shape[-3]:
        k = k.repeat_interleave(q.shape[-3] // k.shape[-3], dim=-3)
        v = v.repeat_interleave(q.shape[-3] // v.shape[-3], dim=-3)
    s = (q.float() @ k.float().transpose(-1, -2)) * (scale or q.shape[-1] ** -0.5)
    if is_causal:
        s = s.masked_fill(torch.ones(s.shape[-2:], dtype=torch.bool).triu(1), float("-inf"))
    if attn_mask is not None:
        s = s + attn_mask.float()
    return (torch.softmax(s, -1) @ v.float()).to(q.dtype)


def test_no_attention_row_reaches_the_kernel_with_every_key_masked(monkeypatch):
    # the trunk's index attention: its first block of frames has no earlier block to read. 2.9.1 sent that row to
    # SDPA with every key masked, trusting a finite minimum; on the card the kernel answers NaN, bf16 autocast turns
    # the minimum into -inf anyway, and NaN times the zero that was meant to hide the row is NaN: the first
    # training step of the paid run would have gone NaN, and every one after it
    import helix_lm.model as hm

    torch.manual_seed(0)
    config = TriStreamConfig.named("ts-tiny", trunk_streams=2, trunk_block=8, lookahead_frames=8, dropout=0.0,
                                   cfg_dropout=0.0, formant_invariance_weight=0.0)  # fmt: skip
    model = TriStreamForSinging(config).train()
    b, t = 2, 48
    batch = {"source": torch.randn(b, t, config.source_dim) * 0.3, "noise": torch.randn(b, t, 34) * 0.3,
             "frames": torch.randn(b, t, config.frame_dim), "phonemes": torch.full((b, 1), -1),
             "speaker": torch.randn(b, config.speaker_dim), "mask_all": True}  # fmt: skip
    dead = []
    real = hm.HelixBraid._blocked_attention

    def counting(self, query_blocks, keys, values, valid, head_mask, logit_bias):
        dead.append(int((~valid.any(-1)).sum()))
        return real(self, query_blocks, keys, values, valid, head_mask, logit_bias)

    monkeypatch.setattr(hm.HelixBraid, "_blocked_attention", counting)
    monkeypatch.setattr(F, "scaled_dot_product_attention", kernel_without_safe_softmax)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss = model(dict(batch))["total"]
    loss.backward()
    assert sum(dead) == 0 and len(dead) > 0
    assert bool(torch.isfinite(loss))
    assert all(bool(torch.isfinite(p.grad).all()) for p in model.parameters() if p.grad is not None)


# ------------------------------------------------------------------------------- the 2.9 code on the card --
# 2.9 added the joins (seams), the glitch repair built on them and the production lessons, and none of it was ever
# run through the simulated card of test_gpu_paths: the repair made its counts on the CPU and would have stopped
# the evaluation on the first clip with a click, after the 32 hours of training
def _voice_with_a_hole():
    from helix_lm.audio.data import synthetic_voice

    x = 0.5 * synthetic_voice(1.0, 24000, f0=220.0, seed=3)
    x[12000:12360] = 0.0                                        # a 15 ms dropout
    x[6000] += 0.8                                              # and a click
    return x


def test_the_glitch_repair_runs_on_the_card():
    from test_gpu_paths import DeviceCheck, OnGpu

    from helix_lm.music.effects import detect_glitches, repair_glitches

    x = _voice_with_a_hole().as_subclass(OnGpu)
    with DeviceCheck() as check:
        found = detect_glitches(x, 24000)
        out = repair_glitches(x, 24000, found)
    assert not check.found, check.found
    assert out.shape == x.shape and bool(torch.isfinite(out.as_subclass(torch.Tensor)).all())


def test_a_bridge_next_to_the_clip_edge_keeps_its_length():
    # a stretch shorter than a period of the shortest pitch gave fewer samples than asked, and the crossfade then
    # failed on the sizes: a glitch 4 to 5 ms from either end of a render ended its repair
    from helix_lm.music.effects import detect_glitches, repair_glitches
    from helix_lm.music.seams import bridge

    x = _voice_with_a_hole()
    for a, b in ((70, 80), (90, 100), (x.numel() - 100, x.numel() - 90)):
        out = bridge(x, a, b, 24000)
        assert out.shape == x.shape and bool(torch.isfinite(out).all())
    for at in (110, x.numel() - 110):
        y = x.clone()
        y[at] += 0.9
        assert repair_glitches(y, 24000, detect_glitches(y, 24000)).shape == y.shape


def test_the_production_lessons_run_on_the_card():
    from test_gpu_paths import DeviceCheck, OnGpu

    from helix_lm.audio.data import synthetic_voice
    from helix_lm.music.vocal_fx import production_batch, tuned_batch

    torch.manual_seed(0)
    waves = torch.stack([0.5 * synthetic_voice(1.0, 24000, f0=110 * 1.4**k, seed=k) for k in range(4)])
    for seed in range(3):                                       # every clip chosen; three draws reach the branches
        with DeviceCheck() as check:
            gen = torch.Generator().manual_seed(seed)
            out = production_batch(waves.as_subclass(OnGpu), 24000, 1.0, generator=gen, frame_rate=93.75)
            tuned = tuned_batch(waves.as_subclass(OnGpu), 24000, 1.0, generator=gen, frame_rate=93.75)
        assert not check.found, check.found
        assert bool(torch.isfinite(out.as_subclass(torch.Tensor)).all())
        assert bool(torch.isfinite(tuned.as_subclass(torch.Tensor)).all())


def test_the_evaluation_runs_on_the_card_as_the_paid_run_makes_it():
    # the paid run's own path after training, on the simulated card: the pretrained backend, measured inputs, a
    # voice prompt, the fail-safe loop with the run's gates, and a take with a click (so the repair runs). The
    # test of 2.4.1 ran the codec of this package without a click, and the click is what stopped 2.9.1
    from test_gpu_paths import DeviceCheck, OnGpu, _on_gpu

    from helix_lm.audio.data import synthetic_voice
    from helix_lm.audio.pretrained import MelCodec
    from helix_lm.audio.speaker import SpeakerEncoder
    from helix_lm.music.failsafe import synthesize_with_gates
    from helix_lm.music.inputs import at_level, clip_inputs, gates_for, prompt_inputs

    torch.manual_seed(0)
    codec = _on_gpu(MelCodec.tiny(64))
    config = TriStreamConfig.named("ts-tiny", frame_dim=codec.config.dim, sample_rate=24000, semantic_codebook=64,
                                   frame_rate=codec.config.frame_rate, noise_input="measured", guide_prompt=True,
                                   trunk_block=32, lookahead_frames=32, level_peak=0.95, prompt_seconds=1.0,
                                   clip_seconds=2.0)  # fmt: skip
    model = _on_gpu(TriStreamForSinging(config)).eval()
    speaker = _on_gpu(SpeakerEncoder(frame_dim=codec.config.dim, embedding_dim=config.speaker_dim)).eval()
    hop = codec.config.hop
    wave = 0.5 * synthetic_voice(1.6, 24000, f0=220.0, seed=1)
    wave[12000] += 0.8                                          # a click in the take
    wave = wave[: wave.shape[-1] // hop * hop]
    shown = 0.5 * synthetic_voice(1.0, 24000, f0=180.0, seed=2)
    shown = shown[: shown.shape[-1] // hop * hop]
    with DeviceCheck() as check, torch.no_grad():
        wave_g, shown_g = at_level(wave.as_subclass(OnGpu), 0.7 * 0.95)[0], at_level(shown.as_subclass(OnGpu),
                                                                                    0.7 * 0.95)[0]  # fmt: skip
        made = clip_inputs(codec, config, wave_g[None], 24000)
        batch = {"source": made["source"], "noise": made["noise"], "frames": made["frames"],
                 "phonemes": torch.full((1, 1), -1, dtype=torch.long).as_subclass(OnGpu),
                 "speaker": speaker(made["frames"]), "semantic": made["semantic"],
                 "quality": torch.ones(1).as_subclass(OnGpu)}  # fmt: skip
        lead = prompt_inputs(codec, config, shown_g[None], 24000)
        batch.update(speaker=speaker(lead["prompt_frames"]), **lead)
        gates = gates_for(config, min_similarity=None, steps=2)
        audio, report = synthesize_with_gates(model, codec, batch, 24000, made["f0"][0], source_wave=wave_g,
                                              gates=gates)  # fmt: skip
    assert not check.found, check.found
    assert bool(torch.isfinite(audio.as_subclass(torch.Tensor)).all()) and audio.shape[-1] == wave.shape[-1]
    assert "glitch repair" in report.applied                    # the untrained model's take reaches the repair


def test_a_whole_song_swaps_on_the_card(monkeypatch):
    # the swap stage after the paid run, on the simulated card: a stereo song read on the CPU, the separator's
    # stems back on the CPU (as HT-Demucs gives them), the lead split from its doubles, the production measured,
    # the key planned, the model through the fail-safe loop, and the new voice laid back in the mix. 2.9.2 added
    # the reference check, the lift of a quiet song and the no-lead guard to this path, none of them on the card
    from test_gpu_paths import DeviceCheck, _on_gpu

    import helix_lm.music.conversion as conversion
    from helix_lm.audio.data import synthetic_voice
    from helix_lm.audio.pretrained import MelCodec
    from helix_lm.audio.speaker import SpeakerEncoder
    from helix_lm.music.inputs import gates_for

    torch.manual_seed(0)
    sr, n = 24000, 4 * 24000
    voice = 0.4 * synthetic_voice(4.0, sr, f0=200.0, seed=1)[:n]
    t = torch.arange(n) / sr
    band = 0.15 * (torch.sin(2 * torch.pi * 110 * t) + 0.5 * torch.sin(2 * torch.pi * 165 * t))
    song = torch.stack([voice + 1.1 * band, voice + 0.9 * band])

    def separate(wave, sample_rate, stereo=False):               # what HT-Demucs hands back: stems on the CPU
        return {"vocals": torch.stack([voice, voice]) if stereo else voice,
                "other": torch.stack([1.1 * band, 0.9 * band]) if stereo else band}  # fmt: skip

    monkeypatch.setattr(conversion, "try_pretrained", lambda *a, **k: separate)
    codec = _on_gpu(MelCodec.tiny(64)).eval()
    config = TriStreamConfig.named("ts-tiny", frame_dim=codec.config.dim, sample_rate=sr, semantic_codebook=64,
                                   frame_rate=codec.config.frame_rate, noise_input="measured", guide_prompt=True,
                                   trunk_block=32, lookahead_frames=32, level_peak=0.95, prompt_seconds=1.0,
                                   clip_seconds=2.0)  # fmt: skip
    model = _on_gpu(TriStreamForSinging(config)).eval()
    speaker = _on_gpu(SpeakerEncoder(frame_dim=codec.config.dim, embedding_dim=config.speaker_dim)).eval()
    converter = conversion.Converter(model, codec, speaker)
    converter.gates = gates_for(config, min_similarity=None, steps=2)
    reference = 0.4 * synthetic_voice(3.0, sr, f0=150.0, seed=2)
    for key, fx, backing in (("octave", "keep", "keep"), ("free", "dry", "convert")):
        with DeviceCheck() as check, torch.no_grad():
            mix, report = conversion.swap_voice(song, reference, sr, converter=converter, key=key, fx=fx,
                                                backing=backing)  # fmt: skip
        assert not check.found, (key, check.found)
        out = mix.as_subclass(torch.Tensor)
        assert out.shape == (n,) and bool(torch.isfinite(out).all())
        assert any("fail-safe loop" in note for note in report.notes)


def test_running_out_of_file_descriptors_moves_the_feeder_to_threads(monkeypatch):
    # newer container runtimes start a process with a soft limit of 1,024 open files, and the batch workers pass
    # every chunk through one: torch then says "Too many open files", which was not one of the feeder's signs of
    # a lost worker, so the training stage failed and failed again at each start
    import helix_lm.scripts.tristream_molab as molab

    def ints(gen, n):
        return torch.randint(0, 10, (n,), generator=gen)

    lines = []
    feeder = molab.Prefetcher(ints, lambda: 6, chunk=3, workers=2, mode="process", log=lines.append)
    try:
        class OutOfFiles:
            def __next__(self):
                raise RuntimeError("Too many open files. Communication with the workers is no longer possible. "
                                   "Please increase the limit using `ulimit -n` in the shell")  # fmt: skip

        feeder._stop_processes()
        feeder.it = OutOfFiles()
        assert feeder.get().shape == (6,)
        assert feeder.mode == "thread" and any("switching to threads" in line for line in lines)
    finally:
        feeder.close()


def test_the_soft_limit_on_open_files_is_raised_toward_the_hard_one(monkeypatch):
    import resource

    import helix_lm.scripts.tristream_molab as molab

    asked = []
    monkeypatch.setattr(resource, "getrlimit", lambda kind: (1024, 524288))
    monkeypatch.setattr(resource, "setrlimit", lambda kind, limits: asked.append(limits))
    molab.more_open_files()
    assert asked == [(65536, 524288)]
    asked.clear()
    monkeypatch.setattr(resource, "getrlimit", lambda kind: (1024, 4096))
    molab.more_open_files()
    assert asked == [(4096, 4096)]                              # never above the hard limit
    asked.clear()
    monkeypatch.setattr(resource, "getrlimit", lambda kind: (1 << 20, 1 << 20))
    molab.more_open_files()
    assert asked == []                                          # a high limit is left alone


def test_a_training_step_runs_on_the_card_as_the_paid_run_makes_it():
    # stage_train's step with the pretrained backend, on the simulated card: the transposed register, the tuned
    # voice, levels, rooms, a harmony under the lead, the production chain, what the model hears (measured noise,
    # a prompt), the lesson in another voice, the checks read through held weights, the reader's lesson and the
    # voice contrast, then backward. The rehearsal of the check stage runs all of it on the CPU only
    import math

    from test_gpu_paths import DeviceCheck, _on_gpu

    from helix_lm.audio.data import synthetic_voice
    from helix_lm.audio.pretrained import MelCodec
    from helix_lm.audio.speaker import SpeakerEncoder
    from helix_lm.music.distill import words_kept
    from helix_lm.music.inputs import at_level, noise_input, pitch_track, prompt_inputs, texture_of, with_texture
    from helix_lm.music.key import transpose as move_pitch
    from helix_lm.music.objectives.pitch_loss import pitch_distribution_loss
    from helix_lm.music.regularize import align_frames, augment_batch, fit_length, shift_timbre
    from helix_lm.music.tristream import source_features
    from helix_lm.music.vocal_fx import production_batch, tuned_batch
    from helix_lm.scripts.tristream_molab import voice_contrast

    torch.manual_seed(0)
    sr, rows, dev = 24000, 3, "cpu"
    codec = MelCodec.tiny(64).requires_grad_(False)
    codec.reader.requires_grad_(True)
    codec = _on_gpu(codec)
    reader = codec.reader
    config = TriStreamConfig.named("ts-tiny", frame_dim=codec.config.dim, sample_rate=sr, semantic_codebook=64,
                                   frame_rate=codec.config.frame_rate, noise_input="measured", guide_prompt=True,
                                   trunk_block=32, lookahead_frames=32, level_peak=0.95, prompt_seconds=1.0,
                                   clip_seconds=1.5)  # fmt: skip
    model = _on_gpu(TriStreamForSinging(config)).train()
    average = _on_gpu(TriStreamForSinging(config)).eval()
    voices = _on_gpu(SpeakerEncoder(frame_dim=codec.config.dim, embedding_dim=config.speaker_dim))
    rate = float(codec.config.frame_rate)
    hop = int(round(sr / rate))
    t_clip = int(config.clip_seconds * rate)
    need, ref_samples = t_clip * hop, int(rate) * hop
    clips = torch.stack([0.5 * synthetic_voice(2.0, sr, f0=150.0 * 1.3**k, seed=k)[:need] for k in range(rows)])
    shown_clips = torch.stack([0.5 * synthetic_voice(1.2, sr, f0=160.0 * 1.3**k, seed=10 + k)[:ref_samples]
                               for k in range(rows)])  # fmt: skip

    def held(module):
        still = {k: v.detach() for k, v in module.named_parameters()}
        still.update({k: v.clone() for k, v in module.named_buffers()})
        return still

    def checks_for(said, shown, f0):
        def checks(estimate, flow_time, masked):
            with torch.autocast("cpu", enabled=False):
                estimate, when = estimate.float(), flow_time.float() ** 2
                per_frame = when[:, None] * masked.float()
                content_logits, pitch_logits = torch.func.functional_call(reader, held(reader), (estimate,))
                read = F.cross_entropy(content_logits.float().transpose(1, 2), said, reduction="none")
                off = pitch_distribution_loss(pitch_logits, f0, 1.2)
                near = (torch.func.functional_call(voices, held(voices), (estimate,)) * shown.detach()).sum(-1)
                return {"content_check": (read * per_frame).sum() / per_frame.sum().clamp(min=1e-6),
                        "pitch_check": (off * per_frame).sum() / per_frame.sum().clamp(min=1e-6),
                        "voice_check": ((1 - near) * when).sum() / when.sum().clamp(min=1e-6)}  # fmt: skip

        return checks

    for paired in (False, True):
        with DeviceCheck() as check:
            wave, refs = clips.to(dev, non_blocking=True), shown_clips.to(dev, non_blocking=True)
            heard_as = clips.flip(0).to(dev, non_blocking=True) if paired else None
            factor = 1.0 if paired else need / max(4096, round(need / 1.1 / 4096) * 4096)
            with torch.no_grad():
                up = math.exp(-0.08 + 0.24 * 7 / 24)
                wave, refs = fit_length(shift_timbre(wave, up), need), fit_length(shift_timbre(refs, up), ref_samples)
                if paired:
                    heard_as = fit_length(shift_timbre(heard_as, up), need)
                else:
                    wave = tuned_batch(wave, sr, 1.0, frame_rate=rate)
                peaks = 0.95 * (0.3 + 0.7 * torch.rand(rows, 1, device=dev))
                wave, gains = at_level(wave, peaks)
                refs = at_level(refs, 0.95 * (0.3 + 0.7 * torch.rand(rows, 1, device=dev)))[0]
                heard, touched = augment_batch(wave if heard_as is None else at_level(heard_as, peaks)[0], sr,
                                               prob=1.0, return_chosen=True)  # fmt: skip
                if not paired:
                    heard = heard + 10 ** (-(4.0 + 10.0 * torch.rand(rows, 1, device=dev)) / 20) * move_pitch(
                        wave, 4, sr)
                    heard, chosen = production_batch(heard, sr, 1.0, frame_rate=rate, return_chosen=True)
                    touched = touched | chosen
                shifted = shift_timbre(heard, factor)
                frames = codec.listen(wave)[:, :t_clip]
                t = frames.shape[1]
                f0 = pitch_track(wave, sr, rate, t)[0]
                heard_frames = codec.listen(shifted)
                heard_f0, rough = pitch_track(shifted, sr, rate, heard_frames.shape[1])
                noise = align_frames(noise_input(config, shifted, sr, heard_frames, hop, rough), t, factor)
                voice = codec.listen(refs)
                prompt = prompt_inputs(codec, config, refs, sr, frames=voice)
                semantic = align_frames(codec.content(shifted, heard_frames), t, factor)
                said = codec.content(wave, frames)
                if paired:
                    noise = with_texture(noise, align_frames(heard_f0, t, factor),
                                         texture_of(prompt["prompt_noise"], prompt["prompt_f0"]))  # fmt: skip
                energy = codec.energy(frames)
                loud_db = wave[:, : t * hop].reshape(rows, t, hop).pow(2).mean(-1).clamp(min=1e-10).log10() * 10
                loud = (loud_db > loud_db.amax(-1, keepdim=True) - 35.0) & (
                    loud_db - 20.0 * torch.log10(gains.clamp(min=1e-6)) > -60.0)
                weights = 1.0 + (loud & (f0 <= 0)).float()
                if not paired:                                  # the lesson in another voice
                    order = torch.roll(torch.arange(2, device=dev), 1)
                    guide = {"source": source_features(f0[:2], energy[:2]), "noise": noise[:2], "semantic": said[:2],
                             "phonemes": torch.full((2, 1), -1, dtype=torch.long, device=dev),
                             "speaker": voices(voice[order]), "quality": torch.ones(2, device=dev),
                             **{name: value[order] for name, value in prompt.items()}}  # fmt: skip
                    made = average.sample(guide, steps=2)
                    sound = torch.cat([codec.decode_frames(part)[:, 0] for part in made.float().split(4)])
                    kept, floor = words_kept(codec.features(wave[:2]), codec.features(sound))
                    semantic = semantic.clone()
                    semantic[:2] = torch.where((kept >= floor)[:, None], codec.content(sound, made), semantic[:2])
            shown = voices(voice)
            singer = torch.tensor([1, 2, 1], device=dev)
            batch = {"source": source_features(f0, energy), "noise": noise, "frames": align_frames(heard_frames, t,
                                                                                                    factor),
                     "target_frames": frames, "semantic": semantic, "speaker": shown, "singer": singer,
                     "phonemes": torch.full((rows, 1), -1, dtype=torch.long, device=dev),
                     "accent": torch.tensor([0, 1, 0], device=dev), "technique": torch.tensor([0, 1, 2], device=dev),
                     "quality": torch.where(touched, 0.6, 1.0), "f0_hz": f0, "weights": torch.ones(rows).to(dev),
                     "frame_weights": weights, "mask_all": True, "aux_losses": checks_for(said, shown, f0),
                     **{name: value[:, : int(voice.shape[1] * 0.75)] for name, value in prompt.items()}}  # fmt: skip
            with torch.autocast("cpu", dtype=torch.bfloat16):
                total = model(batch)["total"]
                content_logits, pitch_logits = reader(frames + 0.1 * torch.randn_like(frames))
            total = total + F.cross_entropy(content_logits.float().transpose(1, 2), said)
            total = total + pitch_distribution_loss(pitch_logits.float(), f0, 1.2).mean()
            total = total + 0.1 * voice_contrast(shown, voices(frames), singer)
            total.backward()
        assert not check.found, (paired, check.found)
        assert bool(torch.isfinite(total.detach().as_subclass(torch.Tensor)))
        for net in (model, reader, voices):
            assert all(bool(torch.isfinite(p.grad.as_subclass(torch.Tensor)).all())
                       for p in net.parameters() if p.grad is not None)  # fmt: skip
        assert any(p.grad is not None for p in reader.parameters())


# ---------------------------------------------------------------------------------- files and downloads --
def test_an_archive_unpacks_on_a_python_without_the_tar_filter(tmp_path, monkeypatch):
    # Python before 3.10.12 and 3.11.4 has no extraction filter: asking for one raised, and the error deleted every
    # good archive, so each was downloaded again and failed again. The members are now picked by hand there
    import io
    import tarfile

    import helix_lm.scripts.tristream_molab as molab

    folder = tmp_path / "raw"
    folder.mkdir()
    archive = folder / "set.tar"
    with tarfile.open(archive, "w") as tar:
        for name in ("set/a.wav", "../outside.txt"):
            info = tarfile.TarInfo(name)
            info.size = 4
            tar.addfile(info, io.BytesIO(b"RIFF"))
        link = tarfile.TarInfo("set/link")
        link.type, link.linkname = tarfile.SYMTYPE, "/etc/passwd"
        tar.addfile(link)
    real = tarfile.TarFile.extractall

    def without_filter(self, path=".", members=None, *, numeric_owner=False, **named):
        if "filter" in named:
            raise TypeError("extractall() got an unexpected keyword argument 'filter'")
        return real(self, path, members, numeric_owner=numeric_owner, filter="fully_trusted")

    monkeypatch.delattr(tarfile, "data_filter")
    monkeypatch.setattr(tarfile.TarFile, "extractall", without_filter)
    assert molab.extract_archives(folder) == 1
    out = folder / "extracted" / "set"
    assert (out / "set" / "a.wav").read_bytes() == b"RIFF" and archive.exists()
    assert not (out / "set" / "link").exists() and not (folder / "extracted" / "outside.txt").exists()


def test_a_download_is_checked_where_md5_is_refused_for_security(tmp_path, monkeypatch):
    import hashlib

    import helix_lm.scripts.tristream_molab as molab

    real = hashlib.md5

    def fips(*data, usedforsecurity=True):                      # a FIPS machine: md5 only when not for security
        if usedforsecurity:
            raise ValueError("[digital envelope routines] unsupported")
        return real(*data, usedforsecurity=False)

    path = tmp_path / "file.bin"
    path.write_bytes(b"abc")
    monkeypatch.setattr(hashlib, "md5", fips)
    assert molab.file_md5(path) == real(b"abc").hexdigest()


def test_a_wave_is_written_whole_and_a_bad_header_is_said():
    import tempfile
    from pathlib import Path

    import pytest

    from helix_lm.audio.data import read_wave, resample, write_wave

    with tempfile.TemporaryDirectory() as folder:
        x = torch.zeros(2400)
        x[100] = float("nan")
        path = write_wave(Path(folder) / "x.wav", x, 24000)
        assert sorted(p.name for p in Path(folder).iterdir()) == ["x.wav"]    # no part-written file left behind
        assert bool(torch.isfinite(read_wave(path, 24000)).all())
    with pytest.raises(ValueError, match="sample rate"):
        resample(torch.ones(100), 0, 24000)
    empty = resample(torch.zeros(0, dtype=torch.int16), 44100, 24000)
    assert empty.shape == (0,) and empty.dtype == torch.float32


def test_silence_has_no_key_it_is_sure_of():
    # a flat chroma correlates with nothing (not a number): it read as C major with full confidence
    from helix_lm.music.analysis import estimate_key

    assert estimate_key(torch.zeros(12, 50))[2] <= 0.5
