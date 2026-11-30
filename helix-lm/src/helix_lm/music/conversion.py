# Copyright 2026 Nathan. Licensed under the Apache License, Version 2.0.
"""
The voice-swap pipeline: a full song plus a reference voice in, the same song sung by that voice out.

    separate -> analyse -> (duet: pick the singer) -> capture the vocal's effects -> convert to the cloned
    voice -> re-apply the effects -> place in the mix -> quality gates

Each step is a function here so a product can swap any of them for a stronger component (an open separator
with a licence, a trained TriStream-2, a dedicated dereverberator). The pipeline never invents what it cannot
measure: when the input vocal has a room, the output gets the same room; when the reference voice cannot reach
the melody, the melody is moved by octaves or compressed and the log says so; when the result fails a gate
(bleed, glitches, pitch error), the report says which.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import torch

from ..audio.singing import estimate_f0
from .analysis import AnalysisResult, analyze, reverb_time
from .effects import detect_glitches, limit, match_reverb, place_in_mix, repair_glitches, retune
from .harmony import fit_to_range
from .inputs import at_level, clip_inputs, gates_for, hop_of, level_of, pitch_track, prompt_inputs
from .separation import BandSplitSeparator, bleed_report, harmonic_gate, try_pretrained
from .tristream import resample_pitch, stretch_known


@dataclass
class SwapReport:
    analysis: AnalysisResult | None
    range_action: str
    captured: dict
    bleed: dict
    glitches_before: int
    glitches_after: int
    singer_index: int | None = None
    notes: list[str] = field(default_factory=list)

    def summary(self) -> str:
        lines = [
            f"range: {self.range_action}",
            f"captured: {self.captured}",
            f"bleed: {self.bleed.get('leak_db', 0):.1f} dB",
            f"glitches repaired: {self.glitches_before - self.glitches_after} of {self.glitches_before}",
        ]
        if self.singer_index is not None:
            lines.append(f"singer picked: {self.singer_index}")
        return "\n".join(lines + self.notes)


class Converter:
    """
    What converts a dry vocal into another voice: ``convert(vocal, f0_hz, speaker_embedding, sample_rate)
    -> vocal``. The default uses TriStream-2's editing path when a model is given; without one it returns the
    input (so the rest of the pipeline can be exercised and measured), and says so in the report.
    """

    def __init__(self, model=None, codec=None, speaker_encoder=None, refiner=None, gates=None) -> None:
        self.model, self.codec, self.speaker_encoder = model, codec, speaker_encoder
        self.refiner, self.gates = refiner, gates
        self.last_report = None
        self.last_reference = None
        # long tracks are converted in chunks on one global grid. A chunk must not be longer than the clips the
        # model was trained on (see chunk_for): load_converter sets this from the model's configuration
        self.chunk_seconds = 30.0
        self.candidates = 1  # tries per conversion; the best by voice and words is kept (see best_of)
        self.guidance = 1.0  # above 1 sharpens the voice; load_converter sets it for a model taught for it
        self._prompt: tuple | None = None  # the voice prompt of the last reference, kept across chunks
        self.anchors: torch.Tensor | None = None  # frames where the song turns: chunk edges snap to them

    def device(self) -> torch.device:
        """Where the model runs. Audio comes in on any device (read from disk: the CPU) and is moved here; until
        2.4.1 it was not, and every conversion with the model on a GPU stopped on a device mismatch."""
        return next(self.codec.parameters()).device if self.codec is not None else torch.device("cpu")

    def embed(self, reference: torch.Tensor, sample_rate: int, robust: bool = True) -> torch.Tensor:
        """The voice embedding of a reference; robust by default (cleaned, windowed, trimmed mean: see
        ``intake.reference_embedding``), with the report kept in ``self.last_reference``."""
        if self.codec is None or self.speaker_encoder is None:
            return torch.zeros(1, 192)
        if self.level() > 0:  # at the level the model was taught at
            reference = at_level(reference.float(), 0.7 * self.level())[0]
        if robust:
            from .intake import reference_embedding

            embedding, self.last_reference = reference_embedding(
                reference, sample_rate, self.codec, self.speaker_encoder
            )
            return embedding
        return self.speaker_encoder(self.codec.listen(reference[None].to(self.device())))

    def level(self) -> float:
        """The peak this model's clips are brought to before they are read; 0 for a model that reads them as
        they are (every model before 2.7)."""
        return level_of(self.model.config) if self.model is not None else 0.0

    def voice_prompt(self, reference, sample_rate: int) -> dict:
        """The stretch of the reference with the most sung or spoken frames, as the voice prompt of a model that
        was trained with one (``config.prompt_seconds > 0``): its frames, its pitch and its content codes, laid
        before the clip so the model reads the voice from real frames of it. Empty for an older model."""
        seconds = float(getattr(getattr(self.model, "config", None), "prompt_seconds", 0.0) or 0.0)
        if seconds <= 0 or not torch.is_tensor(reference) or reference.shape[-1] < sample_rate // 2:
            return {}
        key = (id(reference), tuple(reference.shape), sample_rate)
        if self._prompt is not None and self._prompt[0] == key:
            return self._prompt[1]
        with torch.no_grad():
            wave = reference.to(self.device()).float()
            wave = wave.reshape(-1, wave.shape[-1]).mean(0)
            if self.level() > 0:
                wave = at_level(wave, 0.7 * self.level())[0]
            rate = self.codec.config.frame_rate
            hop = hop_of(self.codec, sample_rate)
            f0 = pitch_track(wave[None], sample_rate, rate)[0][0]
            want = int(seconds * rate)
            if f0.numel() > want:
                voiced = (f0 > 0).float()[None, None]
                start = int(torch.nn.functional.avg_pool1d(voiced, want, 1)[0, 0].argmax())
                wave = wave[start * hop : (start + want) * hop]
            wave = wave[: max(hop, wave.shape[-1] // hop * hop)]
            prompt = prompt_inputs(self.codec, self.model.config, wave[None], sample_rate)  # as training made it
        self._prompt = (key, prompt)
        return prompt

    def best_of(self, batch: dict, steps: int, speaker: torch.Tensor) -> torch.Tensor:
        """``self.candidates`` tries from different noise, each judged by how near the speaker encoder hears
        it to the voice asked for, plus half the share of frames whose content codes are the input's (the codec
        of this package reads them from the frames; the pretrained backend turns the frames into sound and
        hears it). The best is kept. Flow sampling is a draw; taking the best of a few by the model's own
        judges costs only time at conversion, and none in training."""
        best, best_score = None, float("-inf")
        for seed in range(max(1, self.candidates)):
            frames = self.model.sample(batch, steps=steps, guidance=self.guidance,
                                       generator=torch.Generator().manual_seed(1000 + seed))  # fmt: skip
            with torch.no_grad():
                heard = torch.nn.functional.normalize(self.speaker_encoder(frames).float(), dim=-1)
                score = float((heard * torch.nn.functional.normalize(speaker.float(), dim=-1)).sum(-1).mean())
                if batch.get("semantic") is not None:
                    codes = self.codec.content_of_frames(frames)  # the content codes of what was produced
                    n = min(codes.shape[1], batch["semantic"].shape[1])
                    score += 0.5 * float((codes[:, :n] == batch["semantic"][:, :n]).float().mean())
            if score > best_score:
                best, best_score = frames, score
        return best

    def convert(
        self,
        vocal: torch.Tensor,
        f0_hz: torch.Tensor,
        speaker: torch.Tensor,
        sample_rate: int,
        steps: int = 16,
        reference: torch.Tensor | None = None,
        quality: float | None = None,
        tract_ratio: float | torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, str]:
        """``vocal (N,)`` sung in the voice of ``speaker`` (and of ``reference``, as the voice prompt), on the
        pitch ``f0_hz`` (any frame rate; it is brought to the codec's). A model taught on clips at a set level
        hears the vocal at that level, and the result is given back at the vocal's own."""
        if self.model is None or self.codec is None:
            return vocal, "no model: the vocal was passed through unchanged"
        gain, top = 1.0, float(vocal.abs().max()) if vocal.numel() else 0.0
        if self.level() > 0 and top > 1e-4:
            gain = 0.7 * self.level() / top
        out, how = self._convert(vocal * gain, f0_hz, speaker, sample_rate, steps, reference, quality, tract_ratio)
        return out / gain, how

    def _convert(
        self, vocal, f0_hz, speaker, sample_rate, steps=16, reference=None, quality=None, tract_ratio=None
    ) -> tuple[torch.Tensor, str]:
        hop = hop_of(self.codec, sample_rate)
        if vocal.shape[-1] > self.chunk_seconds * sample_rate:
            return self._convert_long(vocal, f0_hz, speaker, sample_rate, steps, reference, hop, quality, tract_ratio)
        home, device = vocal.device, self.device()  # the result goes back where the vocal came from
        vocal, f0_hz, speaker = vocal.to(device), f0_hz.float().to(device), speaker.to(device)
        if torch.is_tensor(reference):
            reference = reference.to(device)
        if torch.is_tensor(tract_ratio):
            tract_ratio = tract_ratio.to(device)
        config = self.model.config
        made = clip_inputs(self.codec, config, vocal[None], sample_rate, f0=f0_hz[None])  # as training made them
        frames, f0, codes = made["frames"], made["f0"], made["semantic"]
        t = frames.shape[1]
        batch = {
            "source": made["source"], "noise": made["noise"], "frames": frames,
            "phonemes": torch.full((1, 1), -1, dtype=torch.long, device=device), "speaker": speaker,
        }  # fmt: skip
        if int(codes.max()) < config.semantic_codebook:  # a model trained with this codec's content codes
            batch["semantic"] = codes[:, :t]
        batch.update(self.voice_prompt(reference, sample_rate))
        if quality is not None:
            batch["quality"] = torch.tensor([float(quality)], device=device)
        if tract_ratio is not None:
            if torch.is_tensor(tract_ratio) and tract_ratio.dim() == 1 and tract_ratio.numel() > 1:
                curve = torch.nn.functional.interpolate(tract_ratio.float()[None, None], size=t, mode="linear")[0]
                batch["tract_ratio"] = curve  # (1, T): a smooth per-frame formant move, no wall at a register break
            else:
                batch["tract_ratio"] = torch.tensor([float(tract_ratio)], device=device)
        if self.gates is not None or self.refiner is not None:
            from .failsafe import synthesize_with_gates

            gates = self.gates or gates_for(config, steps=steps)
            wave, report = synthesize_with_gates(
                self.model, self.codec, batch, sample_rate, f0[0], refiner=self.refiner,
                speaker_encoder=self.speaker_encoder, reference_wave=reference, source_wave=vocal, gates=gates,
            )  # fmt: skip
            self.last_report = report
            how = f"converted with TriStream-2 through the fail-safe loop ({len(report.rounds)} round(s), "
            how += f"{'passed' if report.ok else 'failed: ' + ', '.join(report.final.get('failed', []))})"
            return fit_to(wave, vocal.shape[-1]).to(home), how
        how = f"converted with TriStream-2 in {steps} flow steps"
        if self.candidates > 1 and self.speaker_encoder is not None:
            out_frames = self.best_of(batch, steps, speaker)
            how += f", the best of {self.candidates} tries by voice and words"
        else:
            out_frames = self.model.sample(batch, steps=steps, guidance=self.guidance)
        if "prompt_frames" in batch:
            how += ", with a voice prompt"
        if self.guidance != 1.0:
            how += f", guidance {self.guidance:g}"
        wave = self.codec.decode_frames(out_frames)[0, 0]
        return fit_to(wave, vocal.shape[-1]).to(home), how

    def _convert_long(
        self, vocal, f0_hz, speaker, sample_rate, steps, reference, hop, quality=None, tract_ratio=None
    ) -> tuple[torch.Tensor, str]:
        """Chunks on one global frame grid (frame i is always samples [i*hop, (i+1)*hop)), edges snapped to the
        song's transitions, crossfaded; drift measured afterwards and reported (music.longform)."""
        from .longform import drift_curve, drift_rate, render_long

        frame_rate = sample_rate / hop
        total_frames = vocal.shape[-1] // hop
        f0 = resample_pitch(f0_hz.float(), total_frames)
        curve = None
        if torch.is_tensor(tract_ratio) and tract_ratio.dim() == 1 and tract_ratio.numel() > 1:
            curve = torch.nn.functional.interpolate(tract_ratio.float()[None, None], size=total_frames, mode="linear")
            curve = curve[0, 0]
        hows: list[str] = []

        def synth(start: int, end: int) -> torch.Tensor:
            seg = vocal[start * hop : end * hop]
            ratio = curve[start:end] if curve is not None else tract_ratio
            out, how = self._convert(seg, f0[start:end], speaker, sample_rate, steps, reference, quality, ratio)
            hows.append(how)
            return out

        wave = render_long(
            synth,
            total_frames,
            hop,
            chunk_frames=int(self.chunk_seconds * frame_rate),
            overlap_frames=int(2 * frame_rate),
            anchors=self.anchors,
        )
        times, lags, reliable = drift_curve(f0, wave, sample_rate, frame_rate)
        drift = drift_rate(times, lags, reliable)
        self.last_drift = drift
        how = f"{len(hows)} chunks on one grid; drift {drift['ms_per_minute']:+.1f} ms/min, "
        how += f"offset {drift['offset_ms']:+.0f} ms"
        return fit_to(wave, vocal.shape[-1]), how


def chunk_for(config) -> float:
    """Seconds of a long track converted at once by a model with this configuration: the length of its
    training clips. The model's encoders add a learned vector for each position in the sequence, and a position
    past the longest training clip (with its prompt) was never taught. Until 2.7 a long track was converted
    30 s at a time by models trained on 12 s clips: from the thirteenth second of every chunk on, the model
    read positions it had never seen."""
    seconds = float(getattr(config, "clip_seconds", 0.0) or 0.0)
    return min(30.0, seconds if seconds > 0 else 12.0)


def fit_to(wave: torch.Tensor, length: int) -> torch.Tensor:
    """``wave`` cut or filled with silence at its end to ``length`` samples: a codec gives whole frames, and
    what is laid back into a mix must be as long as what was taken out."""
    if wave.shape[-1] >= length:
        return wave[..., :length]
    return torch.nn.functional.pad(wave, (0, length - wave.shape[-1]))


def model_file(root: str | Path, size: str = "ts-765m") -> Path | None:
    """The checkpoint to use a model from: ``best.pt``, the averaged weights that scored best on held-out
    clips while training (2.7), when the run kept one that is not from after ``latest.pt``; else ``latest.pt``;
    None when there is neither."""
    import json

    run = Path(root) / "runs" / size
    latest, best = run / "latest.pt", run / "best.pt"

    def step(path: Path) -> int:
        try:
            return int(json.loads(path.with_suffix(".json").read_text()).get("step", 0))
        except Exception:
            return 0

    if best.exists() and (not latest.exists() or step(best) <= max(step(latest), 1)):
        return best
    return latest if latest.exists() else None


def load_reader(codec, state: dict) -> None:
    """The reader a model was trained beside (it reads units and pitch back from frames), put into a codec
    that has one: the averaged weights when the checkpoint kept them."""
    weights = state.get("ema_reader") or state.get("reader")
    if weights and getattr(codec, "reader", None) is not None:
        codec.reader.load_state_dict(weights)


def load_converter(root: str | Path, size: str = "ts-765m", device: str | torch.device | None = None) -> Converter:
    """
    A :class:`Converter` from a molab root (``codec/codec.pt`` and ``runs/<size>/latest.pt`` as
    ``helix_lm.scripts.tristream_molab`` writes them). Without both files it returns the pass-through converter,
    so the pipeline still runs and the report says that no model was used.
    """
    from ..audio import SpeakerEncoder
    from ..audio.pretrained import codec_from_state
    from .tristream import TriStreamConfig, TriStreamForSinging

    root = Path(root)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    codec_path, model_path = root / "codec" / "codec.pt", model_file(root, size)
    if not codec_path.exists() or model_path is None:
        return Converter()
    codec = codec_from_state(torch.load(codec_path, map_location="cpu"), device)  # either backend
    state = torch.load(model_path, map_location=device)
    config = TriStreamConfig(**state["config"])
    model = TriStreamForSinging(config).to(device).eval()
    model.load_state_dict(state.get("ema_model") or state["model"])  # the averaged weights when training kept them
    speaker = SpeakerEncoder(frame_dim=codec.config.dim, embedding_dim=config.speaker_dim).to(device).eval()
    speaker.load_state_dict(state.get("ema_speaker") or state["speaker"])
    load_reader(codec, state)
    converter = Converter(model, codec, speaker)
    converter.chunk_seconds = chunk_for(config)
    converter.candidates = 3
    converter.guidance = 2.0 if getattr(config, "guide_prompt", False) else 1.0  # a model taught for guidance
    return converter


def capture_effects(vocal: torch.Tensor, sample_rate: int, analysis: AnalysisResult | None) -> dict:
    """What was done to the original vocal, to do it again to the new one: room decay and a retune estimate."""
    decay = reverb_time(vocal, sample_rate)
    f0 = estimate_f0(vocal[None], sample_rate, frame_rate=25)[0]
    voiced = f0[f0 > 0]
    retuned = 0.0
    if voiced.numel() > 10:
        midi = 69 + 12 * torch.log2(voiced / 440.0)
        retuned = float((midi - midi.round()).abs().lt(0.08).float().mean())  # a hard-tuned vocal sits on the grid
    from .effects import estimate_room

    room = estimate_room(vocal, sample_rate) if decay > 0.1 else None
    return {"reverb": decay, "retune_fraction": retuned, "autotuned": retuned > 0.7, "room": room}


def swap_voice(
    song: torch.Tensor,
    reference: torch.Tensor,
    sample_rate: int,
    converter: Converter | None = None,
    separator: BandSplitSeparator | None = None,
    singer_reference: torch.Tensor | None = None,
    vocal_db_above: float = 2.0,
    gate_harmonics: bool = True,
) -> tuple[torch.Tensor, SwapReport]:
    """
    ``song``: a full mix; ``reference``: the voice to put on it; ``singer_reference``: for a duet, a clip of the
    singer to replace (the other voice is kept). Returns the new mix and a report.
    """
    converter = converter or Converter()
    notes = []
    # 0. intake: measure the inputs, clean what the measurement calls for, keep the quality as a condition
    from .intake import assess_input, clean_input

    intake = assess_input(song, sample_rate)
    if intake["quality"] < 0.85:
        song, applied = clean_input(song, sample_rate, intake)
        if applied:
            notes.append(f"song intake ({intake['kind']}, quality {intake['quality']:.2f}): " + "; ".join(applied))
    ref_intake = assess_input(reference, sample_rate)
    if ref_intake["quality"] < 0.85:
        reference, applied = clean_input(reference, sample_rate, ref_intake)
        if applied:
            notes.append(f"reference intake ({ref_intake['kind']}): " + "; ".join(applied))
    # 1. separation: a pretrained open separator when installed, the band-split model when given, else a notch
    pretrained = try_pretrained()
    if pretrained is not None:
        stems = pretrained(song, sample_rate)
        vocal = stems["vocals"]
        instrumental = sum(v for k, v in stems.items() if k != "vocals")
        notes.append("separated with HT-Demucs (MIT)")
    elif separator is not None:
        with torch.no_grad():
            out = separator(song[None])[0]
        vocal = out[separator.config.stems.index("vocals")]
        instrumental = out.sum(0) - vocal
        notes.append("separated with the band-split separator")
    else:
        vocal, instrumental = song, torch.zeros_like(song)
        notes.append("no separator available: the song was treated as a dry vocal")
    analysis = None
    try:
        analysis = analyze(song, sample_rate)
    except Exception as error:
        notes.append(f"analysis skipped: {type(error).__name__}")
    # 2. duet: pull the chosen singer
    singer_index = None
    if (
        singer_reference is not None
        and separator is not None
        and separator.film is not None
        and converter.speaker_encoder is not None
    ):
        embeddings = torch.stack(
            [converter.embed(singer_reference, sample_rate)[0], converter.embed(vocal, sample_rate)[0]]
        )[None]
        with torch.no_grad():
            singers = separator.extract(vocal[None], embeddings)[0]
        singer_index = 0
        other = singers[1]
        vocal = singers[0]
        instrumental = instrumental + other
        notes.append("duet: the referenced singer was extracted; the other voice stays in the mix")
    # 3. capture the effects, track the pitch, keep the harmonics clean
    captured = capture_effects(vocal, sample_rate, analysis)
    f0 = estimate_f0(vocal[None], sample_rate, frame_rate=25)[0]
    tracked = f0.clone()  # the melody as sung, before it is moved for the new voice
    rate = float(converter.codec.config.frame_rate) if converter.codec is not None else 25.0
    if gate_harmonics and separator is not None:
        spec = separator.stft(vocal[None])
        gated = harmonic_gate(spec, f0, sample_rate, separator.config.n_fft)
        vocal = separator.istft(gated, vocal.shape[-1])[0]
    # 4. range: can the new voice sing it? (octaves first, compression last)
    voiced = f0[f0 > 0]
    range_action = "as is"
    ref_f0 = estimate_f0(reference[None], sample_rate, frame_rate=25)[0]
    ref_voiced = ref_f0[ref_f0 > 0]
    if voiced.numel() > 5 and ref_voiced.numel() > 5:
        midi = (69 + 12 * torch.log2(voiced / 440.0)).round().long().tolist()
        low = int(69 + 12 * torch.log2(ref_voiced.quantile(0.05) / 440.0)) - 2
        high = int(69 + 12 * torch.log2(ref_voiced.quantile(0.95) / 440.0)) + 4
        fitted, range_action = fit_to_range(midi, low, high)
        if range_action != "as is":
            shift = sum(fitted) / len(fitted) - sum(midi) / len(midi)
            f0 = torch.where(f0 > 0, f0 * 2 ** (shift / 12), f0)
            notes.append(f"melody moved for the new voice's range: {range_action}")
    if captured["autotuned"] and analysis is not None:
        f0 = retune(f0, analysis.key[0], analysis.key[1], speed=0.9)
    # 4b. register: what the new voice can do with this melody, and the bounded formant move
    from .register import comfortable_range, register_plan, tract_ratio_curve, tract_scale

    tract_ratio = None
    if voiced.numel() > 5 and ref_voiced.numel() > 5:
        ref_range = comfortable_range(reference, sample_rate)
        plan = register_plan(
            ref_range,
            (float(voiced.quantile(0.05)), float(voiced.quantile(0.95))),
            tract_scale(reference, sample_rate),
        )
        tract_ratio = tract_ratio_curve(f0, ref_range, 25.0)  # per frame and smooth: no wall at a register break
        where = (
            f"{plan['semitones_below']:.0f} st below the voice's bottom"
            if plan["semitones_below"] > plan["semitones_above"]
            else f"{plan['semitones_above']:.0f} st above the voice's top"
        )
        notes.append(f"register: {plan['register']} ({where}); {plan['action']}")
    # 5. convert (the intake quality and the register plan travel with the batch)
    if analysis is not None:
        from .longform import transition_frames

        converter.anchors = transition_frames(analysis, rate)
    if rate != 25.0 and vocal.shape[-1] >= sample_rate // 10:
        # a codec with finer frames gets the pitch tracked at its own rate (every turn of a run, every cycle
        # of a vibrato), with the moves made above (octaves for the range, the retune) laid on it as a ratio
        fine = estimate_f0(vocal[None], sample_rate, frame_rate=rate)[0]
        both = (f0 > 0) & (tracked > 0)  # where the move is known; it is carried through the gaps between
        f0 = fine * stretch_known(f0 / tracked.clamp(min=1.0), both, fine.numel())
    speaker = converter.embed(reference, sample_rate)
    last_reference = getattr(converter, "last_reference", None)
    if last_reference and not last_reference.get("ok", True):
        notes.append(
            f"reference warning: contamination {last_reference['contamination']:.2f}; "
            f"dropped {last_reference['dropped']}"
        )
    converted, how = converter.convert(
        vocal, f0, speaker, sample_rate, reference=reference, quality=intake["quality"], tract_ratio=tract_ratio
    )
    notes.append(how)
    # 6. re-apply the room (per band, with its pre-delay), place in the mix, gates
    converted = match_reverb(converted, sample_rate, captured["reverb"], 0.0, room=captured.get("room"))
    before = detect_glitches(converted, sample_rate)
    converted = repair_glitches(converted, sample_rate, before)
    after = detect_glitches(converted, sample_rate)
    mix = (
        place_in_mix(converted, instrumental, sample_rate, vocal_db_above=vocal_db_above, room_decay=0.0)
        if instrumental.abs().max() > 0
        else limit(converted)
    )
    bleed = (
        bleed_report(vocal, instrumental, sample_rate)
        if instrumental.abs().max() > 0
        else {"leak_ratio": 0.0, "leak_db": -120.0, "silent_fraction": 0.0}
    )
    report = SwapReport(
        analysis,
        range_action,
        captured,
        bleed,
        int(before["clicks"].numel() + before["dropouts"].numel()),
        int(after["clicks"].numel() + after["dropouts"].numel()),
        singer_index,
        notes,
    )
    return mix, report
