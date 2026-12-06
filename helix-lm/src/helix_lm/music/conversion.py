# Copyright 2026 Nathan. Licensed under the Apache License, Version 2.0.
"""
The voice-swap pipeline: a full song plus a reference voice in, the same song sung by that voice out.

    separate -> analyse -> (duet: pick the singer) -> capture the vocal's effects -> convert to the cloned
    voice -> re-apply the effects -> place in the mix -> quality gates

Each step is a function here so a product can swap any of them for a stronger component (an open separator
with a licence, a trained TriStream-2, a dedicated dereverberator). The pipeline never invents what it cannot
measure: when the input vocal has a room, the output gets the same room; when the reference voice cannot reach
the melody, the melody is moved (by octaves on a song, so it stays in the key of the band) and the log says by
how much and what is still out of reach; when the result fails a gate (bleed, glitches, pitch error), the
report says which.
"""

from __future__ import annotations

import contextlib
import math
import os
from dataclasses import dataclass, field
from pathlib import Path

import torch

from ..audio.singing import estimate_f0
from .analysis import AnalysisResult, analyze, reverb_time
from .effects import detect_glitches, limit, match_reverb, place_in_mix, repair_glitches, retune
from .inputs import (
    at_level,
    band_temperature,
    bands_below,
    clip_inputs,
    gates_for,
    hop_of,
    level_of,
    measured,
    pitch_track,
    prompt_inputs,
    steady_melody,
    texture_of,
    texture_of_wave,
    vibrato_depth,
    with_texture,
)
from .key import moved, plan_for_reference, transpose
from .lead import split_lead
from .regularize import align_frames, shift_timbre
from .seams import taper_end
from .separation import BandSplitSeparator, bleed_report, harmonic_gate, try_pretrained
from .tristream import (
    SAMPLE_FINISH_AT,
    SAMPLE_TEMPERATURE,
    SAMPLE_TEMPERATURE_TOP,
    resample_pitch,
    source_features,
    stretch_known,
)
from .vocal_fx import (
    FxProfile,
    analyze_fx,
    clean_for_analysis,
    for_the_tracker,
    melody_for_model,
    move_voice,
    reapply_fx,
    source_mask,
)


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
        self.temperature = 1.0  # the starting noise of the flow: below 1 a steadier rendition (TriStream.sample)
        self.solver = "euler"   # "midpoint": two evaluations a step, a second-order error
        self.finish_at = 1.0    # below 1: the flow's last stretch in one step (TriStream.sample)
        self.steady = False     # True: the tracker's jitter taken off the melody first (inputs.steady_melody)
        # True: what the model hears of the vocal is played at the speed that moves its formants towards the new
        # voice's (within the +-20% training moved them by), as every conversion lesson in training hides the
        # input's voice: the content codes know the singer, and less of the old one reaches the model
        self.hide_voice = False
        self._hide = 1.0
        # how much of the new voice's texture (how breathy, how rough it is while it sings) replaces the
        # vocal's own in what the noise stream is told (see inputs.with_texture); load_converter sets 1
        self.texture = 0.0
        self._texture: tuple | None = None  # (the new voice's texture, the whole vocal's), for every chunk
        self._prompt: tuple | None = None  # the voice prompt of the last reference, kept across chunks
        self.anchors: torch.Tensor | None = None  # frames where the song turns: chunk edges snap to them
        # where the last conversion handed back the vocal as it came in (no model, or the model's singing failed
        # its gates), as (start, end) samples: the caller must not treat those stretches as the new voice
        self.source_spans: list[tuple[int, int]] = []
        # a chunk whose conversion raises (out of memory, a fault in the card) is handed back as it came in, and
        # the rest of the song goes on: swap_voice asks for this. The benchmark does not, and such a fault is
        # raised there, so that the vocal as it came in is never scored as the model's
        self.hand_back = False
        # the speaker verification model that hears the voice of each try against the voice shown (2.9.4;
        # helix_lm.music.listen.Judge): "auto" loads WavLM's the first time tries are picked, None hears no voice.
        # The tries are never picked by the model's own speaker encoder (2.9.7): draws differ in voice by more than
        # it can tell, and the best of three by it was heard worse by WavLM than one take (0.67 against 0.71, two
        # pairs). Picked this way, three tries were not heard nearer the voice than one either (four conversions,
        # docs/TRISTREAM.md 23.5): what the tries guard is the words, the pitch and the consonants
        self.judge = None
        self.judge_weight = 1.0
        self.judge_problem = ""  # why "auto" could not be loaded, for the report
        # how the person converting asked the voice to sing (helix_lm.music.style.VoiceStyle sets these; the
        # defaults change nothing): the voice made bigger (+) or smaller (-), the vibrato's depth, pitch correction,
        # and the strength the fail-safe loop's guidance is scaled by
        self.depth = 0.0
        self.vibrato = 1.0
        self.tune, self.tune_speed_ms = 0.0, 20.0
        self.strength = 1.0
        # the strength these weights convert at when none is asked for (2.9.7): the one the end of their training
        # heard best (use_settings). A style's strength multiplies it, and the two together never pass 2
        self.base_strength = 1.0
        self.plain: dict | None = None  # the settings the converter was loaded with (VoiceStyle starts from them)
        self.style = None
        # True: the wavering of the new voice's vowels (their envelope at 2 to 13 Hz) is brought down to the
        # vocal's own before the frames are heard (postfilter.calm_warble; the pretrained backend's frames)
        self.calm = False
        # True once the sampler above was set for these weights (converter_from_state, a VoiceStyle): the fail-safe
        # loop then samples with it. A converter built by hand keeps the loop's own (Gates.temperature, finish_at)
        self.sampler_set = False
        # what became of each chunk of the last long conversion (2.9.7): its start and end in seconds, how it was
        # made, and the gates its last take failed. A chunk handed back or sketched is named with its time
        self.chunks: list[dict] = []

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
        # kept with a copy of the reference it was made from: a key made of id() handed one reference the prompt
        # of another (an address is reused once a tensor is freed, and a buffer can be refilled in place)
        key = (tuple(reference.shape), sample_rate)
        if (self._prompt is not None and self._prompt[0] == key
                and torch.equal(self._prompt[2], reference.detach().to(self._prompt[2].device))):  # fmt: skip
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
        self._prompt = (key, prompt, reference.detach().clone())
        return prompt

    def voice_judge(self):
        """The judge the tries' voice is heard by, loaded the first time it is asked for. None when there is none:
        not asked for, asked not to be loaded (``HELIX_LISTEN_JUDGE=encoder``: a test with no network), or not
        loadable here, and then :attr:`judge_problem` says why and the tries are picked without their voice."""
        if isinstance(self.judge, str):
            from .listen import Judge, JudgeUnavailable

            asked, self.judge = self.judge, None
            if asked == "auto" and os.environ.get("HELIX_LISTEN_JUDGE") != "encoder":
                try:
                    self.judge = Judge.speaker_verification(self.device())
                except JudgeUnavailable as error:
                    self.judge_problem = str(error)
        return self.judge

    def picked_by(self) -> str:
        """How the tries were picked, for the report: with the voice heard by the judge, or without it and why."""
        name = getattr(self.judge, "name", None)
        if name:
            return f"the voice heard by {name}"
        return "the voice not heard" + (f": {self.judge_problem}" if self.judge_problem else "")

    def calmer(self, heard_from: torch.Tensor):
        """What is done to sampled frames before they are heard: with :attr:`calm`, the wavering of their vowels
        brought down to that of ``heard_from (1, T, D)``, the vocal's own frames; None when there is nothing to do."""
        if not self.calm or getattr(self.codec, "backend", "own") != "pretrained":
            return None
        from .postfilter import calm_warble

        bands, rate = bands_below(self.codec, 4000.0), float(self.codec.config.frame_rate)
        own = heard_from[0].detach()

        def shape(frames: torch.Tensor) -> torch.Tensor:
            return torch.stack([calm_warble(row, own, rate, bands) for row in frames])

        return shape

    def best_of(self, batch: dict, steps: int, speaker: torch.Tensor, source: torch.Tensor | None = None,
                f0: torch.Tensor | None = None, sample_rate: int = 24000,
                reference: torch.Tensor | None = None, shape=None) -> torch.Tensor:  # fmt: skip
        """``self.candidates`` tries from different noise, each judged, and the best kept. Flow sampling is a
        draw; taking the best of a few costs only time at conversion, and none in training. The judges:

        * the voice (2.9.4, with :attr:`judge` and ``reference``): speaker verification of the try's sound
          against the voice shown, ``judge_weight`` times. Until 2.9.7 the model's own speaker encoder heard the
          voice as well (over the whole try, and on its held notes): the best of three by it was heard worse by
          WavLM than a single take, so it no longer picks. Without a judge the voice is not part of the pick;
        * the words: half the share of frames whose content codes are the input's (the codec of this package
          reads them from the frames; the pretrained backend turns the frames into sound and hears it);
        * the pitch (2.8, with ``source`` and ``f0``): the share of voiced frames more than three semitones
          off the melody asked for counts double against a try, and its fine error a little;
        * the consonants (2.8, with ``source``): how much of the input's onsets the try keeps.

        The voice, the pitch and the consonants listen to the sound, so they need a backend that makes it here
        (the pretrained one)."""
        best, best_score = None, float("-inf")
        sounds = getattr(self.codec, "backend", "own") != "own"
        judge = self.voice_judge() if sounds and torch.is_tensor(reference) and self.candidates > 1 else None
        for seed in range(max(1, self.candidates)):
            frames = self.model.sample(batch, steps=steps, guidance=self.guidance,
                                       generator=torch.Generator().manual_seed(1000 + seed),
                                       temperature=self.temperature, solver=self.solver,
                                       finish_at=self.finish_at)  # fmt: skip
            if shape is not None:
                frames = shape(frames)
            with torch.no_grad():
                score = 0.0
                if batch.get("semantic") is not None:
                    codes = self.codec.content_of_frames(frames)  # the content codes of what was produced
                    n = min(codes.shape[1], batch["semantic"].shape[1])
                    score += 0.5 * float((codes[:, :n] == batch["semantic"][:, :n]).float().mean())
                wave = None
                if sounds and ((source is not None and f0 is not None) or judge is not None):
                    with contextlib.suppress(Exception):  # a judge that cannot be run adds nothing
                        wave = self.codec.decode_frames(frames)[0, 0].float()
                if source is not None and f0 is not None and sounds:
                    score += self._heard(frames, source, f0, sample_rate, wave=wave)
                if judge is not None and wave is not None:
                    with contextlib.suppress(Exception):
                        score += self.judge_weight * judge.similarity(wave.cpu(), reference.float().cpu(), sample_rate)
            # a try whose score is not a number is still a try, but never kept over one whose score is
            if best is None or score > best_score or (math.isnan(best_score) and not math.isnan(score)):
                best, best_score = frames, score
        return best

    def _heard(self, frames: torch.Tensor, source: torch.Tensor, f0: torch.Tensor, sample_rate: int,
               wave: torch.Tensor | None = None) -> float:  # fmt: skip
        """What listening to a try adds to its score: its pitch against the melody asked for, and its onsets
        against the input's (``wave``: the try's sound, when it was made already). A judge that cannot be run adds
        nothing."""
        from .artifacts import consonant_sharpness
        from .failsafe import pitch_errors

        try:
            if wave is None:
                wave = self.codec.decode_frames(frames)[0, 0].float()
            pitch = pitch_errors(wave, f0, sample_rate, self.codec.config.frame_rate)
            n = min(wave.numel(), source.numel())
            kept = consonant_sharpness(wave[:n].cpu(), source[:n].float().cpu(), sample_rate)["ratio"]
            lost = 2.0 * pitch["gross"] + pitch["missing"]  # other notes, and notes that are not there
            return -lost - pitch["rmse_cents"] / 200.0 + 0.3 * min(1.0, float(kept))
        except Exception:
            return 0.0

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
        self.source_spans = []
        self.chunks = []
        if self.model is None or self.codec is None:
            self.source_spans = [(0, vocal.shape[-1])]
            return vocal, "no model: the vocal was passed through unchanged"
        if abs(self.depth) > 1e-6 and torch.is_tensor(reference):  # a bigger (+) or smaller (-) voice was asked for
            from .style import DEPTH_MOST

            mono = reference.float().reshape(-1, reference.shape[-1]).mean(0, keepdim=True)  # channels averaged
            reference = shift_timbre(mono, math.exp(-DEPTH_MOST * self.depth))[0]
            speaker = self.embed(reference, sample_rate)
        gain, top = 1.0, float(vocal.abs().max()) if vocal.numel() else 0.0
        if self.level() > 0 and top > 1e-4:
            gain = 0.7 * self.level() / top
        try:
            self._texture = self._textures(vocal * gain, reference, sample_rate)
        except Exception:  # the texture is a help: without it the noise stream hears the vocal's own
            self._texture = None
        self._hide = 1.0
        if self.hide_voice and torch.is_tensor(reference):
            try:
                from .register import tract_scale

                own = tract_scale(vocal.float().cpu(), sample_rate)
                new = tract_scale(reference.float().cpu(), sample_rate)
                ratio = own / new  # the speed that moves the vocal's formants to the new voice's
                self._hide = float(min(HIDE_MOST, max(1.0 / HIDE_MOST, ratio)))
            except Exception:  # a help: without it the vocal is heard as it is
                self._hide = 1.0
        try:
            out, how = self._convert(vocal * gain, f0_hz, speaker, sample_rate, steps, reference, quality,
                                     tract_ratio)  # fmt: skip
        except Exception as error:
            if not self.hand_back:
                raise
            if torch.cuda.is_available():
                with contextlib.suppress(Exception):
                    torch.cuda.empty_cache()
            out = vocal * gain
            how = (f"the conversion failed ({type(error).__name__}: {str(error)[:80]}): the vocal as it came in, "
                   "unconverted")  # fmt: skip
            self.source_spans = [(0, vocal.shape[-1])]
        finally:
            textured, self._texture = self._texture is not None, None
        if "unconverted" in how and not self.source_spans:  # the whole vocal, in one piece
            self.source_spans = [(0, vocal.shape[-1])]
        if textured:
            how += ", breath and roughness set to the new voice's"
        return out / gain, how

    def _textures(self, vocal: torch.Tensor, reference, sample_rate: int) -> tuple | None:
        """The texture of the voice asked for (from its prompt) and of the whole vocal, for
        :func:`inputs.with_texture`: measured once, so that every chunk of a long track is moved by the same
        amount and a breathy verse stays breathier than the chorus. None when there is nothing to do."""
        config = self.model.config
        if self.texture <= 0 or not measured(config) or not torch.is_tensor(reference):
            return None
        prompt = self.voice_prompt(reference, sample_rate)
        if "prompt_noise" not in prompt:
            return None
        of_voice = texture_of(prompt["prompt_noise"], prompt["prompt_f0"])
        own = texture_of_wave(config, vocal.to(self.device()).float(), sample_rate, hop_of(self.codec, sample_rate))
        if own is None or not bool(torch.isfinite(of_voice).any()) or not bool(torch.isfinite(own).any()):
            return None
        return of_voice, own

    def _convert(
        self, vocal, f0_hz, speaker, sample_rate, steps=16, reference=None, quality=None, tract_ratio=None,
        whole: bool = False,
    ) -> tuple[torch.Tensor, str]:
        hop = hop_of(self.codec, sample_rate)
        # a chunk of the long path is converted as it is (``whole``): sent back to be cut again it was planned
        # again around the same turn of the song, and so on without end
        if not whole and vocal.shape[-1] > self.chunk_seconds * sample_rate:
            return self._convert_long(vocal, f0_hz, speaker, sample_rate, steps, reference, hop, quality, tract_ratio)
        home, device = vocal.device, self.device()  # the result goes back where the vocal came from
        vocal, f0_hz, speaker = vocal.to(device), f0_hz.float().to(device), speaker.to(device)
        if torch.is_tensor(reference):
            reference = reference.to(device)
        if torch.is_tensor(tract_ratio):
            tract_ratio = tract_ratio.to(device)
        config = self.model.config
        made = clip_inputs(self.codec, config, vocal[None], sample_rate, f0=f0_hz[None])  # as training made them
        if abs(self._hide - 1.0) > 0.01:  # the words and the breath as heard at the new voice's size
            heard = shift_timbre(vocal[None], self._hide)
            of_heard = clip_inputs(self.codec, config, heard, sample_rate)
            t_in = made["frames"].shape[1]
            made["semantic"] = align_frames(of_heard["semantic"], t_in, self._hide)
            made["noise"] = align_frames(of_heard["noise"], t_in, self._hide)
        if self.steady or abs(self.vibrato - 1.0) > 1e-6 or self.tune > 0:
            rate = float(self.codec.config.frame_rate)
            if self.steady:
                made["f0"] = steady_melody(made["f0"], rate)
            made["f0"] = vibrato_depth(made["f0"], rate, self.vibrato)
            if self.tune > 0:  # pitch correction on the melody the model sings, not on its sound
                from .fx_tuning import tune_target

                made["f0"] = torch.stack([tune_target(row, rate, amount=self.tune, speed_ms=self.tune_speed_ms)
                                          for row in made["f0"]]).to(made["f0"])  # fmt: skip
            made["source"] = source_features(made["f0"], made["energy"])
        frames, f0, codes = made["frames"], made["f0"], made["semantic"]
        t = frames.shape[1]
        noise = made["noise"]
        if self._texture is not None:  # how breathy the voice is comes from the voice, not from the vocal
            noise = with_texture(noise, f0, self._texture[0], self._texture[1], self.texture)
        batch = {
            "source": made["source"], "noise": noise, "frames": frames,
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
            from dataclasses import replace

            from .failsafe import synthesize_with_gates

            gates = self.gates or gates_for(config, steps=steps)
            # the sampler the converter has (the one best.pt was saved with, moved by the style's liveliness), and
            # the loop's guidance scaled by the style's strength: until 2.9.4 the loop kept its own
            # the strength scales the guidance the loop starts at and the steps it climbs by when a round fails
            sampler = {"temperature": self.temperature, "finish_at": float(self.finish_at)} if self.sampler_set else {}
            press = min(2.0, self.strength * self.base_strength)  # the style's strength on the weights' own
            gates = replace(gates, guidance=1.0 + (gates.guidance - 1.0) * press,
                            guidance_step=gates.guidance_step * press, **sampler)  # fmt: skip
            tries = max(1, int(self.candidates))
            wave, report = synthesize_with_gates(
                self.model, self.codec, batch, sample_rate, f0[0], refiner=self.refiner,
                speaker_encoder=self.speaker_encoder, reference_wave=reference, source_wave=vocal, gates=gates,
                shape_frames=self.calmer(made["frames"]), tries=tries,
                judge=self.voice_judge() if tries > 1 and torch.is_tensor(reference) else None,
            )  # fmt: skip
            self.last_report = report
            how = f"converted with TriStream-2 through the fail-safe loop ({len(report.rounds)} round(s)"
            if tries > 1:
                how += f", the best of {tries} tries with {self.picked_by()}"
            # a stand-in passes the gates where the model did not: "passed" would then say the opposite of what
            # happened
            if report.final.get("fallback") == "source":
                how += "); the model's singing failed its gates, so this is the vocal as it came in, unconverted"
            elif any("sketch" in step for step in report.applied):
                how += ("); the model's singing failed its gates, so the source-filter sketch on the melody asked "
                        "for stands in for it")  # fmt: skip
            else:
                how += f", {'passed' if report.ok else 'failed: ' + ', '.join(report.final.get('failed', []))})"
            return fit_to(wave, vocal.shape[-1]).to(home), how
        how = f"converted with TriStream-2 in {steps} flow steps"
        shape = self.calmer(made["frames"])
        if self.candidates > 1 and self.speaker_encoder is not None:
            out_frames = self.best_of(batch, steps, speaker, vocal, f0[0], sample_rate, reference=reference,
                                      shape=shape)  # fmt: skip
            how += (f", the best of {self.candidates} tries by words, pitch and consonants, with "
                    f"{self.picked_by()}")  # fmt: skip
        else:
            out_frames = self.model.sample(batch, steps=steps, guidance=self.guidance, temperature=self.temperature,
                                           solver=self.solver, finish_at=self.finish_at)  # fmt: skip
            if shape is not None:
                out_frames = shape(out_frames)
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
            self.last_report = None
            try:
                out, how = self._convert(seg, f0[start:end], speaker, sample_rate, steps, reference, quality, ratio,
                                         whole=True)  # fmt: skip
                failed = list((getattr(self.last_report, "final", None) or {}).get("failed", []))
            except Exception as error:  # this chunk as it came in, and the song goes on (see hand_back)
                if not self.hand_back:
                    raise
                if torch.cuda.is_available():
                    with contextlib.suppress(Exception):
                        torch.cuda.empty_cache()
                out = seg
                how = (f"{start * hop / sample_rate:.1f}-{end * hop / sample_rate:.1f} s failed "
                       f"({type(error).__name__}): the vocal as it came in, unconverted")  # fmt: skip
                failed = [type(error).__name__]
            hows.append(how)
            self.chunks.append({"start": start * hop / sample_rate, "end": end * hop / sample_rate, "how": how,
                                "failed": failed})  # fmt: skip
            if "unconverted" in how:  # the last chunk reaches the vocal's end, the part of a frame past it too
                self.source_spans.append((start * hop, vocal.shape[-1] if end >= total_frames else end * hop))
            return out

        overlap = min(int(2 * frame_rate), int(self.chunk_seconds * frame_rate) // 4)
        wave = render_long(
            synth,
            total_frames,
            hop,
            # an edge may snap up to overlap // 2 frames later, to a turn of the song: the chunks are planned that
            # much shorter, so that none is longer than chunk_seconds (one that was went back to _convert_long,
            # which planned it again with the song's own anchors, and so on without end)
            chunk_frames=int(self.chunk_seconds * frame_rate) - overlap // 2,
            overlap_frames=overlap,
            anchors=self.anchors,
            sample_rate=sample_rate,
        )
        times, lags, reliable = drift_curve(f0, wave, sample_rate, frame_rate)
        drift = drift_rate(times, lags, reliable)
        self.last_drift = drift
        how = f"{len(hows)} chunks on one grid; drift {drift['ms_per_minute']:+.1f} ms/min, "
        how += f"offset {drift['offset_ms']:+.0f} ms"
        unconverted = sum("unconverted" in h for h in hows)
        if unconverted:
            how += (f"; {unconverted} of {len(hows)} chunks failed the gates and are the vocal as it came in, "
                    "unconverted" + self._where("unconverted"))
        sketched = sum("sketch" in h for h in hows)
        if sketched:
            how += (f"; {sketched} of {len(hows)} chunks are the source-filter sketch, not the model's singing"
                    + self._where("sketch"))
        return fit_to(wave, vocal.shape[-1]), how

    def _where(self, word: str) -> str:
        """The chunks of the last long conversion whose making says ``word``, each with its time in the song and
        the gates its last take failed: `` (0:36.0 to 0:45.2: pitch, robotic; ...)``."""

        def clock(seconds: float) -> str:
            return f"{int(seconds // 60)}:{seconds % 60:04.1f}"

        said = [f"{clock(c['start'])} to {clock(c['end'])}" + (": " + ", ".join(c["failed"]) if c["failed"] else "")
                for c in self.chunks if word in c["how"]]  # fmt: skip
        return f" ({'; '.join(said)})" if said else ""


def held_mask(f0_hz: torch.Tensor, frame_rate: float, seconds: float = 0.4, cents: float = 80.0) -> torch.Tensor:
    """Where a melody ``f0_hz (T,)`` holds a note: frames in a voiced run of ``seconds`` and more whose pitch,
    with its vibrato averaged out (the middle value over 300 ms, longer than one cycle of a slow, wide
    vibrato), stays within ``cents`` of the run's middle."""
    device = f0_hz.device
    f0 = f0_hz.flatten().float().cpu()  # a loop over the frames: on a GPU every step of it would be a wait
    voiced = f0 > 0
    out = torch.zeros_like(voiced)
    if int(voiced.sum()) < 3:
        return out.to(device)
    k = max(1, int(0.3 * frame_rate)) | 1
    log = 1200.0 * torch.log2(f0.clamp(min=1.0))
    padded = torch.nn.functional.pad(log[None, None], (k // 2, k // 2), mode="replicate")[0, 0]
    smooth = padded.unfold(0, k, 1).median(-1).values
    need = int(seconds * frame_rate)
    start = None
    for i in range(f0.numel() + 1):
        inside = i < f0.numel() and bool(voiced[i])
        if inside and start is not None and abs(float(smooth[i] - smooth[start:i].median())) > cents:
            if i - start >= need:
                out[start:i] = True
            start = i
        elif inside and start is None:
            start = i
        elif not inside and start is not None:
            if i - start >= need:
                out[start:i] = True
            start = None
    return out.to(device)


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
    from ..audio.pretrained import codec_from_state

    root = Path(root)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    codec_path, model_path = root / "codec" / "codec.pt", model_file(root, size)
    if not codec_path.exists() or model_path is None:
        return Converter()
    codec = codec_from_state(torch.load(codec_path, map_location="cpu"), device)  # either backend
    state = torch.load(model_path, map_location=device)
    if state.get("units_id") and getattr(codec, "backend", "") == "pretrained":
        from ..audio.pretrained import units_id

        if state["units_id"] != units_id(codec.units):  # the model would read other words into every code
            raise ValueError(f"{model_path.name} learned on the content units {state['units_id']}, and "
                             f"{codec_path} holds others: take the codec.pt saved with that model")  # fmt: skip
    return converter_from_state(state, codec, device)


def converter_from_state(state: dict, codec, device: str | torch.device | None = None) -> Converter:
    """A :class:`Converter` from a checkpoint already loaded (its averaged weights when it kept them) and a
    codec, set up as :func:`load_converter` sets one up."""
    from ..audio import SpeakerEncoder
    from .tristream import TriStreamConfig, TriStreamForSinging

    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    config = TriStreamConfig.saved(state["config"])
    model = TriStreamForSinging(config).to(device).eval()
    model.load_state_dict(state.get("ema_model") or state["model"])  # the averaged weights when training kept them
    speaker = SpeakerEncoder(frame_dim=codec.config.dim, embedding_dim=config.speaker_dim).to(device).eval()
    speaker.load_state_dict(state.get("ema_speaker") or state["speaker"])
    load_reader(codec, state)
    # what the end of training heard best on these very weights: the sampler (2.9.4), whether the singer heard is
    # hidden (2.9.6) and the strength (2.9.7)
    return use_settings(converter_for(model, speaker, codec), state.get("sampler"), state.get("hide_voice"),
                        state.get("strength"))  # fmt: skip


def use_settings(converter: Converter, sampler: dict | None = None, hide_voice: bool | None = None,
                 strength: float | None = None) -> Converter:  # fmt: skip
    """The settings an end of training saves with weights, put on a converter of them (each left as it is when
    None): the ``sampler`` (``temperature`` of the low bands, ``top`` of the top band, ``finish_at``), whether the
    singer heard is hidden, and the ``strength`` the weights convert at when a style asks for none (above 0, 2 at
    most: the guidance on the voice is scaled by it, as :class:`helix_lm.music.style.VoiceStyle` scales it)."""
    if isinstance(sampler, dict):
        low = float(sampler.get("temperature", SAMPLE_TEMPERATURE))
        converter.temperature = band_temperature(converter.codec, low, float(sampler.get("top", low)))
        converter.finish_at = float(sampler.get("finish_at", converter.finish_at))
    if isinstance(hide_voice, bool):
        converter.hide_voice = hide_voice
    if strength is not None:
        strength = float(strength)
        if not 0.0 < strength <= 2.0:
            raise ValueError(f"a strength of {strength:g} was saved with these weights; it is above 0 and 2 at most")
        unit = 1.0 + (converter.guidance - 1.0) / converter.base_strength  # the guidance at strength 1
        converter.base_strength = strength
        converter.guidance = 1.0 + (unit - 1.0) * strength
    return converter


def converter_for(model, speaker, codec) -> Converter:
    """A :class:`Converter` over a model and its speaker encoder as they are (no copy is made: training listens to
    its own averaged weights through this), set up the way every converter of these weights is."""
    config = model.config
    converter = Converter(model, codec, speaker)
    converter.chunk_seconds = chunk_for(config)
    converter.candidates = 3
    converter.judge = "auto"  # the voice of the tries is heard by WavLM, loaded when tries are first picked
    converter.guidance = 2.0 if getattr(config, "guide_prompt", False) else 1.0  # a model taught for guidance
    converter.texture = 1.0 if measured(config) else 0.0  # the breath of the new voice, not of the old one
    # measured on held-out singers (2.9.4): a colder start, the end of the path in one step, the tracker's jitter
    # off the melody, and the input's voice hidden as training hid it
    converter.temperature = band_temperature(codec, SAMPLE_TEMPERATURE, SAMPLE_TEMPERATURE_TOP)
    converter.finish_at = SAMPLE_FINISH_AT
    converter.sampler_set = True
    converter.steady = converter.hide_voice = True
    # the vowels' wavering brought down to the vocal's own: on eight conversions x1.25 of the take's to x1.13, with
    # 6.4% of the notes lost (7.2%), the clarity, the words and the voice as they were or a little better (2.9.4)
    converter.calm = True
    return converter


#: the most a conversion plays its input faster or slower to hide its voice: the training range (exp 0.18)
HIDE_MOST = 1.197

FX_SAID = {"tuning": "the pitch correction", "color": "the colour (compression, saturation, band)",
           "doubling": "the double", "echo": "the delay", "reverb": "the long reverb"}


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


def _guarded(notes: list, what: str, run, fallback):
    """``run()``, or ``fallback`` with a note when it fails: a step of the swap that is a help (a measure, a room,
    a repair) never costs the whole song."""
    try:
        return run()
    except Exception as error:
        notes.append(f"{what} skipped ({type(error).__name__}: {str(error)[:60]})")
        return fallback


def swap_voice(
    song: torch.Tensor,
    reference: torch.Tensor,
    sample_rate: int,
    converter: Converter | None = None,
    separator: BandSplitSeparator | None = None,
    singer_reference: torch.Tensor | None = None,
    vocal_db_above: float | None = None,
    gate_harmonics: bool = True,
    key: str | int | float = "octave",
    reference_kind: str = "auto",
    backing: str = "keep",
    fx: str = "keep",
    style=None,
) -> tuple[torch.Tensor, SwapReport]:
    """
    ``song``: a full mix, mono ``(N,)`` or stereo ``(2, N)``; ``reference``: the voice to put on it;
    ``singer_reference``: for a duet, a clip of the singer to replace (the other voice is kept). Returns the
    new mix (mono) and a report.

    ``key`` is how the melody may be moved to where the new voice can sing it (:mod:`helix_lm.music.key`):
    ``"octave"`` by whole octaves, so that it stays in the key of the accompaniment; ``"free"`` by any number
    of semitones, the accompaniment moved with it; a number; or ``"none"``. ``reference_kind`` says whether
    the reference is ``"spoken"`` or ``"sung"`` (``"auto"`` when that is not known: see
    :func:`helix_lm.music.key.plan_for_reference`).

    A stereo song has its vocals split into the lead, which is converted, and what is spread around it:
    harmonies, doubles (:mod:`helix_lm.music.lead`). ``backing`` says what becomes of those: ``"keep"`` lays
    them under the new lead as they are, ``"drop"`` leaves them out, ``"convert"`` sings each side in the new
    voice as well.

    ``fx`` is what becomes of the production on the lead (echo and delay throws, reverb, chorus or double, pitch
    correction, saturation, EQ, compression: :mod:`helix_lm.music.vocal_fx`). It is measured and, where it can
    be, taken off before the pitch and the words are read, and a pitch-corrected line is sung as a singer would
    sing it. ``"keep"`` then puts the same production on the new voice, ``"dry"`` leaves the new voice dry, and
    ``"off"`` does none of this (2.8).

    ``style`` (a :class:`helix_lm.music.style.VoiceStyle`) is how the new voice sings: its strength, depth,
    breath, liveliness, vibrato and pitch correction (2.9.4). None leaves the converter as it was set up.
    """
    if backing not in ("keep", "drop", "convert"):
        raise ValueError(f"backing is 'keep', 'drop' or 'convert', not {backing!r}")
    if fx not in ("keep", "dry", "off"):
        raise ValueError(f"fx is 'keep', 'dry' or 'off', not {fx!r}")
    if song.dim() == 2 and song.shape[0] > 2 and song.shape[1] <= 2:  # (N, channels), as soundfile gives it
        song = song.T
    if reference.dim() == 2 and reference.shape[0] > 2 and reference.shape[1] <= 2:
        reference = reference.T
    if song.shape[-1] < sample_rate // 10:
        raise ValueError("the song is shorter than a tenth of a second: there is nothing to convert")
    converter = converter or Converter()
    converter.anchors = None  # the turns of this song, not of the last one this converter sang
    notes = []
    if style is not None:  # checked before anything long starts: a control out of its range is said at once
        style.apply(converter)
        notes.append(f"voice style: {style.said()}")
    if reference.dim() == 2:
        reference = reference.mean(0)
    if reference.shape[-1] < sample_rate // 2 or float(reference.abs().max()) < 1e-4:
        raise ValueError("the reference is shorter than half a second, or silent: no voice can be taken from it")
    # a quiet song (a vocal peaking at -50 dB lost half of its voiced frames to the pitch tracker) is brought up
    # to just under full scale on the way in, and goes out at its own level; a song mastered as songs are (its
    # peaks over -12 dB) goes in as it is
    loudest = float(song.abs().max())
    lift = 0.89 / loudest if 0.0 < loudest < 0.25 else 1.0
    song = song * lift
    stereo = song if song.dim() == 2 and song.shape[0] >= 2 else None
    if song.dim() == 2:
        song = song.mean(0)
    # 0. intake: measure the inputs, clean what the measurement calls for, keep the quality as a condition
    from .intake import assess_input, clean_input

    ref_intake = assess_input(reference, sample_rate)
    if ref_intake["quality"] < 0.85:
        reference, applied = clean_input(reference, sample_rate, ref_intake)
        if applied:
            notes.append(f"reference intake ({ref_intake['kind']}): " + "; ".join(applied))
    # 1. separation: a pretrained open separator when installed, the band-split model when given, else a notch
    pretrained = try_pretrained()
    rest = None  # the vocals that are not the lead: (2, N), from a stereo song
    if pretrained is not None:
        stems = pretrained(song if stereo is None else stereo, sample_rate, stereo=stereo is not None)
        vocal = stems["vocals"]
        others = [v for k, v in stems.items() if k != "vocals"]
        instrumental = sum(others[1:], others[0]) if others else torch.zeros_like(vocal)
        notes.append("separated with HT-Demucs (MIT)")
        if stereo is not None:
            instrumental = instrumental.mean(0)
            vocal, rest, split = split_lead(vocal, sample_rate)
            if split["split"]:
                fate = {"keep": "kept as it is", "drop": "left out", "convert": "converted side by side"}[backing]
                notes.append(f"lead taken from the middle of the stereo picture; {split['rest_share']:.0%} of the "
                             f"vocals' power is spread around it (harmonies, doubles) and is {fate}")  # fmt: skip
            else:
                rest = None
    elif separator is not None:
        with torch.no_grad():
            out = separator(song[None])[0]
        vocal = out[separator.config.stems.index("vocals")]
        instrumental = out.sum(0) - vocal
        notes.append("separated with the band-split separator")
    else:
        vocal, instrumental = song, torch.zeros_like(song)
        notes.append("no separator available: the song was treated as a dry vocal")
    produced = vocal  # the lead as the song has it, before the intake cleans it: where the new voice will sit
    # the intake measures and cleans what the model will hear: the vocal. Run on the whole mix it read every held
    # chord as a noise floor, and its noise gate took the chord out of the song before it was separated
    intake = assess_input(vocal, sample_rate)
    if intake["quality"] < 0.85:
        vocal, applied = clean_input(vocal, sample_rate, intake)
        if applied:
            notes.append(f"vocal intake ({intake['kind']}, quality {intake['quality']:.2f}): " + "; ".join(applied))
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
        produced = vocal
        instrumental = instrumental + other
        notes.append("duet: the referenced singer was extracted; the other voice stays in the mix")
    # 3. capture the effects; take off the production that would mislead the pitch and the words; track the pitch
    plain = {"reverb": 0.0, "retune_fraction": 0.0, "autotuned": False, "room": None}
    captured = _guarded(notes, "the room and the retune", lambda: capture_effects(vocal, sample_rate, analysis), plain)
    # where the new voice sits in the mix: the lead as the song has it (until 2.9.2 the lead after the intake
    # cleaned it, 3 dB under a plate the swap then put back on the new voice)
    as_produced = produced
    profile = FxProfile()
    said = 0
    if fx != "off":
        tempo = float(analysis.tempo) if analysis is not None else None
        profile = _guarded(notes, "reading the production", lambda: analyze_fx(vocal, sample_rate, tempo=tempo),
                           FxProfile())  # fmt: skip
        if profile.found():
            vocal, removed = clean_for_analysis(vocal, sample_rate, profile)
            notes.append(profile.describe() + (f"; {', '.join(removed)} before the pitch and the words were read"
                                               if removed else ""))  # fmt: skip
        notes.extend(profile.notes)
        said = len(profile.notes)  # the notes the later steps add are said at the end
        captured["fx"] = profile.found()
    # a pitch-corrected line is sung as a singer would sing it: the notes stay, the snaps become glides. A line
    # whose fundamental a telephone EQ took away is tracked with one made from its own harmonics
    heard = for_the_tracker(vocal, sample_rate, profile)
    raw_f0 = estimate_f0(heard[None], sample_rate, frame_rate=25)[0]
    f0 = _guarded(notes, "the melody for the model", lambda: melody_for_model(raw_f0, 25.0, profile), raw_f0)
    tracked = f0.clone()  # the melody as sung, before it is moved for the new voice
    # a song with no lead to speak of (an instrumental, a vocal the separator could not find): the separator's
    # bleed would be sung in the new voice. The song is handed back as it is
    sung_seconds = float((f0 > 0).sum()) / 25.0
    lead_db = 10 * math.log10((float(produced.pow(2).mean()) + 1e-12) / (float(instrumental.pow(2).mean()) + 1e-12))
    if sung_seconds < 1.0 or (float(instrumental.abs().max()) > 0 and lead_db < -35.0):
        notes.append(f"no lead vocal to convert ({sung_seconds:.1f} s sung, {lead_db:+.0f} dB against the band): "
                     "the song is handed back as it is")  # fmt: skip
        quiet = {"leak_ratio": 0.0, "leak_db": -120.0, "silent_fraction": 1.0}
        return song / lift, SwapReport(analysis, "as is", captured, quiet, 0, 0, singer_index, notes)
    rate = float(converter.codec.config.frame_rate) if converter.codec is not None else 25.0
    if gate_harmonics and separator is not None:
        spec = separator.stft(vocal[None])
        gated = harmonic_gate(spec, resample_pitch(f0, spec.shape[-1]), sample_rate, separator.config.n_fft)
        vocal = separator.istft(gated, vocal.shape[-1])[0]
    # 4. the key: where the new voice can sing, and the interval that puts the melody there. Nothing is
    #    squeezed: what is still out of reach is sung as written, and the report says how much of it
    ref_f0 = estimate_f0(reference[None], sample_rate, frame_rate=25)[0]
    ref_voiced = ref_f0[ref_f0 > 0]
    if ref_voiced.numel() < 5:
        notes.append("the reference has next to no voiced frames: the new voice's range is not known, so the "
                     "melody is not moved for it")  # fmt: skip
    plan = plan_for_reference(f0, ref_f0, mode=key, kind=reference_kind)
    semitones = float(plan["semitones"])
    range_action = f"moved {semitones:+g} semitones" if semitones else "as is"
    if semitones or plan["after"]["above"] > 0.02 or plan["after"]["below"] > 0.02:
        notes.append(plan["how"])
    if fx == "off" and captured["autotuned"] and analysis is not None:  # 2.8: the model sang the snaps itself
        f0 = retune(f0, analysis.key[0], analysis.key[1], speed=0.9)
    f0 = moved(f0, semitones)
    # 4b. register: what the new voice can do with this melody where it now sits, and the bounded formant move
    from .register import register_plan, tract_ratio_curve, tract_scale

    tract_ratio = None
    voiced = f0[f0 > 0]
    if voiced.numel() > 5 and ref_voiced.numel() > 5:

        def register_of() -> torch.Tensor:
            voice = plan["voice"]  # its limits; the voice is at ease a little inside them
            ref_range = (voice["low"] * 2 ** (2 / 12), voice["high"] * 2 ** (-4 / 12))
            sung = (float(voiced.quantile(0.05)), float(voiced.quantile(0.95)))
            register = register_plan(ref_range, sung, tract_scale(reference, sample_rate))
            where = (
                f"{register['semitones_below']:.0f} st below the voice's bottom"
                if register["semitones_below"] > register["semitones_above"]
                else f"{register['semitones_above']:.0f} st above the voice's top"
            )
            notes.append(f"register: {register['register']} ({where}); {register['action']}")
            return tract_ratio_curve(f0, ref_range, 25.0)  # per frame and smooth: no wall at a register break

        tract_ratio = _guarded(notes, "the register plan", register_of, None)
    # 5. convert (the intake quality and the register plan travel with the batch)
    if analysis is not None:
        from .longform import transition_frames

        converter.anchors = _guarded(notes, "the song's turns", lambda: transition_frames(analysis, rate), None)
    if rate != 25.0 and vocal.shape[-1] >= sample_rate // 10:
        # a codec with finer frames gets the pitch tracked at its own rate (every turn of a run, every cycle
        # of a vibrato), with the moves made above (octaves for the range, the retune) laid on it as a ratio
        heard = for_the_tracker(vocal, sample_rate, profile)  # the vocal as gated above
        fine = melody_for_model(estimate_f0(heard[None], sample_rate, frame_rate=rate)[0], rate, profile)
        both = (f0 > 0) & (tracked > 0)  # where the move is known; it is carried through the gaps between
        f0 = fine * stretch_known(f0 / tracked.clamp(min=1.0), both, fine.numel())
    speaker = converter.embed(reference, sample_rate)
    last_reference = getattr(converter, "last_reference", None)
    if last_reference and not last_reference.get("ok", True):
        notes.append(
            f"reference warning: contamination {last_reference['contamination']:.2f}; "
            f"dropped {last_reference['dropped']}"
        )
    was, converter.hand_back = getattr(converter, "hand_back", False), True  # a chunk that fails is handed back
    try:
        converted, how = converter.convert(
            vocal, f0, speaker, sample_rate, reference=reference, quality=intake["quality"], tract_ratio=tract_ratio
        )
    finally:
        converter.hand_back = was
    notes.append(how)
    # the accompaniment moves by the interval nearest to the melody's within its octave: the same key, and a
    # phase vocoder's smallest move (2.9.1 moved it -15 semitones where -3 gives the same key)
    band_shift = semitones - 12 * round(semitones / 12)
    # where the vocal was handed back as it came in (no model, or the model's singing failed its gates): read now,
    # before the backing vocals are converted with the same converter
    handed_back = source_mask(list(getattr(converter, "source_spans", None) or []), converted.shape[-1], sample_rate)
    if handed_back is not None:
        handed_back = handed_back.to(converted.device)
        if band_shift:
            # the accompaniment is moved with the melody below, and the vocal as it came in would sing in the old
            # key against it: it is moved as the accompaniment is, its formants kept
            converted = converted * (1 - handed_back) + move_voice(converted, sample_rate, band_shift) * handed_back
            notes.append(f"where the vocal was handed back unconverted, it was moved {band_shift:+g} semitones with "
                         "the accompaniment (formants kept)")  # fmt: skip
    # 5b. the vocals around the lead, and an accompaniment that has to follow a move that is not whole octaves
    bed = torch.zeros_like(song)
    if rest is not None and backing != "drop":
        bed = rest.mean(0)
        if backing == "convert" and converter.model is not None:
            sides = []
            for side in rest:
                if float(side.pow(2).mean()) < 1e-3 * float(vocal.pow(2).mean().clamp(min=1e-9)):
                    sides.append(side)  # next to nothing on this side: nothing to sing
                    continue
                line = moved(estimate_f0(side[None], sample_rate, frame_rate=rate)[0], semitones)
                converter.hand_back = True
                try:
                    sides.append(converter.convert(side, line, speaker, sample_rate, reference=reference,
                                                   quality=intake["quality"])[0])  # fmt: skip
                finally:
                    converter.hand_back = was
            bed = torch.stack(sides).mean(0)
    if band_shift and float(instrumental.abs().max()) > 0:
        # the phase vocoder's band stops a few ms before the end: let it go, not cut it (seams.taper_end)
        instrumental = taper_end(transpose(instrumental, band_shift, sample_rate), sample_rate)
        if rest is not None and backing == "keep":
            bed = transpose(bed, band_shift, sample_rate)
        notes.append(f"the accompaniment was moved {band_shift:+g} semitones with the melody (a phase vocoder: "
                     "attacks come out softer; key='octave' leaves it untouched)")  # fmt: skip
    instrumental = instrumental + bed
    # 6. re-apply the room (per band, with its pre-delay), place in the mix, gates
    duck_db = 3.0
    if vocal_db_above is None:  # the new voice sits against the band where the old one sat
        vocal_db_above = 10 * math.log10((float(as_produced.pow(2).mean()) + 1e-12)
                                         / (float(instrumental.pow(2).mean()) + 1e-12))
        duck_db = 0.0  # the ratio measured already has the song's own ducking in it: not 3 dB more on top
    put_back: list[str] = []
    if fx == "keep":  # the production of the original lead, on the new voice
        full = None
        if handed_back is None or float(handed_back.min()) < 1.0:
            full, put_back = reapply_fx(converted, sample_rate, profile, semitones=semitones)
        if handed_back is not None:
            # the vocal handed back still has its colour and its corrector: only what was taken off goes back on it
            kept, put_kept = reapply_fx(converted, sample_rate, profile, semitones=semitones, only=("echo", "reverb"))
            converted = kept if full is None else full * (1 - handed_back) + kept * handed_back
            put_back = [name for name in FX_SAID if name in set(put_back) | set(put_kept)]
            if profile.found():
                notes.append("where the vocal was handed back unconverted, only what was taken off it (the delay, "
                             "the reverb) went back on: its colour and its corrector are its own")  # fmt: skip
        else:
            converted = full
        if put_back:
            notes.append("on the new voice, put back: " + ", ".join(FX_SAID[name] for name in put_back))
    notes.extend(profile.notes[said:])  # what the later steps of the production found or could not do
    if fx == "dry":
        notes.append("the new voice is left dry (fx='dry'): no production and no room put on it")
    elif "reverb" not in put_back:  # a room, or a long reverb the measure could not read
        wet = converted
        converted = _guarded(notes, "the room", lambda: match_reverb(wet, sample_rate, captured["reverb"], 0.0,
                                                                     room=captured.get("room")), wet)  # fmt: skip
    before = detect_glitches(converted, sample_rate)
    mended = converted
    converted = _guarded(notes, "the glitch repair", lambda: repair_glitches(mended, sample_rate, before), mended)
    after = detect_glitches(converted, sample_rate)
    mix = (
        place_in_mix(converted, instrumental, sample_rate, vocal_db_above=vocal_db_above, room_decay=0.0,
                     duck_db=duck_db)  # fmt: skip
        if instrumental.abs().max() > 0
        else limit(converted)
    )
    mix = mix / lift  # the song's own level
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
