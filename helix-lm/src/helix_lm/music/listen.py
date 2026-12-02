# Copyright 2026 Nathan. Licensed under the Apache License, Version 2.0.
"""
Listening to conversions the way a listener judges them, to choose between two sets of weights.

The flow score that training keeps ``best.pt`` by measures how well a singer is sung back in their own voice. It
does not measure whether a new voice is taken on, and in the B300 run of 2.9.2 that was the weak side: speaker
verification put the conversions of ``best.pt`` at 0.73 from the voice asked for and 0.68 from the singer heard,
where a singer's own two takes score 0.93 to 0.97. Here each candidate converts singers it was never taught into
the voices of other such singers, and is heard for:

* the voice: speaker verification (WavLM base plus, fine-tuned for it; MIT) of the result against another take
  of the singer asked for, and against the singer heard. The margin between the two is what a conversion is for;
* the sound: the harmonics-to-noise ratio (a breathy, grainy result reads low);
* the notes: the share of the sung frames that came out without a pitch.

Without ``transformers`` the voice is heard with a speaker encoder given by the caller instead (one encoder for
every candidate, so they are heard alike).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch

SV_MODEL = "microsoft/wavlm-base-plus-sv"


class Judge:
    """``embed(wave (N,), sample_rate) -> (D,)`` unit vectors of whose voice a sound is."""

    def __init__(self, embed, name: str) -> None:
        self._embed, self.name = embed, name

    def embed(self, wave: torch.Tensor, sample_rate: int) -> torch.Tensor:
        with torch.no_grad():
            return torch.nn.functional.normalize(self._embed(wave.reshape(-1).float(), sample_rate).float(), dim=-1)

    def similarity(self, a: torch.Tensor, b: torch.Tensor, sample_rate: int) -> float:
        return float((self.embed(a, sample_rate) * self.embed(b, sample_rate)).sum())

    @classmethod
    def speaker_verification(cls, device=None) -> Judge | None:
        """WavLM's speaker verification head, or None when ``transformers`` or the download is not there."""
        try:
            import torchaudio
            from transformers import AutoFeatureExtractor, WavLMForXVector

            extractor = AutoFeatureExtractor.from_pretrained(SV_MODEL)
            model = WavLMForXVector.from_pretrained(SV_MODEL).eval()
            if device is not None:
                model = model.to(device)
        except Exception:
            return None

        def embed(wave: torch.Tensor, sample_rate: int) -> torch.Tensor:
            wave = torchaudio.functional.resample(wave.cpu(), sample_rate, 16000)
            inputs = extractor(wave.numpy(), sampling_rate=16000, return_tensors="pt")
            inputs = {k: v.to(model.device) for k, v in inputs.items()}
            return model(**inputs).embeddings[0]

        return cls(embed, "speaker verification (WavLM base plus)")

    @classmethod
    def from_encoder(cls, codec, speaker_encoder) -> Judge:
        """A model's own speaker encoder on its codec's frames: the fallback."""

        def embed(wave: torch.Tensor, sample_rate: int) -> torch.Tensor:
            device = next(speaker_encoder.parameters()).device
            return speaker_encoder(codec.listen(wave[None].to(device)))[0]

        return cls(embed, "the model's speaker encoder")


@dataclass
class Pair:
    """A conversion to hear: ``source`` sung in the voice of ``reference``; ``target`` is another take of the
    singer of ``reference`` (the voice the result should be heard as)."""

    source: torch.Tensor
    reference: torch.Tensor
    target: torch.Tensor
    name: str = ""


@dataclass
class Heard:
    voice: float      # speaker verification against the voice asked for
    old_voice: float  # and against the singer heard
    clarity_db: float
    notes_lost: float
    rows: list = field(default_factory=list)

    @property
    def margin(self) -> float:
        return self.voice - self.old_voice

    def said(self) -> str:
        return (f"voice {self.voice:.3f} (the singer heard {self.old_voice:.3f}, margin {self.margin:+.3f}), "
                f"clarity {self.clarity_db:.1f} dB, notes lost {self.notes_lost:.1%}")  # fmt: skip


def hear(converter, pairs: list[Pair], sample_rate: int, judge: Judge) -> Heard:
    """Every pair converted by ``converter`` (the melody moved by whole octaves to the voice, as a swap moves it)
    and heard."""
    from ..audio.singing import estimate_f0
    from ..bench.metrics.periodicity import hnr_db
    from .key import plan_for_reference

    rate = float(converter.codec.config.frame_rate)
    rows = []
    for pair in pairs:
        source, reference = pair.source.reshape(-1).float(), pair.reference.reshape(-1).float()
        plan = plan_for_reference(estimate_f0(source[None], sample_rate, 25.0)[0],
                                  estimate_f0(reference[None], sample_rate, 25.0)[0], "octave", "sung")  # fmt: skip
        ratio = 2.0 ** (float(plan["semitones"]) / 12.0)
        f0 = estimate_f0(source[None], sample_rate, rate)[0] * ratio
        with torch.no_grad():
            made, _ = converter.convert(source, f0, converter.embed(reference, sample_rate), sample_rate,
                                        reference=reference)  # fmt: skip
        made = made.reshape(-1).float().cpu()
        asked = estimate_f0(source[None], sample_rate, 100.0)[0] * ratio
        got = estimate_f0(made[None], sample_rate, 100.0)[0]
        n = min(asked.numel(), got.numel())
        sung = asked[:n] > 0
        lost = float((sung & (got[:n] <= 0)).float().sum() / sung.float().sum().clamp(min=1))
        rows.append({
            "pair": pair.name, "voice": judge.similarity(made, pair.target, sample_rate),
            "old_voice": judge.similarity(made, source, sample_rate),
            "clarity_db": hnr_db(made[None], sample_rate), "notes_lost": lost,
        })  # fmt: skip
    mean = lambda key: float(sum(r[key] for r in rows) / max(1, len(rows)))  # noqa: E731
    return Heard(mean("voice"), mean("old_voice"), mean("clarity_db"), mean("notes_lost"), rows)


def better(new: Heard, old: Heard, margin: float = 0.02, clarity_db: float = 1.0, notes: float = 0.02) -> bool:
    """Whether ``new`` takes on the voice asked for clearly better than ``old`` (by ``margin`` of speaker
    verification, the singer heard counted against it), without sounding worse: no more than ``clarity_db``
    noisier and no more than ``notes`` more of its notes lost."""
    if not all(math.isfinite(v) for v in (new.margin, old.margin, new.clarity_db, old.clarity_db)):
        return False
    return (new.margin >= old.margin + margin and new.clarity_db >= old.clarity_db - clarity_db
            and new.notes_lost <= old.notes_lost + notes)  # fmt: skip


__all__ = ["SV_MODEL", "Heard", "Judge", "Pair", "better", "hear"]
