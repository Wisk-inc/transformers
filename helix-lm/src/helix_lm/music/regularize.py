# Copyright 2026 Nathan. Licensed under the Apache License, Version 2.0.
"""
The data rules: what goes into TriStream's training set, tagged how, mixed how, and what is kept out.

Each rule answers a failure the brief names:

* **accents must not blend into a song** -- every clip carries an explicit accent tag (from metadata, a
  classifier, or ``unknown``); the sampler balances accents per batch instead of letting the biggest corpus
  set the default; the model always sees the tag, so at inference the tag is chosen, never inherited; and the
  content stream is trained to leave an accent classifier guessing (:func:`accent_adversarial_loss`,
  :func:`confusion_loss`), the device TriStream-1 used against singer memorisation, in a form with a floor;
* **low notes, high notes, whistle, bass** -- clips are bucketed by their F0 range and the buckets are
  sampled to a target distribution (:func:`range_buckets`, :func:`balanced_weights`), so the model is not
  mostly alto-tenor by accident; the gaps (whistle register, true bass) are reported as gaps;
* **echo, muffle, autotune, loud instruments, duets** -- :func:`augment` makes the dry target into the
  distorted *input* conditions the model must understand (the target stays dry), including a second singer
  mixed in with a duet label, so the model learns to listen through effects and to separate roles;
* **breath and emotion** -- :func:`breath_events` finds inhalations (low-energy, high-flatness bursts before
  voiced onsets) so they become tokens, and emotion tags are carried from the corpus or left ``unknown``,
  never guessed from lyrics;
* **dry targets only** -- :func:`is_dry_enough` rejects a target with heavy room or instrumental bleed (the
  TriStream-1 rule), measured with the reverb proxy and the bleed report;
* **singer-disjoint splits** -- :func:`split_singers` hashes singer ids so validation voices are never trained on.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import nn

from ..audio.singing import estimate_f0
from .analysis import reverb_time, spectral_rolloff
from .effects import echo, lowpass, muffle, retune

ACCENTS = (
    "unknown",
    "jamaican",
    "trinidadian",
    "us_general",
    "us_southern",
    "uk_rp",
    "uk_london",
    "nigerian",
    "indian",
    "spanish_l2",
    "french_l2",
    "mandarin_l2",
    "other",
)
EMOTIONS = ("unknown", "neutral", "joy", "sadness", "anger", "tenderness", "longing", "triumph", "fear", "calm")
RANGE_BUCKETS = (
    ("bass", 0, 55),
    ("baritone", 55, 60),
    ("tenor", 60, 67),
    ("alto", 67, 72),
    ("soprano", 72, 84),
    ("whistle", 84, 128),
)


@dataclass
class ClipTags:
    singer: str
    accent: str = "unknown"
    emotion: str = "unknown"
    language: str = "en"
    technique: str = "plain"
    f0_low: float = 0.0
    f0_high: float = 0.0
    duet: bool = False
    dry: bool = True
    breaths: list[float] = field(default_factory=list)  # seconds
    domain: str = "singing"  # singing | choir | speech: the sampler balances these, never the corpus sizes

    @property
    def range_bucket(self) -> str:
        if self.f0_high <= 0:
            return "unknown"
        midi = 69 + 12 * math.log2(self.f0_high / 440.0)
        for name, lo, hi in RANGE_BUCKETS:
            if lo <= midi < hi:
                return name
        return "whistle"


# ------------------------------------------------------------------------------------------ splits --
def split_singers(singer_ids: list[str], validation_fraction: float = 0.05) -> dict[str, str]:
    """A stable singer-disjoint split: the hash of the id decides, so it never changes between runs."""
    out = {}
    for sid in singer_ids:
        h = int(hashlib.sha1(sid.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
        out[sid] = "validation" if h < validation_fraction else "train"
    return out


# ------------------------------------------------------------------------------------- range, balance --
def f0_range(wave: torch.Tensor, sample_rate: int) -> tuple[float, float]:
    f0 = estimate_f0(wave[None], sample_rate, frame_rate=25)[0]
    voiced = f0[f0 > 0]
    if voiced.numel() < 5:
        return 0.0, 0.0
    return float(voiced.quantile(0.05)), float(voiced.quantile(0.95))


def range_buckets(tags: list[ClipTags]) -> dict[str, int]:
    counts = {name: 0 for name, _, _ in RANGE_BUCKETS}
    counts["unknown"] = 0
    for t in tags:
        counts[t.range_bucket] += 1
    return counts


def balanced_weights(
    tags: list[ClipTags],
    target: dict[str, float] | None = None,
    by: str = "accent",
    floor: float = 0.25,
    ceiling: float = 4.0,
) -> torch.Tensor:
    """
    Sampling weights that pull the empirical distribution of ``by`` (``accent`` or ``range_bucket``) towards
    ``target`` (uniform over the present classes by default), clipped so no clip is weighted below ``floor``
    or above ``ceiling`` times its natural share.
    """
    keys = [getattr(t, by) if by != "range_bucket" else t.range_bucket for t in tags]
    counts: dict[str, int] = {}
    for k in keys:
        counts[k] = counts.get(k, 0) + 1
    n = len(keys)
    present = sorted(counts)
    target = target or {k: 1.0 / len(present) for k in present}
    weights = []
    for k in keys:
        natural = counts[k] / n
        wanted = target.get(k, 0.0)
        w = (wanted / natural) if natural > 0 else 0.0
        weights.append(min(ceiling, max(floor, w)))
    out = torch.tensor(weights, dtype=torch.float)
    return out / out.sum()


def mixture_weights(
    tags: list[ClipTags],
    speech_share: float = 0.2,
    range_balance: bool = True,
    accent_balance: bool = True,
    boost: torch.Tensor | None = None,
    capped: torch.Tensor | None = None,
    cap: float = 1.0,
) -> torch.Tensor:
    """
    Sampling weights that fix the **domain** shares first and only then balance inside each domain, so a
    thousand hours of speech cannot drown fifteen hours of singing: singing (with choir) gets
    ``1 - speech_share`` of every batch whatever the clip counts, speech gets ``speech_share`` (and zero when
    there is no speech, or no singing). Inside a domain, pitch-range buckets and accents are balanced as
    :func:`balanced_weights` does, and ``boost (n,)`` multiplies a clip's weight inside its domain (clips that
    should be drawn more often: the shares of the domains stay as they are). ``capped (n,)`` marks clips that
    together may be at most ``cap`` of their domain's draws (a synthesizer's renditions among recordings of
    people): where the balance gives them more, they are drawn less and the domain's other clips more. A domain
    that holds nothing else is left as it is. Returns probabilities over ``tags`` summing to one.
    """
    n = len(tags)
    if n == 0:
        return torch.zeros(0)
    is_speech = torch.tensor([t.domain == "speech" for t in tags])
    weights = torch.zeros(n)
    for domain_mask, share in ((~is_speech, 1.0 - speech_share), (is_speech, speech_share)):
        idx = domain_mask.nonzero().flatten()
        if idx.numel() == 0:
            continue
        sub = [tags[i] for i in idx.tolist()]
        inner = torch.ones(len(sub))
        if range_balance:
            inner = inner * balanced_weights(sub, by="range_bucket")
        if accent_balance:
            inner = inner * balanced_weights(sub, by="accent")
        if boost is not None:
            inner = inner * boost[idx].float()
        inner = inner / inner.sum()
        if capped is not None and cap < 1.0:
            marked = capped[idx].bool()
            held = float(inner[marked].sum())
            if held > max(0.0, cap) and held < 1.0:
                inner = torch.where(marked, inner * max(0.0, cap) / held, inner * (1.0 - max(0.0, cap)) / (1.0 - held))
        weights[idx] = inner * share
    if weights.sum() <= 0:  # only one domain present: it gets everything
        weights = balanced_weights(tags, by="range_bucket")
    return weights / weights.sum()


def speech_share_at(progress: float, start: float = 0.5, end: float = 0.1) -> float:
    """The curriculum: speech teaches the source-filter machinery early (half of every batch), then steps
    back so the late training, where the voice's character is set, is sung. Linear in training progress."""
    progress = min(1.0, max(0.0, progress))
    return start + (end - start) * progress


def report_gaps(tags: list[ClipTags]) -> list[str]:
    """What the data cannot teach: ranges and accents with fewer than a token amount of clips."""
    gaps = []
    buckets = range_buckets(tags)
    for name, count in buckets.items():
        if name != "unknown" and count < 20:
            gaps.append(f"range '{name}': {count} clips (record more; the model will not sing it well)")
    accents: dict[str, int] = {}
    for t in tags:
        accents[t.accent] = accents.get(t.accent, 0) + 1
    for name, count in accents.items():
        if name != "unknown" and count < 50:
            gaps.append(f"accent '{name}': {count} clips")
    if accents.get("unknown", 0) > 0.5 * len(tags):
        gaps.append("more than half of the clips have no accent tag: the tag cannot do its job; run the classifier")
    return gaps


# -------------------------------------------------------------------------------------- dryness --
def is_dry_enough(
    wave: torch.Tensor, sample_rate: int, max_reverb: float = 0.6, max_rolloff_hz: float | None = None
) -> tuple[bool, dict]:
    """TriStream-1's rule, measured: reject heavy room (decay proxy) and obviously muffled or band-limited audio."""
    decay = reverb_time(wave, sample_rate)
    rolloff = float(spectral_rolloff(wave, sample_rate).median())
    ok = decay <= max_reverb and (max_rolloff_hz is None or rolloff >= max_rolloff_hz)
    return ok, {"reverb": decay, "rolloff_hz": rolloff}


# ------------------------------------------------------------------------------------------ breath --
def breath_events(wave: torch.Tensor, sample_rate: int, frame_rate: float = 25.0,
                  f0: torch.Tensor | None = None) -> list[float]:  # fmt: skip
    """
    Inhalations: frames that are quiet but not silent, noise-like (high spectral flatness), unvoiced, and
    followed within a second by a voiced onset. Returns their times in seconds. ``f0`` is the clip's pitch at
    ``frame_rate`` when it was tracked already.
    """
    hop = int(sample_rate / frame_rate)
    n_fft = 1024
    window = torch.hann_window(n_fft, device=wave.device)  # on the wave's device: prepare measures on the GPU
    spec = torch.stft(wave, n_fft, hop, window=window, return_complex=True).abs() + 1e-8
    flatness = spec.log().mean(0).exp() / spec.mean(0)
    energy = spec.pow(2).mean(0)
    level = 10 * energy.log10()
    f0 = estimate_f0(wave[None], sample_rate, frame_rate)[0] if f0 is None else f0.to(wave.device)
    frames = min(flatness.shape[0], f0.shape[0])
    peak = level[:frames].max()
    # the tests for every frame at once: as a loop over the frames on a GPU (prepare measures there) it was two
    # or three waits for the card in every 40 ms of audio, an hour of the run's prepare stage
    lv = level[:frames]
    t = torch.arange(frames, device=wave.device)
    voiced = F.pad((f0 > 0).long().cumsum(0), (1, 0))  # voiced[i]: the voiced frames before frame i
    lo, hi = (t + 1).clamp(max=f0.shape[0]), (t + int(frame_rate)).clamp(max=f0.shape[0])
    upcoming = ((voiced[hi] - voiced[lo]) > 0) & (t + 1 < frames)  # a voiced frame within the next second
    found = (lv > peak - 35) & (lv < peak - 12) & (flatness[:frames] > 0.3) & (f0[:frames] == 0) & upcoming
    events = []
    for i in found.nonzero().flatten().tolist():  # the few frames that pass, 0.4 s apart at least
        if not events or i / frame_rate - events[-1] > 0.4:
            events.append(i / frame_rate)
    return events


# ----------------------------------------------------------------------------------- augmentation --
def random_eq(x: torch.Tensor, sample_rate: int, g: torch.Generator) -> tuple[torch.Tensor, dict]:
    """A random spectral tilt (up to +-6 dB per octave about 1 kHz) and one random peaking band (+-6 dB): the
    microphone, the preamp and the mastering chain a recording came through, so clean studio stems do not
    share one tell-tale spectrum."""
    n_fft, hop = 2048, 512
    window = torch.hann_window(n_fft)
    spec = torch.stft(x, n_fft, hop, window=window, return_complex=True)
    freqs = torch.fft.rfftfreq(n_fft, 1 / sample_rate).clamp(min=20.0)
    tilt = float(torch.rand((), generator=g)) * 12 - 6
    gain_db = (tilt * torch.log2(freqs / 1000.0)).clamp(-12, 12)
    centre = 200.0 * (30.0 ** float(torch.rand((), generator=g)))  # 200 Hz .. 6 kHz, log-uniform
    peak = float(torch.rand((), generator=g)) * 12 - 6
    gain_db = gain_db + peak * torch.exp(-((torch.log2(freqs / centre)) ** 2) / (2 * 0.5**2))
    out = torch.istft(spec * (10 ** (gain_db / 20))[:, None], n_fft, hop, window=window, length=x.shape[-1])
    return out, {"tilt_db_per_oct": tilt, "peak_hz": centre, "peak_db": peak}


def synthetic_room(x: torch.Tensor, sample_rate: int, g: torch.Generator) -> tuple[torch.Tensor, dict]:
    """A per-band room (highs decay faster), a pre-delay and a wet mix drawn at random: so a dry stem is also
    heard in rooms, and a discriminator cannot learn that 'dry means sung' and 'roomy means spoken'."""
    from .effects import apply_room

    base = 0.2 + 1.8 * float(torch.rand((), generator=g))
    decays = [base, base * 0.9, base * 0.7, base * 0.45]
    room = {
        "decays": decays,
        "pre_delay": 0.005 + 0.025 * float(torch.rand((), generator=g)),
        "wet": 0.1 + 0.35 * float(torch.rand((), generator=g)),
    }
    return apply_room(x, room, sample_rate), {"t60": base, "wet": room["wet"]}


def augment(
    dry: torch.Tensor,
    sample_rate: int,
    instrumental: torch.Tensor | None = None,
    second_singer: torch.Tensor | None = None,
    seed: int = 0,
    bpm: float = 120.0,
) -> tuple[torch.Tensor, dict]:
    """
    The distorted *input* for a dry target: a random subset of room, tempo echo, muffle, autotune-style
    retune, instrumental louder than the voice, and a second singer (duet). Returns the input and the record
    of what was applied (the model is told the conditions as tokens, so it learns to listen through them).
    """
    g = torch.Generator().manual_seed(seed)
    draw = lambda: float(torch.rand((), generator=g))  # noqa: E731
    x = dry.clone()
    applied = {}
    if draw() < 0.5:  # a per-band room, not one broadband tail
        x, room = synthetic_room(x, sample_rate, g)
        applied["room_t60"] = room["t60"]
    if draw() < 0.4:  # the chain the recording came through
        x, eq = random_eq(x, sample_rate, g)
        applied["eq_tilt_db_per_oct"] = eq["tilt_db_per_oct"]
    if draw() < 0.25:
        x = echo(x, sample_rate, delay_seconds=60.0 / bpm * (0.5 if draw() < 0.5 else 0.75), feedback=0.3, mix=0.25)
        applied["echo"] = True
    if draw() < 0.2:
        cutoff = 800 + 2200 * draw()
        x = muffle(x, sample_rate, cutoff=cutoff, amount=0.7 + 0.3 * draw())
        applied["muffle_hz"] = cutoff
    if draw() < 0.15:
        applied["retune"] = True  # the F0 stream is retuned in the feature pipeline; the waveform is left as is
    if instrumental is not None and draw() < 0.6:
        ratio = 0.5 + 2.5 * draw()  # instrumental up to 2.5x louder than the voice
        inst = instrumental[: x.shape[-1]]
        if inst.shape[-1] < x.shape[-1]:
            inst = F.pad(inst, (0, x.shape[-1] - inst.shape[-1]))
        x = x + ratio * inst * (x.pow(2).mean().sqrt() / (inst.pow(2).mean().sqrt() + 1e-9))
        applied["instrumental_ratio"] = ratio
    if second_singer is not None and draw() < 0.3:
        other = second_singer[: x.shape[-1]]
        if other.shape[-1] < x.shape[-1]:
            other = F.pad(other, (0, x.shape[-1] - other.shape[-1]))
        x = x + (0.6 + 0.6 * draw()) * other
        applied["duet"] = True
    if draw() < 0.2:
        x = lowpass(x, 4000 + 8000 * draw(), sample_rate)
        applied["bandlimited"] = True
    if draw() < 0.2:  # a low-bitrate rip: band limit plus the holes a perceptual codec punches
        depth = 30 + 20 * draw()
        x = codec_hole_augment(x, sample_rate, depth_db=depth, seed=int(draw() * 1e6))
        applied["codec_holes_db"] = depth
    if draw() < 0.25:  # a noise floor (phone, room tone, tape)
        level_db = -45 + 20 * draw()
        noise = torch.randn(x.shape[-1], generator=g)
        noise = lowpass(noise, 6000.0, sample_rate)
        x = x + noise / (noise.pow(2).mean().sqrt() + 1e-9) * x.pow(2).mean().sqrt() * 10 ** (level_db / 20)
        applied["noise_floor_db"] = level_db
    if instrumental is not None and draw() < 0.2:  # separator residue: anti-phase, low-passed instrumental
        inst = instrumental[: x.shape[-1]]
        if inst.shape[-1] < x.shape[-1]:
            inst = F.pad(inst, (0, x.shape[-1] - inst.shape[-1]))
        x = x - 0.1 * lowpass(inst, 2000.0, sample_rate) * (
            x.pow(2).mean().sqrt() / (inst.pow(2).mean().sqrt() + 1e-9)
        )
        applied["phase_residue"] = True
    peak = x.abs().max()
    return (x / peak * 0.95 if peak > 0.95 else x), applied


def augment_batch(
    waves: torch.Tensor,
    sample_rate: int,
    prob: float = 1.0,
    generator: torch.Generator | None = None,
    max_points: int = 1 << 26,
    return_chosen: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """
    :func:`augment` for a whole batch on the batch's own device: ``waves (B, N)`` -> the same shape. Each clip
    is changed with probability ``prob`` by a random subset of a room (a decaying noise tail under the direct
    sound), a tempo echo, the EQ of a recording chain (a tilt and one peaking band), a muffle, a band limit, the
    leftovers of a backing track (:func:`music_bleed`), the holes of a low-bitrate codec and a noise floor, then
    brought under 0.95 full scale. The room, the echo and
    the three filters are one multiplication in the frequency domain, so a card does a thousand clips in the
    time one CPU core does one. The small per-clip choices come from ``generator`` (on the CPU, so a seed
    repeats them); the noise itself is drawn on the device. No gradient flows through it. With
    ``return_chosen`` the result is ``(waves, chosen (B,) bool)``: which clips were changed.

    The training stages call this on the GPU: with 24 CPU cores and :func:`augment` at 16 to 39 ms a clip, the
    batch workers could build about 1,000 to 1,700 clips a second, and a large card waited for them.
    """
    with torch.no_grad():
        waves = waves.float()
        b, n = waves.shape
        device = waves.device
        if b == 0 or prob <= 0:
            return (waves, torch.zeros(b, dtype=torch.bool, device=device)) if return_chosen else waves
        draw = torch.rand(b, 24, generator=generator).to(device)  # every per-clip choice, one row a clip
        chosen = draw[:, 0] < prob
        room = chosen & (draw[:, 1] < 0.5)
        echo = chosen & (draw[:, 2] < 0.25)
        eq = chosen & (draw[:, 3] < 0.4)
        muffle = chosen & (draw[:, 4] < 0.2)
        band = chosen & (draw[:, 5] < 0.2)
        holes = chosen & (draw[:, 6] < 0.2)
        floor = chosen & (draw[:, 7] < 0.25)
        tail = int(1.0 * sample_rate)  # the room and the echoes are kept for one second
        size = 1 << (n + tail - 1).bit_length()
        freqs = torch.fft.rfftfreq(size, 1 / sample_rate).to(device).clamp(min=20.0)
        t = torch.arange(tail, device=device) / sample_rate
        out = waves.clone()
        step = max(1, max_points // size)  # rows at a time: the transforms stay under max_points numbers
        for a in range(0, b, step):
            rows = slice(a, a + step)
            d = draw[rows]
            k = d.shape[0]
            # the impulse response: the direct sound, a room tail, the echoes
            ir = torch.zeros(k, tail, device=device)
            ir[:, 0] = 1.0
            t60 = 0.2 + 1.0 * d[:, 8]
            decay = torch.exp(-6.908 * t[None] / t60[:, None])
            noise = torch.randn(k, tail, device=device) * decay
            noise[:, : int(0.004 * sample_rate)] = 0.0  # the first reflections come after the direct sound
            direct_db = 15.0 * d[:, 9]  # the direct sound 0 to 15 dB over the whole tail
            level = noise.pow(2).sum(-1, keepdim=True).sqrt().clamp(min=1e-9)
            noise = noise / level * 10 ** (-direct_db[:, None] / 20)
            ir = ir + noise * room[rows][:, None]
            delay = 0.25 + 0.125 * (d[:, 10] >= 0.5).float()
            for repeat in (1, 2):  # 120 bpm: an eighth or a dotted eighth, feedback 0.3, mix 0.25
                at = (delay * repeat * sample_rate).long().clamp(max=tail - 1)
                ir[torch.arange(k, device=device), at] += 0.25 * 0.3 ** (repeat - 1) * echo[rows].float()
            # the frequency response: tilt and one band, a muffle, a band limit
            octaves = torch.log2(freqs / 1000.0)[None]
            tilt = (d[:, 11] * 12.0 - 6.0)[:, None] * octaves.clamp(-3.0, 3.0)
            centre = 200.0 * (8000.0 / 200.0) ** d[:, 12]
            width = torch.log2(freqs[None] / centre[:, None]) / 0.5
            peak = (d[:, 13] * 12.0 - 6.0)[:, None] * torch.exp(-0.5 * width**2)
            gain = 10 ** ((tilt + peak) * eq[rows][:, None] / 20)
            cutoff = 800.0 + 2200.0 * d[:, 14]
            amount = (0.7 + 0.3 * d[:, 15]) * muffle[rows]
            gain = gain * (1.0 - amount[:, None] * (1.0 - 1.0 / (1.0 + (freqs[None] / cutoff[:, None]) ** 4).sqrt()))
            limit = 4000.0 + 8000.0 * d[:, 16]
            limited = 1.0 / (1.0 + (freqs[None] / limit[:, None]) ** 12).sqrt()
            gain = gain * torch.where(band[rows][:, None], limited, torch.ones_like(limited))
            spectrum = torch.fft.rfft(waves[rows], size) * torch.fft.rfft(ir, size) * gain
            out[rows] = torch.fft.irfft(spectrum, size)[:, :n]
        bleed = chosen & (draw[:, 19] < 0.25)
        if bool(bleed.any()):  # the leftovers of a backing track under the voice
            for part in bleed.nonzero().flatten().split(max(1, max_points // (16 * n))):
                out[part] = out[part] + music_bleed(out[part], sample_rate, draw[part, 20:24])
        if bool(holes.any()):
            picked = holes.nonzero().flatten()
            n_fft, hop = 2048, 512
            window = torch.hann_window(n_fft, device=device)
            for part in picked.split(max(1, max_points // (4 * n))):
                spec = torch.stft(out[part], n_fft, hop, window=window, return_complex=True)  # (k, bins, frames)
                level = 20 * torch.log10(spec.abs() + 1e-7)
                depth = (30.0 + 20.0 * draw[part, 17])[:, None, None]
                bins = torch.fft.rfftfreq(n_fft, 1 / sample_rate).to(device)[None, :, None]
                gone = ((level < level.max(1, keepdim=True).values - depth) & (bins > 4000.0)) | (bins > 16000.0)
                out[part] = torch.istft(spec.masked_fill(gone, 0.0), n_fft, hop, window=window, length=n)
        if bool(floor.any()):
            hiss = torch.randn(b, n, device=device)
            hiss = torch.nn.functional.avg_pool1d(hiss[:, None], 3, 1, 1)[:, 0]  # a duller hiss than white noise
            level = 10 ** ((-45.0 + 20.0 * draw[:, 18]) / 20)
            scale = out.pow(2).mean(-1).sqrt() / hiss.pow(2).mean(-1).sqrt().clamp(min=1e-9) * level
            out = out + hiss * (scale * floor)[:, None]
        peak_level = out.abs().amax(-1, keepdim=True)
        out = torch.where(peak_level > 0.95, out / peak_level.clamp(min=1e-9) * 0.95, out)
        out = torch.where(chosen[:, None], out, waves)
        return (out, chosen) if return_chosen else out


def resample_to(waves: torch.Tensor, length: int) -> torch.Tensor:
    """``waves (B, N)`` at ``length`` samples by cutting or zero-filling the spectrum: band-limited and exact,
    where a linear interpolation dulls the top octave and folds images back. Good enough to be a target."""
    n = waves.shape[-1]
    if length == n:
        return waves
    spectrum = torch.fft.rfft(waves.float(), dim=-1)
    bins = length // 2 + 1
    if bins <= spectrum.shape[-1]:
        spectrum = spectrum[..., :bins]
    else:
        fill = spectrum.new_zeros(*spectrum.shape[:-1], bins - spectrum.shape[-1])
        spectrum = torch.cat([spectrum, fill], dim=-1)
    return torch.fft.irfft(spectrum, n=length, dim=-1) * (length / n)


def shift_timbre(waves: torch.Tensor, factor: float) -> torch.Tensor:
    """``waves (B, N)`` played ``factor`` times faster (about ``N / factor`` samples): the pitch and the formants
    move together, so the result is the same words from another, smaller or larger, singer. Training uses it
    two ways. On what the model hears (never on its target) it hides the input's voice, so the voice has to come
    from the reference (:func:`align_frames` brings the frames back onto the target's time line). On the target,
    the reference and the pitch track together (:func:`shift_pitch_track`) it makes a new singer in a higher or
    lower register out of a real one, as speaker recognition does with speed perturbation."""
    if abs(factor - 1.0) < 1e-6:
        return waves
    length = max(64, round(waves.shape[-1] / factor / 64) * 64)  # a round length keeps the transform fast
    return resample_to(waves, length)


def shift_pitch_track(f0: torch.Tensor, factor: float) -> torch.Tensor:
    """The pitch track ``(B, T)`` of a clip played ``factor`` times faster: ``T / factor`` frames, each frame's
    pitch ``factor`` times higher, unvoiced frames (0) still unvoiced."""
    t = f0.shape[-1]
    n = max(1, round(t / factor))
    index = (torch.arange(n, device=f0.device) * factor).round().long().clamp(max=t - 1)
    return f0[..., index] * factor


def fit_length(x: torch.Tensor, length: int) -> torch.Tensor:
    """``x (..., N)`` cut or zero-padded at its end to ``length``."""
    if x.shape[-1] >= length:
        return x[..., :length]
    return F.pad(x, (0, length - x.shape[-1]))


def music_bleed(voice: torch.Tensor, sample_rate: int, draw: torch.Tensor) -> torch.Tensor:
    """What a separator leaves under a vocal, made from nothing: ``voice (B, N)`` -> a residue ``(B, N)`` to add
    to it. A chord of three notes with their harmonics under slow swells, and noise hits on a beat, dulled as
    separator residue is, 8 to 22 dB under the voice. ``draw (B, 4)`` in 0..1 picks the root, the tempo, the
    level and major or minor. No music is needed to teach the model to sing through leftovers of music."""
    b, n = voice.shape
    device = voice.device
    t = torch.arange(n, device=device) / sample_rate
    root = 55.0 * 2.0 ** (3.0 * draw[:, 0])
    third = torch.where(draw[:, 3] < 0.5, 4.0, 3.0).to(root.dtype)
    notes = root[:, None] * 2.0 ** (torch.stack([torch.zeros_like(third), third, torch.full_like(third, 7.0)], 1) / 12)
    partials = (notes[:, :, None] * torch.arange(1, 4, device=device)).reshape(b, 9)  # (B, 9) in Hz
    weight = (1.0 / torch.arange(1, 4, device=device)).repeat(3)
    phase = 2 * math.pi * torch.rand(b, 9, 1, device=device)
    swell = 0.5 + 0.5 * torch.sin(2 * math.pi * (0.3 + 1.7 * torch.rand(b, 9, 1, device=device)) * t + phase)
    tonal = (weight[None, :, None] * swell * torch.sin(2 * math.pi * partials[:, :, None] * t + phase)).sum(1)
    beat = 60.0 / (80.0 + 80.0 * draw[:, 1])
    hit = torch.exp(-torch.remainder(t[None], beat[:, None]) / 0.06)
    drums = F.avg_pool1d((torch.randn(b, n, device=device) * hit)[:, None], 9, 1, 4)[:, 0]
    level = lambda x: x / x.pow(2).mean(-1, keepdim=True).sqrt().clamp(min=1e-9)  # noqa: E731
    residue = F.avg_pool1d((0.7 * level(tonal) + 0.5 * level(drums))[:, None], 5, 1, 2)[:, 0]
    loud = voice.pow(2).mean(-1, keepdim=True).sqrt() * 10 ** ((-22.0 + 14.0 * draw[:, 2:3]) / 20)
    return level(residue) * loud


def align_frames(frames: torch.Tensor, length: int, factor: float) -> torch.Tensor:
    """Frames ``(B, T', ...)`` of a clip played ``factor`` times faster, picked back onto ``length`` frames of
    the original time line: frame ``j`` of the original is frame ``j / factor`` of the faster clip."""
    index = (torch.arange(length, device=frames.device) / factor).round().long().clamp(max=frames.shape[1] - 1)
    return frames[:, index]


def codec_hole_augment(x: torch.Tensor, sample_rate: int, depth_db: float = 36.0, seed: int = 0) -> torch.Tensor:
    """Zero the time-frequency bins above 4 kHz that sit ``depth_db`` under their frame's peak, and cut above
    16 kHz: what an MP3 at 128 kbps leaves of a vocal."""
    n_fft, hop = 2048, 512
    window = torch.hann_window(n_fft)
    spec = torch.stft(x, n_fft, hop, window=window, return_complex=True)
    db = 20 * torch.log10(spec.abs() + 1e-7)
    freqs = torch.fft.rfftfreq(n_fft, 1 / sample_rate)
    peak = db.max(0, keepdim=True).values
    holes = (db < peak - depth_db) & (freqs >= 4000)[:, None]
    spec = spec.masked_fill(holes, 0)
    spec = spec.masked_fill((freqs >= 16000)[:, None], 0)
    return torch.istft(spec, n_fft, hop, window=window, length=x.shape[-1])


def retune_f0_for_training(f0_hz: torch.Tensor, tonic: int, mode: str, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    speed = 0.6 + 0.4 * float(torch.rand((), generator=g))
    return retune(f0_hz, tonic, mode, speed=speed)


# -------------------------------------------------------------------------------------- adversary --
class GradientReversal(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, scale):
        ctx.scale = scale
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.scale * grad, None


def confusion_loss(
    head: nn.Module, features: torch.Tensor, labels: torch.Tensor, scale: float, keep: torch.Tensor | None = None
) -> torch.Tensor:
    """An adversary that cannot run away. The head learns to name ``labels`` from the features, detached: it
    cannot move them. The features learn to leave the head with nothing to go on: each row's guess, read through
    the head's weights held still, is pulled towards the guess averaged over the batch (the KL divergence, 0 once
    every row gets the same guess, whatever it is). At 0 the features have nothing more to gain, so the pull
    stops there. ``keep`` (one flag a row) leaves out the rows whose label says nothing, such as an accent that is
    not known.

    Until 2.9.2 the features went through a gradient-reversal layer to make the head's cross-entropy as large as
    they could. A cross-entropy has no top: in the B300 run of 2.9.2 the trunk had pushed the singer head's from 3
    to 24 by step 7,400 and past 400 later (a head sure of the wrong singer every time), and each score of the
    model on held-out singers after step 7,645 was worse than that one."""
    weight = (
        torch.ones(labels.shape[0], device=features.device)
        if keep is None
        else keep.to(device=features.device, dtype=torch.float32)
    )
    count = weight.sum().clamp(min=1.0)
    learn = F.cross_entropy(head(features.detach()).float(), labels, reduction="none")
    held = {name: p.detach() for name, p in head.named_parameters()}
    guess = torch.func.functional_call(head, held, (features,)).float().log_softmax(-1)
    with torch.no_grad():  # the batch's guess: where every row is sent, so the head learns nothing from any one
        shared = (guess.exp() * weight[:, None]).sum(0) / count
    spread = (shared * (shared.clamp(min=1e-12).log() - guess)).sum(-1)
    return ((learn + scale * spread) * weight).sum() / count


class AccentAdversary(nn.Module):
    """A classifier over accents on the content stream, and the content trained to leave it guessing
    (:func:`confusion_loss`; through a gradient-reversal layer until 2.9.2)."""

    def __init__(self, dim: int, num_accents: int = len(ACCENTS), scale: float = 0.1) -> None:
        super().__init__()
        self.scale = scale
        self.head = nn.Sequential(nn.Linear(dim, dim // 2), nn.GELU(), nn.Linear(dim // 2, num_accents))

    def forward(self, content: torch.Tensor, accent_ids: torch.Tensor) -> torch.Tensor:
        # a clip whose accent is not known says nothing about accents: until 2.9.2 the head learned "unknown" from
        # nearly every clip, and the content was pushed against that
        known = accent_ids != ACCENTS.index("unknown")
        return confusion_loss(self.head, content.mean(dim=1), accent_ids, self.scale, known)


def accent_adversarial_loss(
    adversary: AccentAdversary, content: torch.Tensor, accent_ids: torch.Tensor
) -> torch.Tensor:
    return adversary(content, accent_ids)
