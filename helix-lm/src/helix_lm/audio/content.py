# Copyright 2026 Nathan. Licensed under the Apache License, Version 2.0.
"""
What is being said or sung, apart from who says it: a pretrained speech model's features, cut into units.

The codec trained in this package teaches its first codebook the words with whatever the run's own hours and
data allow. This module takes the words from a model that already knows them: HuBERT base (Hsu et al. 2021;
Meta, Apache-2.0), trained on 960 hours of read speech to predict hidden units of masked audio. The output of
its ninth layer is the one voice conversion systems read the content from (soft-VC, so-vits-svc), and a k-means
over those features gives discrete **units**: a few thousand numbered sounds that mostly forget the voice.

Three parts:

* :class:`ContentEncoder` is HuBERT base written out for inference, with the parameter names of the released
  file, so its weights load by name and nothing of ``transformers`` or ``torchaudio`` is needed. Only the
  layers that are read are built (nine of the twelve). ``tests`` compare it with the reference implementation.
* :func:`fit_units` and :func:`nearest_units`: the k-means and the assignment, in full precision (in bf16 the
  distances to two thousand centres differ by less than bf16 can tell apart).
* :class:`FrameReader`: a small network that reads the units and the pitch back from frames. Training puts it
  on the frames a step would produce and asks that they read as the right words at the right pitch; the
  converter uses it to judge its tries. It is trained beside the singing model, on real frames only.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

HUBERT_REPO = "facebook/hubert-base-ls960"
HUBERT_REVISION = "dba3bb02fda4248b6e082697eee756de8fe8aa8a"
HUBERT_FILE = "pytorch_model.bin"


@dataclass
class ContentConfig:
    conv_dim: int = 512
    conv_kernels: tuple[int, ...] = (10, 3, 3, 3, 3, 2, 2)
    conv_strides: tuple[int, ...] = (5, 2, 2, 2, 2, 2, 2)
    hidden: int = 768
    heads: int = 12
    mlp: int = 3072
    layers: int = 9  # the layers that are built and run: the features are read after the last of them
    pos_kernel: int = 128
    pos_groups: int = 16
    sample_rate: int = 16000

    @property
    def hop(self) -> int:
        hop = 1
        for stride in self.conv_strides:
            hop *= stride
        return hop

    @property
    def receptive(self) -> int:
        """Samples one output frame is computed from."""
        size = 1
        for kernel, stride in zip(reversed(self.conv_kernels), reversed(self.conv_strides), strict=True):
            size = (size - 1) * stride + kernel
        return size

    def frames(self, samples: int) -> int:
        """Output frames for ``samples`` of input."""
        for kernel, stride in zip(self.conv_kernels, self.conv_strides, strict=True):
            samples = (samples - kernel) // stride + 1
        return max(samples, 0)


class _ConvLayer(nn.Module):
    def __init__(self, inputs: int, outputs: int, kernel: int, stride: int, norm: bool) -> None:
        super().__init__()
        self.conv = nn.Conv1d(inputs, outputs, kernel, stride, bias=False)
        if norm:  # only the first layer: one group a channel, so the level of the input does not matter
            self.layer_norm = nn.GroupNorm(outputs, outputs)
        self.norm = norm

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        if self.norm:
            x = self.layer_norm(x)
        return F.gelu(x)


class _FeatureExtractor(nn.Module):
    def __init__(self, c: ContentConfig) -> None:
        super().__init__()
        self.conv_layers = nn.ModuleList(
            _ConvLayer(1 if i == 0 else c.conv_dim, c.conv_dim, kernel, stride, norm=i == 0)
            for i, (kernel, stride) in enumerate(zip(c.conv_kernels, c.conv_strides, strict=True))
        )

    def forward(self, wave: torch.Tensor) -> torch.Tensor:
        x = wave[:, None]
        for layer in self.conv_layers:
            x = layer(x)
        return x.transpose(1, 2)


class _FeatureProjection(nn.Module):
    def __init__(self, c: ContentConfig) -> None:
        super().__init__()
        self.layer_norm = nn.LayerNorm(c.conv_dim)
        self.projection = nn.Linear(c.conv_dim, c.hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.projection(self.layer_norm(x))


class _PositionalConv(nn.Module):
    def __init__(self, c: ContentConfig) -> None:
        super().__init__()
        self.conv = nn.Conv1d(c.hidden, c.hidden, c.pos_kernel, padding=c.pos_kernel // 2, groups=c.pos_groups)
        self.trim = 1 if c.pos_kernel % 2 == 0 else 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv(x.transpose(1, 2))
        if self.trim:
            y = y[..., : -self.trim]
        return F.gelu(y).transpose(1, 2)


class _Attention(nn.Module):
    def __init__(self, c: ContentConfig) -> None:
        super().__init__()
        self.heads = c.heads
        self.k_proj = nn.Linear(c.hidden, c.hidden)
        self.v_proj = nn.Linear(c.hidden, c.hidden)
        self.q_proj = nn.Linear(c.hidden, c.hidden)
        self.out_proj = nn.Linear(c.hidden, c.hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        split = lambda y: y.view(b, t, self.heads, d // self.heads).transpose(1, 2)  # noqa: E731
        out = F.scaled_dot_product_attention(split(self.q_proj(x)), split(self.k_proj(x)), split(self.v_proj(x)))
        return self.out_proj(out.transpose(1, 2).reshape(b, t, d))


class _FeedForward(nn.Module):
    def __init__(self, c: ContentConfig) -> None:
        super().__init__()
        self.intermediate_dense = nn.Linear(c.hidden, c.mlp)
        self.output_dense = nn.Linear(c.mlp, c.hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.output_dense(F.gelu(self.intermediate_dense(x)))


class _Layer(nn.Module):
    def __init__(self, c: ContentConfig) -> None:
        super().__init__()
        self.attention = _Attention(c)
        self.layer_norm = nn.LayerNorm(c.hidden)
        self.feed_forward = _FeedForward(c)
        self.final_layer_norm = nn.LayerNorm(c.hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.layer_norm(x + self.attention(x))
        return self.final_layer_norm(x + self.feed_forward(x))


class _Encoder(nn.Module):
    def __init__(self, c: ContentConfig) -> None:
        super().__init__()
        self.pos_conv_embed = _PositionalConv(c)
        self.layer_norm = nn.LayerNorm(c.hidden)
        self.layers = nn.ModuleList(_Layer(c) for _ in range(c.layers))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.layer_norm(x + self.pos_conv_embed(x))
        for layer in self.layers:
            x = layer(x)
        return x


class ContentEncoder(nn.Module):
    """HuBERT base up to its ``config.layers``-th layer: ``(B, N)`` waveforms at 16 kHz -> ``(B, T, hidden)``
    features at 50 a second. Inference only: no masking, no dropout, no layer drop."""

    def __init__(self, config: ContentConfig | None = None) -> None:
        super().__init__()
        self.config = c = config or ContentConfig()
        self.feature_extractor = _FeatureExtractor(c)
        self.feature_projection = _FeatureProjection(c)
        self.encoder = _Encoder(c)

    def forward(self, wave: torch.Tensor) -> torch.Tensor:
        return self.encoder(self.feature_projection(self.feature_extractor(wave)))

    @torch.no_grad()
    def features(self, wave: torch.Tensor, chunk: int = 0) -> torch.Tensor:
        """Features of ``(B, N)`` waveforms at 16 kHz, each brought to zero mean and unit variance first, as the
        model's own preprocessing does. In bf16 on a GPU, returned in full precision. ``chunk`` clips at a time
        when it is set (a large batch through twelve seconds of audio is a lot of memory at once)."""
        device = wave.device
        wave = wave.float()
        wave = (wave - wave.mean(-1, keepdim=True)) / wave.std(-1, keepdim=True).clamp(min=1e-5)
        if wave.shape[-1] < self.config.receptive:
            wave = F.pad(wave, (0, self.config.receptive - wave.shape[-1]))
        parts = []
        for part in wave.split(chunk if chunk > 0 else max(1, wave.shape[0])):
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                parts.append(self(part).float())
        return torch.cat(parts)


def fold_position_weight(state: dict) -> dict:
    """The released file keeps the positional convolution's weight as a direction and a length per kernel tap
    (weight norm). Multiplied out here: the same weight, one tensor, nothing to recompute at each call."""
    out = dict(state)
    g = out.pop("encoder.pos_conv_embed.conv.weight_g", None)
    v = out.pop("encoder.pos_conv_embed.conv.weight_v", None)
    if g is None:  # newer files name the two halves differently
        g = out.pop("encoder.pos_conv_embed.conv.parametrizations.weight.original0", None)
        v = out.pop("encoder.pos_conv_embed.conv.parametrizations.weight.original1", None)
    if g is not None and v is not None:
        out["encoder.pos_conv_embed.conv.weight"] = g * v / v.norm(dim=(0, 1), keepdim=True).clamp(min=1e-12)
    return out


def load_hubert(device=None, layers: int = 9, repo: str = HUBERT_REPO, revision: str = HUBERT_REVISION):
    """The released HuBERT base as a :class:`ContentEncoder`, frozen: downloaded once into the Hub cache, loaded
    by name and checked to be whole (a missing or unexpected weight is an error, not a silent random layer)."""
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(repo, HUBERT_FILE, revision=revision)
    state = torch.load(path, map_location="cpu", weights_only=True)
    state = {k.removeprefix("hubert."): v for k, v in state.items()}
    model = ContentEncoder(ContentConfig(layers=layers))
    wanted = set(model.state_dict())
    folded = fold_position_weight(state)
    model.load_state_dict({k: v for k, v in folded.items() if k in wanted}, strict=True)
    model.eval().requires_grad_(False)
    return model.to(device) if device is not None else model


# ------------------------------------------------------------------------------------------- units --
@torch.no_grad()
@contextlib.contextmanager
def full_float32():
    """Products of float32 tensors in float32 itself, whatever the program set: a GPU run switches every float32
    product to TF32 (ten bits of mantissa), which moved a few frames in a hundred to another unit than the same
    sound gets on a CPU, or in a conversion that never turned TF32 on."""
    tf32, precision = torch.backends.cuda.matmul.allow_tf32, torch.get_float32_matmul_precision()
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf32
        torch.set_float32_matmul_precision(precision)


def nearest_units(features: torch.Tensor, centres: torch.Tensor, chunk: int = 32768) -> torch.Tensor:
    """The number of the nearest centre for each feature vector: ``(..., D)`` -> ``(...)``, in full precision
    and ``chunk`` vectors at a time, so two thousand centres against a whole batch never make one huge table."""
    with torch.autocast(features.device.type, enabled=False), full_float32():
        flat = features.reshape(-1, features.shape[-1]).float()
        centres = centres.float()
        norms = centres.pow(2).sum(-1)
        out = torch.empty(flat.shape[0], dtype=torch.long, device=flat.device)
        for start in range(0, flat.shape[0], chunk):
            part = flat[start : start + chunk]
            out[start : start + chunk] = (norms - 2 * part @ centres.T).argmin(-1)
    return out.reshape(features.shape[:-1])


@torch.no_grad()
def spread_start(features: torch.Tensor, count: int, g: torch.Generator, pool: int = 64) -> torch.Tensor:
    """Where the k-means starts: ``count`` of the vectors, each drawn with a chance that grows with the square
    of its distance to the ones already drawn (k-means++, Arthur and Vassilvitskii 2007), from a sample of at
    most ``pool`` vectors a centre. Centres drawn evenly at random often put two in one group of sounds and
    none in another, and the passes that follow cannot undo that: one group stays split, two stay merged."""
    n = features.shape[0]
    if n > pool * count:
        features = features[torch.randperm(n, generator=g)[: pool * count].to(features.device)]
        n = features.shape[0]
    chosen = torch.empty(count, dtype=torch.long, device=features.device)
    chosen[0] = int(torch.randint(0, n, (), generator=g))
    nearest = (features - features[chosen[0]]).pow(2).sum(-1)
    for i in range(1, count):
        total = float(nearest.sum())
        if total <= 0:  # every vector left is already a centre: any will do
            chosen[i:] = torch.randint(0, n, (count - i,), generator=g).to(features.device)
            break
        at = float(torch.rand((), generator=g)) * total
        chosen[i] = int(torch.searchsorted(nearest.cumsum(0), at).clamp(max=n - 1))
        nearest = torch.minimum(nearest, (features - features[chosen[i]]).pow(2).sum(-1))
    return features[chosen].clone()


@torch.no_grad()
def fit_units(
    features: torch.Tensor, count: int, iterations: int = 40, seed: int = 0, log=None
) -> tuple[torch.Tensor, dict]:
    """K-means over feature vectors ``(n, D)``: ``count`` centres and a report (the mean squared distance at the
    end, the share of centres in use, how evenly they are used). The start is spread out (:func:`spread_start`);
    a centre that loses all its points is put on a point far from its own centre, so none stays dead.
    Deterministic for a given ``seed``."""
    features = features.float()
    n = features.shape[0]
    count = max(1, min(count, n))
    g = torch.Generator().manual_seed(seed)
    centres = spread_start(features, count, g)
    last = float("inf")
    for iteration in range(iterations):
        codes = nearest_units(features, centres)
        counts = torch.bincount(codes, minlength=count).float()
        sums = torch.zeros_like(centres).index_add_(0, codes, features)
        filled = counts > 0
        centres[filled] = sums[filled] / counts[filled, None]
        error = features - centres[codes]
        distance = error.pow(2).sum(-1)
        empty = int((~filled).sum())
        if empty:
            far = distance.topk(min(empty, n)).indices
            centres[(~filled).nonzero()[: far.numel(), 0]] = features[far]
        now = float(distance.mean())
        if log is not None and (iteration % 10 == 0 or iteration == iterations - 1):
            log(f"units: pass {iteration + 1} of {iterations}, distance {now:.4f}, {empty} empty")
        if empty == 0 and last - now < 1e-5 * max(now, 1e-12):
            break
        last = now
    codes = nearest_units(features, centres)
    share = torch.bincount(codes, minlength=count).float() / n
    used = share[share > 0]
    report = {
        "units": count,
        "vectors": n,
        "distance": float((features - centres[codes]).pow(2).sum(-1).mean()),
        "used": float((share > 0).float().mean()),
        "perplexity": float(torch.exp(-(used * used.log()).sum())),
    }
    return centres, report


# ------------------------------------------------------------------------------------------ reader --
class _ReaderBlock(nn.Module):
    def __init__(self, dim: int, kernel: int, dilation: int) -> None:
        super().__init__()
        self.conv = nn.Conv1d(dim, dim, kernel, padding=dilation * (kernel // 2), dilation=dilation, groups=dim)
        self.norm = nn.LayerNorm(dim)
        self.wide = nn.Linear(dim, 2 * dim)
        self.narrow = nn.Linear(2 * dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, T, dim)
        y = self.conv(x.transpose(1, 2)).transpose(1, 2)
        return x + self.narrow(F.gelu(self.wide(self.norm(y))))


class FrameReader(nn.Module):
    """Frames ``(B, T, frame_dim)`` -> ``(content logits (B, T, units), pitch logits (B, T, pitch_out))``: which
    unit each frame sounds like and at what pitch, read from about 0.9 s around it. Small on purpose: it has to
    judge frames, not to model them, and its gradient goes back into the frames it is shown."""

    def __init__(
        self,
        frame_dim: int,
        units: int,
        pitch_out: int,
        dim: int = 384,
        kernel: int = 7,
        dilations: tuple[int, ...] = (1, 2, 4, 1, 2, 4),
    ) -> None:
        super().__init__()
        self.inputs = nn.Linear(frame_dim, dim)
        self.blocks = nn.ModuleList(_ReaderBlock(dim, kernel, d) for d in dilations)
        self.norm = nn.LayerNorm(dim)
        self.content = nn.Linear(dim, units)
        self.pitch = nn.Linear(dim, pitch_out)

    def forward(self, frames: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.inputs(frames)
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        return self.content(x), self.pitch(x)


__all__ = [
    "HUBERT_REPO",
    "HUBERT_REVISION",
    "ContentConfig",
    "ContentEncoder",
    "FrameReader",
    "fit_units",
    "fold_position_weight",
    "load_hubert",
    "nearest_units",
    "spread_start",
]
