# Copyright 2026 Nathan. Licensed under the Apache License, Version 2.0.
"""
Command line entry point.

    helix info | demo | bench | recall          the architecture, on a laptop
    helix size                                  the ladder of named sizes and their parameter counts
    helix kernels                               which fused kernels this installation can use
    helix tokenizer train|sample                the CorxLabs tokenizer
    helix data verify|sample|prepare|status     the pretraining data
    helix train ...                             pretraining (torchrun for several GPUs)
    helix sft prepare|train ...                 the coding-agent fine-tune
    helix eval ...                              benchmarks and the comparison table
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import torch

from . import __author__, __version__
from .cache import HelixCache
from .config import HelixConfig, describe_sizes
from .model import HelixBraid, HelixForCausalLM, kernels_available

SMALL = {
    "vocab_size": 512,
    "hidden_size": 256,
    "intermediate_size": 512,
    "num_hidden_layers": 4,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 64,
    "block_size": 64,
    "local_blocks": 3,
    "num_window_scales": 2,
    "index_layer_stride": 2,
    "index_topk": 8,
    "num_recurrent_heads": 2,
    "recurrent_head_dim": 64,
    "recurrent_value_head_dim": 64,
}


def _banner() -> str:
    return f"HELIX {__version__} — Hierarchical Episodic Linear IndeX — made by {__author__}"


def cmd_info(args: argparse.Namespace) -> None:
    config = HelixConfig(**SMALL)
    model = HelixForCausalLM(config)
    print(_banner())
    print("\nEvery block braids three sequence mixers over the same residual stream:\n")
    print(
        "  L  local      exact softmax attention over the last "
        f"{config.local_span} tokens, per-head windows {config.local_window_sizes}"
    )
    print(
        f"  R  recurrent  gated delta rule, {config.num_recurrent_heads} heads x "
        f"{config.recurrent_head_dim}x{config.recurrent_value_head_dim} matrix state"
    )
    print(
        f"  I  index      beam descent over a {config.index_branching}-ary landmark tree, "
        f"picks {config.index_topk} blocks of {config.block_size} tokens"
    )
    print(f"\nlayer schedule : {config.layer_types}")
    print(f"parameters     : {model.num_parameters():,}")
    keys_per_query = (config.local_blocks + 1 + config.index_topk) * config.block_size
    print(f"keys per query : {keys_per_query} on an indexed layer — constant, whatever the context length")
    print("\nRun `helix demo` to see it generate, `helix bench` for the scaling numbers, `helix size` for the ladder.")


def cmd_demo(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    config = HelixConfig(**{**SMALL, "vocab_size": args.vocab_size})
    model = HelixForCausalLM(config).eval()
    print(_banner())
    print(
        f"\nrandom-weight model, {model.num_parameters():,} parameters "
        f"(untrained, so the tokens below are noise — this shows the machinery runs)\n"
    )

    prompt = torch.randint(0, config.vocab_size, (1, args.prompt_length))
    started = time.perf_counter()
    generated = model.generate(prompt, max_new_tokens=args.max_new_tokens, temperature=args.temperature)
    elapsed = time.perf_counter() - started
    print(f"prompt         : {prompt.shape[1]} tokens")
    print(f"generated      : {generated.shape[1] - prompt.shape[1]} tokens in {elapsed:.2f}s")
    print(f"first 16 ids   : {generated[0, prompt.shape[1] :][:16].tolist()}")

    # The property that makes HELIX worth using: the fixed-size decode state reproduces the full forward.
    reference = model(generated).logits
    cache = HelixCache(config)
    steps = [
        model(generated[:, i : i + 1], past_key_values=cache, use_cache=True).logits for i in range(generated.shape[1])
    ]
    delta = (torch.cat(steps, dim=1) - reference).abs().max().item()
    print(f"\nstep-by-step decoding vs one-shot forward: max difference {delta:.2e}")
    print(f"decode state after {generated.shape[1]} tokens: {cache.byte_size() / 1024:.1f} KiB")


def _count_pairs(model: HelixForCausalLM, length: int) -> int:
    total = 0
    for module in model.modules():
        if isinstance(module, HelixBraid):
            original = module._blocked_attention

            def counted(query_blocks, keys, *args, _original=original, **kwargs):
                nonlocal total
                batch, heads, blocks, block_size, _ = query_blocks.shape
                total += batch * heads * blocks * block_size * keys.shape[3]
                return _original(query_blocks, keys, *args, **kwargs)

            module._blocked_attention = counted
    with torch.no_grad():
        model(torch.zeros(1, length, dtype=torch.long))
    return total


def _slope(xs: list[int], ys: list[float]) -> float:
    lx, ly = [math.log(v) for v in xs], [math.log(v) for v in ys]
    mx, my = sum(lx) / len(lx), sum(ly) / len(ly)
    return sum((a - mx) * (b - my) for a, b in zip(lx, ly, strict=True)) / sum((a - mx) ** 2 for a in lx)


def cmd_bench(args: argparse.Namespace) -> None:
    torch.manual_seed(0)
    # The reference path counts attention pairs exactly; the fused path does not expose them.
    model = HelixForCausalLM(HelixConfig(**SMALL, attention_backend="sdpa")).eval()
    print(_banner())
    print("\nAttention pairs are exact: the query/key products the forward pass actually forms, counted by")
    print("instrumenting the attention call. Flat per-token means linear in the context length.\n")
    print(f"{'tokens':>8}  {'pairs':>16}  {'per token':>10}  {'seconds':>8}  {'cache MiB':>10}")

    lengths, times = args.lengths, []
    for length in lengths:
        pairs = _count_pairs(model, length)
        ids = torch.zeros(1, length, dtype=torch.long)
        with torch.no_grad():
            model(ids)
            started = time.perf_counter()
            cache = model(ids, use_cache=True).past_key_values
            elapsed = time.perf_counter() - started
        times.append(elapsed)
        print(
            f"{length:>8}  {pairs:>16,}  {pairs / length:>10,.0f}  {elapsed:>8.2f}  "
            f"{cache.byte_size() / 1024**2:>10.1f}",
            flush=True,
        )

    if len(lengths) > 1:
        print(
            f"\nwall clock fits N^{_slope(lengths, times):.2f}   "
            "(full attention is N^2.00 in pairs; this is a reference implementation with no fused kernel)"
        )


def cmd_recall(args: argparse.Namespace) -> None:
    """Train two tiny models on associative recall: with the index strand, and without it."""
    from .recall import run_recall

    print(_banner())
    run_recall(steps=args.steps, seq_len=args.seq_len, pairs=args.pairs, batch_size=args.batch_size, seed=args.seed)


def cmd_anansi(args: argparse.Namespace) -> None:
    """The 2.0 architecture: its sizes, a demo, or the toy task suite against HELIX and the transformer."""
    from .anansi import AnansiConfig, AnansiForCausalLM, describe_anansi_sizes

    print(_banner())
    if args.action == "sizes":
        print(describe_anansi_sizes())
    elif args.action == "demo":
        torch.manual_seed(args.seed)
        config = AnansiConfig.named(args.size, vocab_size=args.vocab_size, loss_chunk_tokens=0, ngram_memory_size=4096)
        model = AnansiForCausalLM(config).eval()
        ids = torch.randint(0, args.vocab_size, (1, 32))
        logits, used = model.think(ids, max_loops=config.max_loops, kl_threshold=args.kl)
        print(f"{args.size}: {model.num_parameters():,} parameters, effective depth {config.effective_depth:.0f}")
        print(f"adaptive depth on a random prompt: {used} of {config.max_loops} passes (kl threshold {args.kl})")
        out = model.generate(ids[:, :8], max_new_tokens=8, temperature=0)
        print(
            f"generated {out.shape[1] - 8} tokens from the cache; "
            f"decoding runs the core {config.loops_for_inference()} times per token"
        )
    else:
        from .tasks import FAMILIES, TASKS, compare, describe_results

        tasks = args.tasks or list(TASKS)
        families = args.families or list(FAMILIES)
        results = compare(tasks, families, steps=args.steps, batch_size=args.batch_size, lr=args.lr, seed=args.seed)
        print()
        print(describe_results(results))
        if args.out:
            Path(args.out).write_text(json.dumps(results, indent=1))
            print(f"written to {args.out}")


def cmd_grow(args: argparse.Namespace) -> None:
    from .growth import grow_export

    out = grow_export(args.source, args.target, args.out, mode=args.mode)
    print(
        f"[grow] {args.source} -> {args.target} ({args.mode}) written to {out}; "
        f"continue with: helix train ... --init-from {out}"
    )


def cmd_audio(args: argparse.Namespace) -> None:
    from .audio.data import describe_audio_sources

    print(_banner())
    if args.action == "sources":
        print(describe_audio_sources(commercial_only=args.commercial))
    else:
        from .audio import AudioCodec, CodecConfig, codec_losses
        from .audio.data import synthetic_voice

        torch.manual_seed(args.seed)
        config = CodecConfig(
            sample_rate=8000, dim=32, channels=8, strides=(2, 4, 5, 8), num_codebooks=4, codebook_size=64, code_dim=4
        )
        codec = AudioCodec(config)
        wave = synthetic_voice(0.4, 8000)[None]
        optimizer = torch.optim.Adam(codec.parameters(), lr=3e-3)
        for step in range(args.steps):
            terms = codec_losses(codec(wave), wave, config)
            optimizer.zero_grad()
            terms["total"].backward()
            optimizer.step()
            if (step + 1) % max(1, args.steps // 5) == 0:
                print(
                    f"  step {step + 1:4}  mel {terms['mel'].item():.3f}  time {terms['time'].item():.4f}  "
                    f"commit {terms['commitment'].item():.4f}"
                )
        codes = codec.eval().encode(wave)
        print(
            f"codec at {config.frame_rate:.1f} Hz: {codes.shape[1]} codebooks x {codes.shape[2]} frames "
            f"for {wave.shape[-1] / 8000:.1f} s; "
            f"semantic codebook usage {codec.quantizer.semantic.usage():.0%}"
        )


def cmd_music(args: argparse.Namespace) -> None:
    from .music.data import describe_music_sources

    if args.action == "sources":
        print(describe_music_sources(commercial_only=args.commercial))
        return
    from .audio.data import read_wave, write_wave

    if args.action == "prepare":
        from .music.data import prepare_uploads

        if not args.inputs or not args.out:
            raise SystemExit("prepare needs INPUTS... (files or folders) and --out DIR")
        manifest = prepare_uploads(
            [Path(p) for p in args.inputs], Path(args.out), sample_rate=args.sample_rate, singer=args.singer,
            accent=args.accent, mixtures=args.mixtures, log=print,
        )  # fmt: skip
        print(
            f"[music] {manifest['accepted']} clips accepted of {len(manifest['clips'])}; gaps: {manifest['gaps'][:5]}"
        )
        return
    if not args.inputs:
        raise SystemExit(f"{args.action} needs a song file")
    from .music.analysis import analyze
    from .music.frisson import frisson_peaks

    song = read_wave(args.inputs[0], args.sample_rate)
    analysis = analyze(song, args.sample_rate) if args.action != "swap" else None  # swap_voice analyses it itself
    if args.action == "analyze":
        print(analysis.describe())
        print("chills candidates (the critic's literature priors, not a measurement of any listener):")
        for peak in frisson_peaks(analysis, top=args.top):
            print(
                f"  beat {peak['beat']:4} at {peak['time']:6.1f} s  score {peak['score']:.2f}  "
                f"because {', '.join(peak['because']) or 'baseline'}"
            )
        return
    if args.action == "plan":
        from dataclasses import asdict

        from .music.conductor import plan_vocals

        plan = plan_vocals(analysis, singer_range=(args.low, args.high), density=args.density, seed=args.seed)
        print(plan.describe())
        if args.out:
            Path(args.out).write_text(json.dumps(asdict(plan), indent=1))
            print(f"plan written to {args.out}")
        return
    from .music.conversion import Converter, load_converter, swap_voice

    if len(args.inputs) < 2:
        raise SystemExit("swap needs SONG REFERENCE [SINGER_TO_REPLACE] (wav files)")
    try:
        key = float(args.key)  # a number of semitones, as asked
    except ValueError:
        key = args.key
    if not (math.isfinite(key) and abs(key) <= 48 if isinstance(key, float) else key in ("octave", "free", "none")):
        raise SystemExit(f"--key {args.key!r}: octave, free, none, or a number of semitones from -48 to 48")
    reference = read_wave(args.inputs[1], args.sample_rate)
    singer_reference = read_wave(args.inputs[2], args.sample_rate) if len(args.inputs) > 2 else None
    converter = load_converter(args.root, args.size) if args.root else Converter()
    if args.root and converter.model is None:  # a folder was named: a song that comes back unchanged is no answer
        raise SystemExit(f"no trained model in {args.root}: it needs codec/codec.pt and runs/{args.size}/best.pt "
                         "or latest.pt (--size names the run)")  # fmt: skip
    if converter.model is not None:  # through the fail-safe loop, as the program's swap stage converts
        from .music.inputs import gates_for

        converter.gates = gates_for(converter.model.config)
    from .audio.data import read_channels

    both = read_channels(args.inputs[0], args.sample_rate)  # a stereo song: the lead is in the middle of it
    mix, report = swap_voice(both[:2] if both.shape[0] >= 2 else song, reference, args.sample_rate,
                             converter=converter, singer_reference=singer_reference, key=key,
                             reference_kind=args.reference_kind, backing=args.backing, fx=args.fx)  # fmt: skip
    out = Path(args.out or "swap.wav")
    write_wave(out, mix, args.sample_rate)
    print(f"written {out}\n{report.summary()}")


def cmd_paint(args: argparse.Namespace) -> None:
    from .paint.cli import main as paint_main

    raise SystemExit(paint_main(args.paint_args))


def cmd_tristream(args: argparse.Namespace) -> None:
    if args.action == "molab":
        from .scripts.tristream_molab import main as molab_main

        raise SystemExit(molab_main(args.molab_args))
    if args.action == "bench":
        from .bench.cli import main as bench_main

        raise SystemExit(bench_main(args.molab_args))
    from .music.tristream import TriStreamConfig, TriStreamForSinging, describe_tristream_sizes

    print(_banner())
    if args.action == "sizes":
        print(
            "\nTriStream-2: three streams, the Anansi fusion trunk (prelude + core x loops + coda), a flow decoder.\n"
        )
        print(describe_tristream_sizes())
        return
    from .music.tristream import noise_features, source_features

    torch.manual_seed(args.seed)
    config = TriStreamConfig.named(args.size)
    model = TriStreamForSinging(config)
    b, t, length = 2, 32, 7
    f0 = torch.where(torch.rand(b, t) > 0.2, 220.0 * (torch.rand(b, t) + 0.5), torch.zeros(b, t))
    frames = torch.randn(b, t, config.frame_dim)
    batch = {
        "source": source_features(f0, torch.rand(b, t)), "noise": noise_features(frames), "frames": frames,
        "phonemes": torch.randint(0, config.num_phonemes, (b, length)), "speaker": torch.randn(b, config.speaker_dim),
        "singer": torch.randint(0, config.num_singers, (b,)), "accent": torch.randint(0, 5, (b,)),
        "durations": torch.randint(1, 6, (b, length)), "f0_hz": f0,
    }  # fmt: skip
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    print(f"{args.size}: {model.num_parameters() / 1e6:.1f}M parameters; {args.steps} steps on a random batch")
    for step in range(args.steps):
        losses = model(batch)
        optimizer.zero_grad()
        losses["total"].backward()
        optimizer.step()
        if (step + 1) % max(1, args.steps // 5) == 0:
            print(f"  step {step + 1:3}  " + "  ".join(f"{k} {float(v.detach()):.3f}" for k, v in losses.items()))
    model.eval()
    mask = torch.zeros(b, t, dtype=torch.bool)
    mask[:, 8:16] = True
    edited = model.sample(batch, steps=4, mask=mask)
    print(f"edit: frames outside the span unchanged: {torch.equal(edited[:, :8], frames[:, :8])}; "
          f"pitch head output {tuple(model.predict_pitch(batch).shape)}")  # fmt: skip


def cmd_size(args: argparse.Namespace) -> None:
    print(_banner())
    print(
        "\nThe ladder. Parameters from the shapes (65,536-token vocabulary); 'tokens x20' is the Chinchilla budget.\n"
    )
    print(describe_sizes())
    from .anansi import describe_anansi_sizes

    print("\nAnansi (2.0): 'active' counts the looped core once per pass; TFLOP/tok at 8k context.\n")
    print(describe_anansi_sizes())
    if args.size:
        from . import arch

        config = arch.make_config(args.size)
        flops = arch.flops_per_token(config, 8192)
        print(
            f"\n{args.size}: {arch.num_parameters(config) / 1e9:.2f}B parameters, {flops:.3e} training FLOPs a token"
        )
        for gpus, peak, name in ((8, 2.25e15, "B300"), (8, 9.89e14, "H100"), (1, 2.25e15, "B300")):
            for mfu in (0.35, 0.45):
                tokens = 20 * arch.num_parameters(config)
                hours = tokens * flops / (gpus * peak * mfu) / 3600
                print(
                    f"  {gpus} x {name} at {mfu:.0%} MFU: {tokens / 1e9:.0f}B tokens in {hours:,.0f} h "
                    f"({hours / 24:.1f} days)"
                )


def cmd_kernels(args: argparse.Namespace) -> None:
    print(_banner())
    for name, available in kernels_available().items():
        print(f"  {name:24} {'available' if available else 'not installed'}")
    if torch.cuda.is_available():
        print(f"  cuda                     {torch.cuda.device_count()} x {torch.cuda.get_device_name(0)}")
    else:
        print("  cuda                     no GPU visible")


def cmd_tokenizer(args: argparse.Namespace) -> None:
    from .data.prepare import sample_text
    from .tokenizer import iter_text_sample, train_tokenizer

    if args.action == "sample":
        out = sample_text(args.data, bytes_per_source=int(args.bytes_per_source), token=os.environ.get("HF_TOKEN"))
        print(f"sample written to {out}")
        return
    files = [Path(p) for p in args.input] or [Path(args.data) / "tokenizer_sample.txt"]
    out_dir = Path(args.out or (Path(args.data) / "tokenizer"))
    print(f"training a {args.vocab_size:,}-token tokenizer on {[str(f) for f in files]} -> {out_dir}")
    started = time.time()
    tokenizer = train_tokenizer(
        (line.replace("\\n", "\n") for line in iter_text_sample(files, int(args.max_bytes))),
        out_dir, vocab_size=args.vocab_size, show_progress=True,
    )  # fmt: skip
    print(f"done in {time.time() - started:.0f}s: {tokenizer.vocab_size:,} tokens")


def cmd_data(args: argparse.Namespace) -> None:
    from .data.catalog import PRETRAIN_SOURCES, SFT_SOURCES, describe_report, verify_sources
    from .data.prepare import describe_prepared, prepare_all

    token = os.environ.get("HF_TOKEN")
    if args.action == "verify":
        print(describe_report(verify_sources(PRETRAIN_SOURCES, token)))
        print()
        print(describe_report(verify_sources(SFT_SOURCES, token)))
    elif args.action == "prepare":
        tokenizer = args.tokenizer or str(Path(args.data) / "tokenizer")
        prepared = prepare_all(
            args.data,
            tokenizer,
            int(args.tokens),
            workers=args.workers,
            token=token,
            only=tuple(args.only),
            min_free_gb=args.min_free_gb,
        )
        print(f"[data] prepared: {prepared}")
        print(describe_prepared(args.data))
        print("[data] PREPARED", flush=True)
    elif args.action == "status":
        print(describe_prepared(args.data))


def cmd_train(args: argparse.Namespace) -> None:
    from .train import main as train_main

    raise SystemExit(train_main(args.train_args))


def cmd_sft(args: argparse.Namespace) -> None:
    if args.action == "prepare":
        from .data.agent import prepare_sft

        tokenizer = args.tokenizer or str(Path(args.data) / "tokenizer")
        out = prepare_sft(args.data, tokenizer, seq_len=args.seq_len, max_conversations=args.max_conversations,
                          token=os.environ.get("HF_TOKEN"))  # fmt: skip
        print(f"[sft] PREPARED {out}", flush=True)
    else:
        from .train import main as train_main

        sft_dir = str(Path(args.data) / "sft")
        extra = ["--data", sft_dir, "--mixture", str(Path(sft_dir) / "mixture.json"), "--tokenizer",
                 str(Path(sft_dir) / "tokenizer"), *args.train_args]  # fmt: skip
        raise SystemExit(train_main(extra))


def cmd_eval(args: argparse.Namespace) -> None:
    from .evaluate import evaluate_model

    evaluate_model(
        args.model, tasks=tuple(args.tasks), evalplus=tuple(args.evalplus), limit=args.limit, out=args.out,
        safety=args.safety,
    )  # fmt: skip


def cmd_jamaica(args: argparse.Namespace) -> None:
    if args.action == "crawl":
        from .data.jamaica_gov import crawl

        crawl(args.data, hours=args.hours, max_pages_per_host=args.max_pages, delay=args.delay)
        print("[crawl] CRAWLED", flush=True)
    else:
        from .data.synth import Teacher, synthesize

        teacher = Teacher(args.teacher_url, args.model, api_key=os.environ.get("TEACHER_API_KEY", "none"))
        synthesize(args.data, teacher, count=args.count, workers=args.workers, seed=args.seed)
        print("[synth] SYNTHESIZED", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="helix", description=_banner())
    parser.add_argument("--version", action="version", version=f"helix-lm {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("info", help="what the architecture is and what it costs").set_defaults(func=cmd_info)

    demo = sub.add_parser("demo", help="build an untrained model, generate, verify the decode state")
    demo.add_argument("--prompt-length", type=int, default=64)
    demo.add_argument("--max-new-tokens", type=int, default=32)
    demo.add_argument("--temperature", type=float, default=0.0)
    demo.add_argument("--vocab-size", type=int, default=512)
    demo.add_argument("--seed", type=int, default=0)
    demo.set_defaults(func=cmd_demo)

    bench = sub.add_parser("bench", help="cost against context length")
    bench.add_argument("--lengths", type=int, nargs="+", default=[1024, 2048, 4096, 8192])
    bench.set_defaults(func=cmd_bench)

    recall = sub.add_parser("recall", help="train on associative recall, with and without the index strand")
    recall.add_argument("--steps", type=int, default=600)
    recall.add_argument("--seq-len", type=int, default=256)
    recall.add_argument("--pairs", type=int, default=16)
    recall.add_argument("--batch-size", type=int, default=16)
    recall.add_argument("--seed", type=int, default=0)
    recall.set_defaults(func=cmd_recall)

    size = sub.add_parser("size", help="the named sizes and what they cost to train")
    size.add_argument("size", nargs="?", default="")
    size.set_defaults(func=cmd_size)

    sub.add_parser("kernels", help="which fused kernels are available here").set_defaults(func=cmd_kernels)

    tokenizer = sub.add_parser("tokenizer", help="the CorxLabs tokenizer")
    tokenizer.add_argument("action", choices=["sample", "train"])
    tokenizer.add_argument("--data", required=True, help="data directory")
    tokenizer.add_argument("--input", nargs="*", default=[], help="text files (default: <data>/tokenizer_sample.txt)")
    tokenizer.add_argument("--out", default="", help="output directory (default: <data>/tokenizer)")
    tokenizer.add_argument("--vocab-size", type=int, default=65536)
    tokenizer.add_argument("--max-bytes", type=float, default=20e9, help="at most this much text is read")
    tokenizer.add_argument("--bytes-per-source", type=float, default=400e6, help="for `sample`")
    tokenizer.set_defaults(func=cmd_tokenizer)

    data = sub.add_parser("data", help="verify, prepare and inspect the pretraining data")
    data.add_argument("action", choices=["verify", "prepare", "status"])
    data.add_argument("--data", default="", help="data directory")
    data.add_argument("--tokenizer", default="")
    data.add_argument("--tokens", type=float, default=460e9, help="tokens to prepare in total (the run's budget)")
    data.add_argument("--workers", type=int, default=max(4, (os.cpu_count() or 8) - 4))
    data.add_argument("--only", nargs="*", default=[], help="only these sources")
    data.add_argument(
        "--min-free-gb",
        type=float,
        default=300.0,
        help="stop preparing when the volume has less free space than this (room for checkpoints)",
    )
    data.set_defaults(func=cmd_data)

    # its options are helix-lm's trainer's own, passed through whole (main() routes them)
    train = sub.add_parser("train", help="pretrain (see `helix train --help`)", add_help=False)
    train.add_argument("train_args", nargs=argparse.REMAINDER)
    train.set_defaults(func=cmd_train)

    sft = sub.add_parser("sft", help="prepare the coding-agent data, or fine-tune on it")
    sft.add_argument("action", choices=["prepare", "train"])
    sft.add_argument("--data", required=True, help="data directory (the SFT set lives under <data>/sft)")
    sft.add_argument("--tokenizer", default="")
    sft.add_argument("--seq-len", type=int, default=32768)
    sft.add_argument("--max-conversations", type=int, default=300_000, help="per source")
    sft.add_argument("train_args", nargs="*", help="for `train`: after `--`, passed to `helix train`")
    sft.set_defaults(func=cmd_sft)

    evaluate = sub.add_parser("eval", help="benchmarks and the comparison table")
    evaluate.add_argument("--model", required=True, help="a saved model directory (an export)")
    evaluate.add_argument(
        "--tasks", nargs="*", default=["hellaswag", "arc_challenge", "gsm8k", "mmlu_pro", "humaneval"]
    )
    evaluate.add_argument("--evalplus", nargs="*", default=["humaneval", "mbpp"])
    evaluate.add_argument("--limit", type=int, default=None, help="problems per task (a quick look)")
    evaluate.add_argument("--out", default="", help="write the results here as JSON")
    evaluate.add_argument(
        "--no-safety", dest="safety", action="store_false", help="skip the refusal / over-refusal check"
    )
    evaluate.set_defaults(func=cmd_eval)

    jamaica = sub.add_parser(
        "jamaica", help="the Jamaican data: crawl public records, synthesize code-switched dialogues"
    )
    jamaica.add_argument("action", choices=["crawl", "synth"])
    jamaica.add_argument("--data", required=True)
    jamaica.add_argument("--hours", type=float, default=6.0, help="crawl: wall-clock cap")
    jamaica.add_argument("--max-pages", type=int, default=20_000, help="crawl: per host")
    jamaica.add_argument("--delay", type=float, default=2.0, help="crawl: seconds between requests to one host")
    jamaica.add_argument("--count", type=int, default=100_000, help="synth: dialogues to make")
    jamaica.add_argument("--teacher-url", default="http://127.0.0.1:8000/v1", help="synth: OpenAI-compatible endpoint")
    jamaica.add_argument("--model", default="Qwen/Qwen3-32B", help="synth: the teacher model name at the endpoint")
    jamaica.add_argument("--workers", type=int, default=32)
    jamaica.add_argument("--seed", type=int, default=0)
    jamaica.set_defaults(func=cmd_jamaica)

    anansi = sub.add_parser(
        "anansi", help="the 2.0 architecture: sizes, demo, toy task suite against HELIX / transformer"
    )
    anansi.add_argument("action", choices=["sizes", "demo", "bench"])
    anansi.add_argument("--size", default="a-20m")
    anansi.add_argument("--vocab-size", type=int, default=512)
    anansi.add_argument("--kl", type=float, default=5e-4, help="demo: adaptive-depth exit threshold")
    anansi.add_argument("--tasks", nargs="*", default=[], help="bench: recall parity multihop copynoise")
    anansi.add_argument("--families", nargs="*", default=[], help="bench: transformer helix anansi")
    anansi.add_argument("--steps", type=int, default=300)
    anansi.add_argument("--batch-size", type=int, default=32)
    anansi.add_argument("--lr", type=float, default=2e-3)
    anansi.add_argument("--seed", type=int, default=0)
    anansi.add_argument("--out", default="", help="bench: write the results as JSON")
    anansi.set_defaults(func=cmd_anansi)

    grow = sub.add_parser("grow", help="grow a saved model into a bigger named size (continue with --init-from)")
    grow.add_argument("source", help="an export directory")
    grow.add_argument("target", help="the target size name (same width and heads)")
    grow.add_argument("out", help="where to write the grown export")
    grow.add_argument("--mode", choices=["stack", "identity"], default="stack")
    grow.set_defaults(func=cmd_grow)

    audio = sub.add_parser("audio", help="the audio stack: dataset catalogue, a toy codec demo")
    audio.add_argument("action", choices=["sources", "codec-demo"])
    audio.add_argument("--commercial", action="store_true", help="sources: only licences a product may use")
    audio.add_argument("--steps", type=int, default=60)
    audio.add_argument("--seed", type=int, default=0)
    audio.set_defaults(func=cmd_audio)

    music = sub.add_parser(
        "music", help="the music stack: analyse a song, plan a vocal, swap a voice, prepare uploads"
    )
    music.add_argument("action", choices=["analyze", "plan", "swap", "prepare", "sources"])
    music.add_argument("inputs", nargs="*", help="analyze/plan: SONG; swap: SONG REFERENCE [SINGER]; prepare: files")
    music.add_argument("--sample-rate", type=int, default=24000)
    music.add_argument("--commercial", action="store_true", help="sources: only licences a product may use")
    music.add_argument("--top", type=int, default=5, help="analyze: how many chills candidates to list")
    music.add_argument("--low", type=int, default=55, help="plan: the singer's lowest comfortable MIDI note")
    music.add_argument("--high", type=int, default=79, help="plan: the singer's highest comfortable MIDI note")
    music.add_argument("--density", choices=["sparse", "normal", "dense"], default="normal")
    music.add_argument("--seed", type=int, default=0)
    music.add_argument("--root", default="", help="swap: a molab root with codec/ and runs/<size>/latest.pt")
    music.add_argument("--size", default="ts-765m")
    music.add_argument("--singer", default="upload", help="prepare: the singer id for the uploads")
    music.add_argument("--accent", default="unknown", help="prepare: the accent tag for the uploads")
    music.add_argument("--mixtures", action="store_true", help="prepare: the uploads are full songs")
    music.add_argument("--out", default="", help="plan: JSON; swap: wav; prepare: directory")
    music.add_argument("--key", default="octave",
                       help="swap: how the melody is moved into the new voice's range: octave (whole octaves, the "
                            "tune stays in the song's key), free (any interval, the music moved with it), none, or "
                            "a number of semitones")  # fmt: skip
    music.add_argument("--reference-kind", default="auto", choices=["auto", "spoken", "sung"],
                       help="swap: whether the reference is speech or singing (its range is read differently)")
    music.add_argument("--backing", default="keep", choices=["keep", "drop", "convert"],
                       help="swap, a stereo song: the voices spread around the lead are kept as they are, left out, "
                            "or sung in the new voice too")  # fmt: skip
    music.add_argument("--fx", default="keep", choices=["keep", "dry", "off"],
                       help="swap: the production on the lead (echo, reverb, chorus, pitch correction, saturation, "
                            "compression) is measured and taken off before the pitch and words are read; keep puts it "
                            "back on the new voice, dry leaves the new voice dry, off does neither")  # fmt: skip
    music.set_defaults(func=cmd_music)

    tristream = sub.add_parser("tristream", help="TriStream-2: sizes, a toy demo, the 96 GB molab program, benchmarks")
    tristream.add_argument("action", choices=["sizes", "demo", "molab", "bench"])
    tristream.add_argument("--size", default="ts-tiny")
    tristream.add_argument("--steps", type=int, default=10)
    tristream.add_argument("--seed", type=int, default=0)
    tristream.add_argument("molab_args", nargs=argparse.REMAINDER, help="molab: see `helix tristream molab -- --help`")
    tristream.set_defaults(func=cmd_tristream)

    painter = sub.add_parser("paint", help="Pinxit: paint a photo stroke by stroke (make, change, read, sizes, molab)")
    painter.add_argument("paint_args", nargs=argparse.REMAINDER, help="see `helix paint make --help`")
    painter.set_defaults(func=cmd_paint)

    # `helix train --size a-1b ...`: argparse takes an option it does not know for an error, even where the rest
    # is to be passed on whole; what it does not know goes to the trainer, which says itself what is wrong
    args, extra = parser.parse_known_args(argv)
    if extra and args.command == "train":
        args.train_args = extra + args.train_args
    elif extra and args.command == "sft" and extra[0] == "--":
        # `helix sft train --data D -- --size 1b`: before Python 3.13 argparse leaves all that follows `--` unparsed
        # when the positional before it took nothing, and the documented command line was refused there
        args.train_args = [*args.train_args, *extra]
    elif extra:
        parser.error(f"unrecognized arguments: {' '.join(extra)}")
    if args.command == "tristream" and args.action in ("sizes", "demo") and args.molab_args:
        # `helix tristream demo --steps 2`: the options after the action are the demo's, not the molab program's
        own = argparse.ArgumentParser(prog=f"helix tristream {args.action}")
        own.add_argument("--size", default=args.size)
        own.add_argument("--steps", type=int, default=args.steps)
        own.add_argument("--seed", type=int, default=args.seed)
        own.parse_args([a for a in args.molab_args if a != "--"], namespace=args)
        args.molab_args = []
    if getattr(args, "molab_args", None) and args.molab_args[:1] == ["--"]:
        args.molab_args = args.molab_args[1:]
    if getattr(args, "train_args", None) and args.train_args[:1] == ["--"]:
        args.train_args = args.train_args[1:]
    try:
        args.func(args)
    except BrokenPipeError:
        # `helix info | head` closes the pipe early; exit quietly instead of dumping a traceback.
        os.dup2(os.open(os.devnull, os.O_WRONLY), 1)  # so the interpreter's final flush has somewhere to go
        return 0
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
