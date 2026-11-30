# Copyright 2026 Nathan. Licensed under the Apache License, Version 2.0.
"""What the 2.8.1 review found in the teacher and its plan. Each of these failed on 2.8.0."""

import json
import math
import struct

import torch

from helix_lm.audio import teacher
from helix_lm.music import distill


def test_half_of_the_sung_voices_are_far_from_the_takes_register_and_the_rest_are_not():
    # five women at 400 Hz and five men at 200 Hz: for any take, 5 of the 9 other singers are an octave away
    sources = [{"singer": f"w{i}", "technique": "plain", "centre": 400.0} for i in range(5)]
    sources += [{"singer": f"m{i}", "technique": "plain", "centre": 200.0} for i in range(5)]
    voices = [{"singer": s["singer"], "domain": "singing", "centre": s["centre"]} for s in sources]
    for share in (0.0, 0.5, 1.0):
        pairs = distill.plan_pairs(sources, voices, 1000, speech_share=0.0, far_share=share, seed=0)
        far = sum(abs(12 * math.log2(voices[b]["centre"] / sources[a]["centre"])) >= 5 for a, b in pairs) / len(pairs)
        assert abs(far - share) < 0.06, (share, far)              # 2.8.0: 0.56 for 0.0 and 0.79 for 0.5
        assert all(sources[a]["singer"] != voices[b]["singer"] for a, b in pairs)


class Read(dict):
    """A voice that counts how often it is looked at."""

    count = 0

    def __getitem__(self, key):
        Read.count += 1
        return super().__getitem__(key)


def test_who_sings_whom_looks_at_each_singers_voices_once_and_not_for_every_pair():
    # a run's voices are every clip of its training singers, 100 to 300 hours of speech among them: scanned for
    # every pair, the plan took a minute at 4,000 takes and 100,000 spoken clips, again in every session
    sources = [{"singer": f"s{i % 10}", "technique": "plain", "centre": 220.0} for i in range(100)]
    spoken = [Read(singer=f"p{i // 20}", domain="speech", centre=0.0) for i in range(2000)]
    voices = [{"singer": s["singer"], "domain": "singing", "centre": 220.0} for s in sources] + spoken
    Read.count = 0
    pairs = distill.plan_pairs(sources, voices, 600, speech_share=0.35, seed=1)
    assert len(pairs) == 600 and 0.25 < sum(voices[b]["domain"] == "speech" for _, b in pairs) / 600 < 0.45
    assert Read.count <= 2 * 11 * len(spoken), Read.count           # 2.8.0: about 420,000 looks


def test_a_pair_whose_merit_is_not_a_number_turns_no_other_pair_away():
    nan = float("nan")
    rows = [{"passed": True, "merit": m} for m in (nan, 0.9, 0.1, 0.5, 0.7)]
    assert distill.choose(rows, 0.25) == [False, True, True, True, True]    # 2.8.0: every pair turned away
    rows = [{"passed": True, "merit": m} for m in (0.9, nan, 0.1, 0.5, 0.7)]
    assert distill.choose(rows, 0.25) == [True, False, True, True, True]
    rows = [{"passed": True, "merit": m} for m in (0.9, 0.1, 0.5, 0.7)]
    assert distill.choose(rows, 0.25) == [True, False, True, True]           # as before
    assert distill.choose(rows, 1.0) == [False] * 4                          # the worst 100 %: 2.8.0 kept one


def test_the_weights_reader_takes_every_dtype_a_published_file_holds(tmp_path):
    tensors = {"model.encoder.h": torch.arange(6, dtype=torch.bfloat16).reshape(2, 3),
               "model.encoder.n": torch.arange(4, dtype=torch.int8),
               "model.encoder.u": torch.arange(4, dtype=torch.uint8),
               "model.encoder.b": torch.tensor([True, False]), "model.encoder.e": torch.zeros(0)}  # fmt: skip
    codes = {torch.bfloat16: "BF16", torch.int8: "I8", torch.uint8: "U8", torch.bool: "BOOL", torch.float32: "F32"}
    table, blob = {}, b""
    for name, value in tensors.items():
        raw = value.numpy().tobytes() if value.dtype != torch.bfloat16 else value.view(torch.int16).numpy().tobytes()
        table[name] = {"dtype": codes[value.dtype], "shape": list(value.shape),
                       "data_offsets": [len(blob), len(blob) + len(raw)]}
        blob += raw
    head = json.dumps(table).encode()
    path = tmp_path / "weights.safetensors"
    path.write_bytes(struct.pack("<Q", len(head)) + head + blob)
    read = teacher.read_safetensors(str(path), prefix="model.encoder.")   # 2.8.0: KeyError 'BF16'
    for name, value in tensors.items():
        got = read[name.removeprefix("model.encoder.")]
        assert got.dtype == value.dtype and torch.equal(got, value)


def test_with_a_speaker_model_the_voice_score_stays_between_the_old_voice_and_the_new():
    import sys

    sys.path.insert(0, "/home/user/transformers/helix-lm/tests")
    from test_tristream_frontier import SR, held, voice

    from helix_lm.audio import MelCodec

    source, prompt, made = (voice(held(hz, 1.0), seed=s)[None] for hz, s in ((220.0, 0), (230.0, 1), (225.0, 2)))
    a = math.radians(10)                                            # two voices close together
    for where in ([0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]):               # a rendition that is neither of them
        emb = {id(source): [1.0, 0.0, 0.0], id(prompt): [math.cos(a), math.sin(a), 0.0], id(made): where}
        scores = distill.judge(MelCodec.tiny(64).eval(), source, made, prompt, torch.zeros(1), SR,
                               voices=lambda wave, emb=emb: torch.tensor([emb[id(wave)]]))  # fmt: skip
        assert -1.0 <= float(scores["voice"]) < 0.9, float(scores["voice"])   # 2.8.0: 11.4, and 1.0 opposite
