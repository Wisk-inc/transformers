"""A voice loss heard through the vocoder by a speaker-verification model: how much of what its gradient finds
does a model it was not heard by also hear? (docs/TRISTREAM.md 24.5)

For each pair of voices, real frames of the first voice are moved, as free numbers, down the gradient of
(1 - cosine to the second voice's clip), heard through BigVGAN by the models named as the ear. Then the sound is
read three ways:

  ear     the cosine by the models the frames were optimised against (their mean)
  judge   the cosine by a model they were not optimised against: to the clip that showed the voice, and to
          another take of that voice that was never shown
  own     the judge's cosine to the voice the frames began as

"sturdy" hears each step through a random shift, a random level and a little noise, so that a change has to
survive those to count.

    python scripts/voice_loss_probe.py <folder of prepared takes> [steps] [seconds]

The folder holds takes prepared by the run from an ACE set (``acek-<voice>__<phrases>.vocal.wav``), three or
more for each voice. It needs ``transformers`` and fetches three speaker-verification models and BigVGAN from the
Hub. On four CPU threads a step on two seconds of sound takes 4 to 9 seconds.

Measured on 6 December 2026 on six voices of ACE-KiSing, two seconds, 24 steps:

  the ear                                              ear      judge, shown   judge, never shown   moved
  UniSpeech-SAT (read by WavLM, 4 pairs)               +0.384   +0.066         +0.063               0.11
  WavLM (read by UniSpeech-SAT, 3 pairs)               +0.468   +0.098         +0.079               0.11
  UniSpeech-SAT and wav2vec 2.0, sturdy (WavLM, 3)     +0.222   +0.069         +0.050               0.11
"""

import sys
import time
from pathlib import Path

import torch

SR = 24000
MODELS = {"unispeech": ("UniSpeechSatForXVector", "microsoft/unispeech-sat-base-plus-sv"),
          "wav2vec2": ("Wav2Vec2ForXVector", "anton-l/wav2vec2-base-superb-sv"),
          "wavlm": ("WavLMForXVector", "microsoft/wavlm-base-plus-sv")}  # fmt: skip
PLANS = [("one model, plain", ("unispeech",), "wavlm", False),
         ("the judge itself", ("wavlm",), "unispeech", False),
         ("two models, sturdy", ("unispeech", "wav2vec2"), "wavlm", True)]  # fmt: skip


def speaker_model(kind: str, name: str):
    """``wave (B, N)`` at 24 kHz -> unit vectors, with a gradient back to the wave."""
    import transformers

    from helix_lm.audio.teacher import sinc_resample

    model = getattr(transformers, kind).from_pretrained(name).eval().requires_grad_(False)
    normalize = transformers.AutoFeatureExtractor.from_pretrained(name).do_normalize

    def embed(wave: torch.Tensor) -> torch.Tensor:
        wave = sinc_resample(wave, SR, 16000)
        if normalize:
            wave = (wave - wave.mean(-1, keepdim=True)) / (wave.var(-1, keepdim=True) + 1e-7).sqrt()
        return torch.nn.functional.normalize(model(input_values=wave).embeddings, dim=-1)

    return embed


def sturdy(sound: torch.Tensor) -> torch.Tensor:
    sound = torch.roll(sound, int(torch.randint(0, SR // 20, ())), -1) * (0.5 + float(torch.rand(())))
    return sound + 0.003 * torch.randn_like(sound)


def main(argv: list[str]) -> int:
    from helix_lm.audio.data import read_wave
    from helix_lm.audio.pretrained import MelCodec

    folder = Path(argv[0])
    steps = int(argv[1]) if len(argv) > 1 else 24
    window = int((float(argv[2]) if len(argv) > 2 else 2.0) * SR)
    torch.manual_seed(0)
    takes: dict[str, list[Path]] = {}
    for path in sorted(folder.glob("*__*.vocal.wav")):
        takes.setdefault(path.name.split("__")[0].partition("-")[2], []).append(path)
    voices = [voice for voice, files in takes.items() if len(files) >= 3]
    if len(voices) < 2:
        print(f"{folder}: two voices with three takes each are needed; found {len(voices)}")
        return 2
    pairs = [(voices[i], voices[(i + 1) % len(voices)]) for i in range(min(4, len(voices)))]
    models = {name: speaker_model(*spec) for name, spec in MODELS.items()}
    codec = MelCodec.pretrained()

    def run(start: str, target: str, ears: tuple, judge: str, hardened: bool):
        source = read_wave(takes[start][0], SR)[:window][None]
        clips = [read_wave(path, SR)[: 4 * SR][None] for path in (takes[target][1], takes[target][2],
                                                                    takes[start][1])]  # fmt: skip
        with torch.no_grad():
            goal = {name: [models[name](clip) for clip in clips] for name in (*ears, judge)}
            began = codec.listen(source)
        frames = began.clone().requires_grad_(True)
        optimizer = torch.optim.Adam([frames], lr=0.02)

        def read(sound: torch.Tensor):
            with torch.no_grad():
                got = {name: [float((models[name](sound) * g).sum()) for g in goal[name]] for name in goal}
            return [sum(got[ear][k] for ear in ears) / len(ears) for k in range(3)], got[judge]

        first = last = None
        for step in range(steps + 1):
            sound = codec.vocoder(codec.mel(frames).clamp(min=-11.52, max=4.0))[:, 0]
            if step == 0:
                first = read(sound.detach())
            if step == steps:
                last = read(sound.detach())
                break
            heard = sturdy(sound) if hardened else sound
            loss = sum(1 - (models[ear](heard) * goal[ear][0]).sum() for ear in ears) / len(ears)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        return first, last, float((frames.detach() - began).pow(2).mean().sqrt())

    for name, ears, judge, hardened in PLANS:
        rows, began = [], time.time()
        for start, target in pairs:
            (ear0, judge0), (ear1, judge1), moved = run(start, target, ears, judge, hardened)
            rows.append((ear1[0] - ear0[0], judge1[0] - judge0[0], judge1[1] - judge0[1], judge1[2] - judge0[2],
                         moved))  # fmt: skip
            print(f"  {name}: {start} -> {target}: ear {ear0[0]:.3f} -> {ear1[0]:.3f}; {judge} (not optimised "
                  f"against) on the clip shown {judge0[0]:.3f} -> {judge1[0]:.3f}, on a take never shown "
                  f"{judge0[1]:.3f} -> {judge1[1]:.3f}, on the voice it began as {judge0[2]:.3f} -> {judge1[2]:.3f}; "
                  f"frames moved {moved:.3f}", flush=True)  # fmt: skip
        mean = [sum(row[k] for row in rows) / len(rows) for k in range(5)]
        print(f"{name} (heard by {' and '.join(ears)}, read by {judge}), mean of {len(rows)} pairs, {steps} steps: "
              f"ear {mean[0]:+.3f}; the other model on the clip shown {mean[1]:+.3f}, on a take never shown "
              f"{mean[2]:+.3f}, on the voice it began as {mean[3]:+.3f}; frames moved {mean[4]:.3f}; "
              f"{(time.time() - began) / (len(rows) * steps):.1f} s a step", flush=True)  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
