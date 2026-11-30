# Copyright 2026 Nathan. Licensed under the Apache License, Version 2.0.
"""
Audio for Anansi: raw waveforms in, raw waveforms out, with the detail kept.

* :mod:`frontend` -- a causal convolutional encoder that reads the waveform itself (no spectrogram) into
  25 frames a second, and the mirror decoder that writes one back;
* :mod:`codec` -- the split residual vector quantizer (one semantic codebook, seven acoustic) and the losses
  (multi-scale spectral, time-domain, commitment, adversarial) that train the pair into a codec; the discrete
  tokens are what the language model reads and writes, the continuous frames are what it listens with;
* :mod:`speaker` -- a small speaker encoder for voice embeddings, used beside in-context prompting for
  zero-shot voice cloning;
* :mod:`vocoder`, :mod:`content`, :mod:`pretrained` -- the pretrained backend (2.7): mel frames, a published
  vocoder (BigVGAN v2) for the sound and a published speech model's units (HuBERT) for the content, behind the
  same calls as the codec, so a run can spend its hours on the model and none on a codec;
* :mod:`teacher`, :mod:`voiceprint` -- two more published models, used around the run and never inside the
  model (2.8): a singing voice converter that makes pairs of one take in two voices to learn from
  (SoulX-Singer-SVC), and a speaker model that judges whose voice a sound is (ECAPA-TDNN);
* :mod:`singing` -- pitch, note and lyric streams for singing voice synthesis;
* :mod:`omni` -- the multimodal wrapper: text tokens and audio frames interleaved in one Anansi sequence,
  audio emitted as codec tokens with Moshi's acoustic delay and a depth transformer for the residual codebooks;
* :mod:`data` -- the catalogue of speech, singing and general-audio datasets, and the waveform reader.

Every piece runs on a CPU at toy scale and is tested that way (``tests/test_audio.py``). None has been trained
at scale here: ``docs/ANANSI.md`` lists the published numbers that set the expectations.
"""

from .codec import AudioCodec, CodecConfig, ResidualVQ, codec_losses
from .content import ContentEncoder, FrameReader
from .frontend import WaveDecoder, WaveEncoder
from .omni import OmniConfig, OmniForCausalLM, apply_delay, undo_delay
from .pretrained import MelCodec, MelCodecConfig, codec_from_state
from .singing import SingingConditioner, hz_to_bins
from .speaker import SpeakerEncoder
from .teacher import Teacher, TeacherConfig
from .voiceprint import Voiceprint

__all__ = [
    "AudioCodec",
    "CodecConfig",
    "ContentEncoder",
    "FrameReader",
    "MelCodec",
    "MelCodecConfig",
    "OmniConfig",
    "OmniForCausalLM",
    "ResidualVQ",
    "SingingConditioner",
    "SpeakerEncoder",
    "Teacher",
    "TeacherConfig",
    "Voiceprint",
    "WaveDecoder",
    "WaveEncoder",
    "apply_delay",
    "codec_from_state",
    "codec_losses",
    "hz_to_bins",
    "undo_delay",
]
