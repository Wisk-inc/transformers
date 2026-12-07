# TriStream-2: a singing voice model that listens to the song first

TriStream-2 is the 765M-parameter singing voice synthesis and conversion model in helix-lm 2.1, built on the
Anansi trunk, together with the music stack that tells it *what* to sing: a song analyser, a frisson ("chills")
critic, a conductor that plans the vocal, a separator with bleed control, an effects chain, data rules against
accent and register blending, and a one-GPU training program for a 96 GB RTX PRO 6000 Blackwell.

Everything in this document is implemented in `helix_lm.music` and exercised at toy scale by
`tests/test_music.py`. **Nothing has been trained at size.** Every number about quality is a plan or a
published result from somewhere else, and is labelled as such. Section 10 lists what cannot be claimed.

---

## 1. The brief, and where each line of it lives

| The ask | The mechanism | Where |
|---|---|---|
| emotion of the voice, the breath | emotion tag, ten continuous sliders (breathiness, whisper, power, tension, vibrato, warmth, echo, room, volume, brightness), breath events found in the data and fed as a noise-stream feature | `regularize.breath_events`, `tristream.source_features`, `conductor.SLIDERS` |
| master at zero-shot cloning | a speaker encoder (ECAPA-style, AAM-softmax) and, more important, **in-context cloning**: training clips are conditioned on their own voice embedding and on masked spans of their own frames, so at inference a 5-10 s reference is the prompt (Voicebox / VALL-E style) | `audio.speaker`, `tristream.TriStreamForSinging.forward` (masked-span editing) |
| clean SVS, no glitches at high notes or power | a rectified-flow decoder over codec frames (no autoregressive sampling to drift), a source-filter sketch that keeps the harmonic structure explicit, and a glitch detector + repair pass on every output | `tristream.velocity/sample`, `source_filter_sketch`, `effects.detect_glitches/repair_glitches` |
| two singers on one song, isolate one voice | band-split separator with target-singer extraction (FiLM on the speaker embedding), so "this singer" is pulled out and the other voice stays in the mix | `separation.BandSplitSeparator.extract`, `conversion.swap_voice(singer_reference=...)` |
| upload a raw song + the voice to switch to | the swap pipeline: separate, analyse, capture the vocal's effects, convert, re-apply the effects, place back in the mix, gates | `conversion.swap_voice`, `helix music swap SONG REFERENCE` |
| know the instruments, prevent bleed | mask budgeting (the stems' masks sum to one so energy can't be invented), harmonic gating of the vocal stem on its own F0, a bleed report in dB on every result | `separation.separation_loss`, `harmonic_gate`, `bleed_report` |
| no accent from the training data blending in | every clip carries an accent tag; accents are balanced per batch; the model always sees the tag so at inference the tag is chosen, never inherited; an accent adversary on the content stream, bounded since 2.9.3 (section 21.1) | `regularize.ACCENTS`, `balanced_weights`, `AccentAdversary`, `tristream` (`accent_adv` loss) |
| low notes, high notes | pitch-range buckets (bass .. whistle) balanced in sampling; gaps are reported, not hidden; the melody is moved into the new voice's range by whole octaves (by any interval for a vocal alone), and what still lies outside is sung as written and reported, never squeezed (section 18.5); formant shift keeps the singer's size when the register moves | `regularize.RANGE_BUCKETS`, `report_gaps`, `key.plan_key`, `effects.formant_shift` |
| echo, muffled, tuned voices, instrument louder than the voice | `augment` turns dry targets into those *input* conditions (room, tempo echo, muffle, autotune-style retune, instrumental up to 2.5x louder, a second singer) while the target stays dry; the swap pipeline measures the room and the retune on the input and re-applies them | `regularize.augment`, `conversion.capture_effects`, `effects.match_reverb/retune` |
| pauses | rests are first-class in the plan (`-1` notes), a beat of silence is planned before every entry, the duration predictor learns note and rest lengths | `conductor.ENTRY_GAP_BEATS`, `tristream` (duration head) |
| multiple file uploads | folders and files, recursive, any of wav/flac/mp3/ogg/m4a, with a manifest and a gaps report | `music.data.find_audio`, `prepare_uploads`, `helix music prepare` |
| musical pleasure / dopamine critic | the frisson critic: per-beat features from the chills literature, prior weights, peaks with reasons, a learnable head | `frisson.*`, section 3 |
| the Actor that instructs the SVS | the conductor: a `VocalPlan` with phrases, notes snapped to the key, harmonies, sliders, interventions and a log of why | `conductor.plan_vocals`, `render_controls` |
| sudden soloist entrance | an instrumental song gets the single strongest moment the critic finds, entered after a rest; a voice entry is the highest-weighted intervention | `conductor` ("sudden soloist" branch), `frisson.INTERVENTION_GAIN["voice_entry"]` |
| beat tracking and downbeats, structure, key, RMS -> delivery, centroid -> warmth, genre cues, beat/instrument manipulation | section 4; `effects.duck`, `echo` on the beat grid, stems out of the separator | `analysis.*`, `conductor.sliders_for` |

---

## 2. The model

### 2.1 TriStream-1, in one paragraph

TriStream-1 (the earlier CorxLabs design this continues) split a singing voice into three streams the way a
source-filter model does: a **source** stream (F0, energy, voicing: what the glottis does), a **filter** stream
(the vocal-tract shape: what makes a vowel a vowel and a singer this singer), and a **residual / noise**
stream (breath, fricatives, air), plus a **lyric** stream from phonemes, fused by a transformer into a
rectified-flow decoder over 100-band mel frames at 24 kHz (layers 3 / 5 / 2 / 4 / fusion 8 / decoder 5, width
768). A gradient-reversal singer head kept the content streams from memorising voices; masked-span editing
was a training task; validation was singer-disjoint; targets had to be dry.

### 2.2 What changes in TriStream-2

| | TriStream-1 | TriStream-2 (`ts-765m`) |
|---|---|---|
| width / heads | 768 / 12 | 1280 / 10 (MLP 3840) |
| source / filter / noise / lyric encoders | 3 / 5 / 2 / 4 layers | 4 / 8 / 3 / 4 layers, each a pre-norm transformer encoder |
| fusion | 8-layer transformer | **Anansi trunk**: 2 prelude + 8 core looped 1.5x on average + 2 coda layers, 2 residual streams mixed by manifold-constrained hyper-connections, gated attention, recurrence-only prelude (the delta-rule strand carries the long musical context cheaply) |
| decoder | rectified flow over mel | rectified flow over **codec frames** (the 2.0 codec, 25 Hz, 256-dim continuous latents), 6 layers, with the source-filter sketch added as a structural prior |
| parameters | ~300M | **765M** (`helix tristream sizes`; 765.1M with the 2.2 additions) |
| cloning | speaker embedding | speaker embedding **and** in-context prompting through masked-span editing |
| adversaries | singer | singer **and accent** (scale 0.1; gradient reversal until 2.9.2, bounded since 2.9.3) |
| auxiliary heads | - | pitch (256 bins, 0.3), duration (0.1) |
| controls | F0, phonemes | F0, energy, breath, vibrato, 10 sliders, emotion and accent tags, technique |

The losses: `total = flow + 0.3 pitch + 0.1 duration + 0.1 singer_adv + 0.1 accent_adv`. The flow loss is
the rectified-flow velocity regression (Liu, Gong & Liu 2022; Lipman et al. 2022) restricted to the masked
span, so the model learns to *edit* a vocal given its surroundings, which is exactly the conversion task
(keep the content and timing, replace the voice). Inference is 16 Euler steps by default.

Why codec frames instead of mel: the 2.0 codec (`docs/ANANSI.md` section 3) was built to keep breath and
consonant detail that mel + vocoder blur; the continuous latents (passthrough rate 0.25 during codec training)
give the flow decoder a target without quantisation error, and the codec's own decoder renders waveforms.
Published anchors for this route: DAC (Kumar et al. 2023) at 44.1 kHz, Mimi's split semantic / acoustic
quantiser (Défossez et al. 2024), and flow-matching speech models that edit masked spans (Voicebox, Le et
al. 2023; F5-TTS, Chen et al. 2024). If the in-house codec is not good enough after its 240 GPU-hours,
DAC-44k (MIT) fine-tuned on singing is the fallback the molab program is written to accept.

### 2.3 The source-filter sketch

`source_filter_sketch(f0, energy, filter_hidden)` renders a harmonic comb from the F0 stream, shapes it with a
spectral envelope predicted from the filter stream, and adds a noise floor from the noise stream, in the
codec's frame space. It is added to the decoder's output as a residual prior: the network only has to learn
the difference between a textbook source-filter voice and a real one. This is the NSF / DDSP idea (Wang,
Takaki & Yamagishi 2019; Engel et al. 2020) and the reason high notes and belts do not fall apart: the
harmonics are placed by arithmetic, not guessed.

---

## 3. Frisson: what the literature says and how the critic uses it

### 3.1 The findings

* **Sloboda (1991)**, *Psychology of Music* 19(2): 83 listeners located the passages that gave them shivers,
  tears, or a lump in the throat. Shivers clustered on **new or unprepared harmonies** and **sudden dynamic
  or textural changes**; tears on melodic appoggiaturas and sequences; a racing heart on acceleration to a
  cadence and syncopation.
* **Panksepp (1995)**, *Music Perception* 13(2): chills were most often reported for **sad** music and at the
  moment a **solo voice emerges from the background** or a crescendo peaks; he framed the chill as a
  separation-distress response to a "lost" voice. This is the "sudden soloist".
* **Grewe, Nagel, Kopiez & Altenmüller (2007)**, *Music Perception* 24(3): chills with skin-conductance
  responses coincided with the **entry of a voice or instrument**, the **beginning of a new section**, and
  **volume peaks**; chills were rare (a few percent of listening time), differed between listeners, and were
  not simple reflexes to loudness.
* **Guhn, Hamm & Zentner (2007)**, *Music Perception* 24(5): chill passages shared a **crescendo**, an
  **expansion of the frequency range** (a solo instrument or voice entering in a high register above the
  texture), and alternation between solo and accompaniment; heart rate and skin conductance rose at those
  points.
* **Huron (2006)**, *Sweet Anticipation*: frisson is the body's fast surprise response (the ITPRA model)
  followed by a positive appraisal, which is why the strongest chills need **expectation set up and broken** a
  little: a predictable context makes the surprise land.
* **Salimpoor, Benovoy, Larcher, Dagher & Zatorre (2011)**, *Nature Neuroscience* 14: dopamine release in the
  caudate during the **anticipation** (the seconds before the peak) and in the nucleus accumbens at the
  **peak** itself; distinct pathways for the build-up and the arrival. Blood & Zatorre (2001, *PNAS*) had
  shown reward-circuit activity scaling with chill intensity.
* **Bannister & Eerola (2018)**, *Frontiers in Psychology* 9: removing a crescendo, a sudden dynamic change,
  or an instrument's entry from pieces **reduced** the chills they caused: the first causal evidence for the
  triggers. **Bannister (2020)**, *Music & Science*: raising a piece's loudness raised chill reports;
  brightness changes did less.
* **de Fleurian & Pearce (2021)**, *Psychological Bulletin* 147(9), a systematic review of 150+ studies, and
  their corpus work: chills pieces are on average slower, sadder and lower in valence, and in timestamped
  chill onsets **vocals and voice entries are over-represented**.
* **Cheung et al. (2019)**, *Current Biology* 29(23) and **Gold et al. (2019)**, *Journal of Neuroscience*
  39(47): pleasure follows an **inverted U in surprise**: a moderately unexpected chord in a low-uncertainty
  context (or an expected chord in a high-uncertainty one) is liked most.
* **Witek et al. (2014)**, *PLoS ONE* 9(4): the **groove** inverted U: medium syncopation produces the most
  wanting-to-move and pleasure.
* **Solberg & Dibben (2019)**, *Music Perception* 36(4): in electronic dance music the **break routine**
  (breakdown, build-up, drop) produces the peak; skin conductance rises through the build and the **dip or
  silence right before the drop** sharpens it.
* **Juslin (2013)**, *Physics of Life Reviews*: the BRECVEMA mechanisms (brain-stem reflex, rhythmic
  entrainment, contagion, expectancy, aesthetic judgement, ...) explain why no single feature predicts chills:
  the critic therefore combines several.
* Individual differences: openness to experience (Nusbaum & Silvia 2011), white-matter connectivity between
  auditory and reward regions (Sachs et al. 2016). A population score cannot predict one listener.

### 3.2 What the critic computes

Per beat, from `analysis.analyze`: `surge` (RMS step over the previous bars), `crescendo` (slope of the last 8
beats), `entry` (a new spectral component appearing: new voice or instrument), `range` (expansion of the
occupied frequency band upward), `surprise` (chord transition improbability against the song's own
transition counts, pushed through the inverted U), `resolution` (tension falling after a high), `silence`
(a dip right before this beat), `groove` (medium syncopation), `downbeat`, `chorus_start`.

The score is a logistic over the weighted sum. The weights are **priors** in log-odds units, ranked by the
strength of evidence (causal > physiological > self-report):

| feature | prior | the evidence behind the rank |
|---|---|---|
| surge | 1.8 | Bannister & Eerola 2018 and Bannister 2020 (causal); Grewe 2007; Guhn 2007 |
| entry | 1.5 | Panksepp 1995; Grewe 2007; Guhn 2007; de Fleurian & Pearce corpus |
| surprise | 1.2 | Sloboda 1991; Huron 2006; Cheung 2019; Gold 2019 |
| range | 1.0 | Guhn 2007 |
| resolution | 0.8 | Sloboda 1991 (cadence); Huron 2006 |
| crescendo | 0.7 | Guhn 2007; Salimpoor 2011 (anticipation) |
| silence | 0.7 | Solberg & Dibben 2019 |
| chorus_start | 0.6 | Grewe 2007 (new section) |
| groove, downbeat | 0.4 | Witek 2014; Sloboda 1991 |
| bias | -3.0 | chills are rare |

`FrissonHead` is a small network over the same features that **replaces** the priors once labels exist: chill
timestamps (the de Fleurian corpus lists onsets but not audio; your own listening tests do), or continuous
arousal (DEAM, PMEmo, both in the catalogue). `test_critic_and_conductor_make_a_sane_plan` fits it on the
prior's own labels as a smoke test. Until then every output is marked as a prior.

### 3.3 Timing rules the conductor obeys

* Planned peaks at least **20 s apart** (anticipation of roughly 15 s before a peak, Salimpoor 2011, plus a
  chill of several seconds).
* A pre-chorus **ramp of 4-8 bars** (crescendo, rising line) because the build is where the anticipatory
  dopamine is.
* **One beat of rest** before an entry (Solberg & Dibben's dip; Panksepp's voice "emerging").
* The **climax figure**: a leap of an octave (or more) to a held top note that is a chord tone, 1-2 beats
  after the downbeat (Guhn's frequency-range expansion on a resolution).
* **Restraint**: `score_plan` penalises density, off-grid notes, out-of-key or out-of-range notes and repeated
  tricks; of several candidate plans the best *natural* one wins; interventions are capped per minute.

---

## 4. Hearing the song

All of `helix_lm.music.analysis` is plain PyTorch, no external audio library, so it runs anywhere the model
runs.

* **Onsets, tempo, beats, downbeats**: spectral-flux onset envelope, autocorrelation tempogram with a
  log-normal prior around 120 BPM, Ellis's dynamic-programming beat tracker (Ellis 2007), downbeats from the
  bar-period autocorrelation of onset strength plus the chord-change rate. On the synthetic songs in the tests
  the tempo is within a few percent and beats sit on the grid to 80 ms.
* **Key and scale**: chroma from a constant-Q-like filterbank, correlated with the Krumhansl-Kessler major and
  minor profiles (Krumhansl 1990); the result is a tonic, a mode and a confidence, and `snap_midi_to_scale`
  keeps every planned note inside it.
* **Chords and tension**: 24 triad templates per beat, a tension curve from sensory roughness (Plomp &
  Levelt 1965) and distance from the tonic, and a chord-transition surprise from the song's own statistics.
* **Structure**: Foote's novelty on a self-similarity matrix of beat-synchronous features (Foote 2000),
  segments labelled intro / verse / build / chorus / drop / bridge / outro from their loudness, density and
  repetition.
* **Loudness and delivery**: RMS per beat decides breathiness and whisper (quiet) versus power, tension and
  vibrato (loud); the pre-chorus slope decides the build.
* **Brightness and warmth**: spectral centroid; a bright track makes the voice warmer (formant ratio below one),
  a dark track brighter, so the voice sits in the spectrum's gap instead of fighting it.
* **Room**: a decay-time proxy from the energy envelope's tail, so the output can carry the same room.
* **Groove**: syncopation strength and micro-timing; **vibe cues** ("ethereal", "aggressive", "warm acoustic",
  "club", ...) from brightness, density, reverb and tempo, which the conductor turns into slider offsets
  (ethereal: more echo, longer tails, more breath; aggressive: dry, short, more power).
* **Manipulation**: with the stems out of the separator the instruments can be ducked under the voice
  (`effects.duck`), echoed on the beat grid (`effects.echo` at a tempo-locked delay), or re-balanced before
  the voice is placed back (`place_in_mix`).

---

## 5. Separation, duets and bleed

`BandSplitSeparator` follows the band-split family (Luo & Yu 2023; Lu et al. 2023, BS-RoFormer): the STFT is cut
into bands, each band gets its own projection, a transformer runs across time and across bands, and a mask
per stem is produced. Two things are specific to this brief:

* **mask budgeting**: the stems' masks are a softmax, so they sum to one in every bin; a separator cannot
  add energy that was not in the mix, which is where most audible bleed artefacts come from;
* **harmonic gating**: the vocal stem is gated by a comb on its own F0 track, so instrument energy between
  the voice's harmonics is attenuated before conversion (`harmonic_gate`), and `bleed_report` prints the
  leakage of the instrumental into the vocal in dB so a gate can refuse a bad separation.

For duets `extract(mix, speakers)` conditions the mask on speaker embeddings with FiLM, so the referenced
singer is pulled and the other voice is left in place; `swap_voice(singer_reference=...)` uses it.

What to ship: the band-split model is small and trainable on MUSDB18-HQ / MoisesDB **for evaluation only**
(both are non-commercial); for a product the pipeline calls **HT-Demucs** (MIT, Rouard et al. 2023) when it is
installed (`pip install "helix-lm[music]"`), which `try_pretrained()` finds, and which separates vocals at about
9 dB SDR on MUSDB18-HQ. Community BS-RoFormer weights score higher but carry no licence and are not used.

---

## 6. Effects and glitch control

`effects.py`: reverb (exponential-decay noise impulse, wet/dry), tempo echo with feedback, muffle (one-pole
low-pass blend), retune to a scale with a speed (0 = untouched, 1 = hard autotune), vibrato, formant shift
(cepstral envelope warped, harmonics kept), doubling, de-essing, ducking, a look-ahead limiter, breath
insertion from a recorded or synthetic breath, and `detect_glitches` (clicks: a sample step far above the
local sample-to-sample motion; dropouts: sudden silence after loud audio; clipping; DC offset) with
`repair_glitches` (linear ramps over clicks, cross-fades over dropouts). The swap pipeline runs the detector
before and after repair and the report carries both counts.

---

## 7. Data

### 7.1 The catalogue (`helix music sources`)

| source | kind | hours | licence | role |
|---|---|---|---|---|
| VocalSet | singing, 20 pro singers, techniques | 10 | CC BY 4.0 | train |
| Dagstuhl ChoirSet, ESMUC choir | choir, close mics, F0 | 1.5 | CC BY-NC-SA 4.0, CC BY-NC 4.0 | only with `--train-on-noncommercial` |
| vocadito | singing excerpts with notes and lyrics | 0.3 | CC BY 4.0 | eval |
| Emilia-YODAS | speech, 114k h | 1,000 used | CC BY 4.0 | train (source-filter prior, breath, accents) |
| Slakh2100 | synthesized multitrack, no vocals | 145 | CC BY 4.0 | train (separator negatives, instruments) |
| FMA (CC-BY tracks) | music | ~2,000 | per-track CC | train (analysis, critic) |
| GTSinger, OpenSinger, M4Singer, Opencpop, PopCS, NUS-48E, SingStyle111, PopBuTFy | singing | ~240 | non-commercial | **research only** |
| MUSDB18-HQ, MoisesDB, MedleyDB, MedleyVox | stems, duets | ~32 | non-commercial | **evaluation only** |
| DEAM, PMEmo | arousal / valence labels | 35 | CC / MIT | critic training |
| your uploads | the voices you own | - | yours | the main lever |

The honest total of **commercially usable clean singing in the open is under 100 hours**. That is why the
program (a) pre-trains the source-filter machinery on 1,000 h of speech, (b) runs many augmented epochs over
the singing (each epoch sees different rooms, echoes, instrumentals and duet partners, so it is not
repetition), and (c) makes the uploads folder the first-class source: every hour of consented, dry, tagged
singing you record is worth more than any public set.

### 7.2 The rules (`helix_lm.music.regularize`)

Accent tags on every clip (`unknown` allowed, counted, and reported when it is more than half); per-batch
balancing of accents and of pitch-range buckets with floor 0.25x and ceiling 4x of natural share; a dry-target
check (reverb proxy, roll-off) that rejects wet or band-limited targets (TriStream-1's rule); singer-disjoint
validation by hashing singer ids; breath events from quiet, flat, unvoiced frames before voiced onsets;
`augment` for the input conditions (section 1). The gaps report says which registers and accents the data
cannot teach, so the model card can say it too.

### 7.3 Uploads

`helix music prepare FILES_OR_FOLDERS --out DIR --singer NAME --accent TAG [--mixtures]`: finds every audio
file recursively, resamples, measures F0 range and breaths, checks dryness, separates full songs when
`--mixtures` is given and a separator is available, writes `manifest.json` and the gaps. The same function is
stage `prepare` of the molab program, with `<root>/uploads` as the folder.

---

## 8. The program (`helix tristream molab`, `python -m helix_lm.scripts.tristream_molab`)

One file, every stage resumable from a marker, a `stop` file or a signal to end a run cleanly (section 15 has
the checks, the fail-safes and what 2.6.1 changed):

| stage | what | default budget |
|---|---|---|
| `setup` | packages, GPU check, token (from `$HF_TOKEN` or `/root/hf_token`) | minutes |
| `check` | the preflight: GPU, disk, token, speech data, download sites, a rehearsal of every training stage (section 15) | 3 minutes |
| `data` | Zenodo downloads (VocalSet; Slakh opt-in; Dagstuhl and ESMUC only with `--train-on-noncommercial`), Emilia-YODAS archives of 68 h each (`--emilia-hours`), research sets only with `--include-research`, size cap `--max-gb` | minutes, network-bound |
| `prepare` | separate, resample, F0, breaths, dryness, tags, manifests; your `uploads/` first | hours, CPU-bound |
| `codec` | the 2.0 codec at 24 kHz (or `--codec-rate 50`) with the multi-period discriminator, continuous passthrough 0.25 | `--codec-hours 240` |
| `refiner` | the sample-rate refiner on (codec reconstruction, original) pairs: phase-true harmonics, 10 ms noise, snake residual, transient and high-band losses, discriminator after 2,000 steps | `--refiner-hours 48` |
| `air` | the air band above the codec's Nyquist from your 48 kHz uploads (opt in) | `--air-hours 0` |
| `train` | TriStream-2 with Muon, singer-disjoint split, accent balancing, in-context speaker conditioning, checkpoints every 30 min, Hub push with each checkpoint | `--train-hours 200` |
| `eval` | through the fail-safe loop on held-out singers: F0 RMSE in cents, speaker similarity, glitch rate, frame-rate buzz, HNR, sync lag, robotic score, rounds, fallback rate, pass rate | minutes |
| `push` | `CorxLabs/TriStream-2-765M` (or `--hf-repo`), model card with the gaps report | minutes |
| `swap` | `--song` + `--reference` demo through the pipeline | minutes |

**Speech against singing: staging and balance.** Speech is in the mix for the source-filter machinery
(breath, consonants, the tract), not for the voice's character, and a thousand hours of it would swamp
fifteen hours of singing in any sampler that draws by clip count. So the sampler fixes the **domain
share first**: `regularize.mixture_weights` gives singing (with choir) `1 - speech_share` of every batch
and speech `speech_share`, whatever the corpus sizes, and only then balances pitch-range buckets and
accents inside each domain. The share follows a **curriculum** (`speech_share_at`): 50 % at the start,
annealed linearly to 10 % by the end of the training budget, so the late training, where the voice's
character is set, is sung. Spoken clips also carry a **loss weight** of 0.5 (`batch["weights"]`, applied
to the flow and pitch losses inside `TriStreamForSinging.forward`). The codec draws sung and spoken
files half and half. Evaluation uses sung clips only. The default speech download is 300 h
(`--emilia-hours`); more speech does not change the batch shares, only the variety of the speech half.
The flags are `--speech-share-start 0.5 --speech-share-end 0.1 --speech-loss-weight 0.5`.

**Resume from the Hub.** The program mirrors its state to a private Hub repo (`--hf-repo`, default
`CorxLabs/Tristream-V2-SVS`): checkpoints with a sidecar of step and hours, markers, manifests, eval and
a model card, every `--push-every-hours` (2 by default) and on any failure, interruption or stop file; the
repo history is squashed after each push so the Hub holds one copy of each file. On start the program
pulls whichever checkpoint has more steps than the local one. Budgets carry across restarts: a stage
stopped at hour 30 of 48 resumes with 18 left. A crashed stage is retried (`--retries`, `--retry-wait`).

**Downloads that are whole.** Every file is checked against the size and md5 the publisher lists before it
gets its final name. A body cut short by the server or a proxy is resumed with a Range request; a wrong one
is deleted and fetched again over Zenodo's second route. Large files come down over sixteen ranged connections at once, each piece
resuming on its own, because Zenodo throttles a single connection. Nothing already on disk is fetched again: a file that passed
its check is stamped (`<file>.ok`) and skipped on the next run without being read, an archive already unpacked
is skipped even if its zip was deleted, and Emilia fetches only the shards whose clips are not yet unpacked. An archive that fails its zip or tar check is
deleted, never half-extracted. The data stage insists on every wanted source for `--data-attempts` runs (5)
before going on without one, and a source that arrives later is prepared on the next run. One run per root:
a second process (a notebook cell restarted while the first still runs) refuses to start while `run.lock`
names a live pid.

**Feeding the GPU.** A Blackwell card trains faster than one CPU thread can read, augment and pitch-track
clips, so the batches are built by worker processes, one per core but two (`--loader-workers`), each making
small chunks of 8-16 clips with its own random stream and one compute thread; the main process joins the chunks
on the GPU from pinned memory. Chunks keep the memory in flight small whatever the batch, and a resize applies to
the very next batch. Worker processes pass chunks through `/dev/shm`: when it is under 4 GB (a container started
without `--shm-size`), or a worker dies, the feeder runs as threads instead (`--loader-mode`). Every log line
says how much of the time the GPU waited for data; near zero means the GPU, not the CPU, sets the pace.

**The batch is the fastest one, not the largest.** Each stage starts at its usual batch, measures clips per
second, and doubles the batch while that rises by more than 8 %, then keeps the fastest. Past that point a
bigger batch only fills memory: the card is already busy, and fewer, larger steps learn less per clip, so
filling a 288 GB card to the brim would make the model worse per hour, not better. An out-of-memory goes back
to the last size that fit. Schedules (when the discriminators join) count clips, not steps, so a bigger batch
does not delay them. `--batch N` fixes the batch.

**More hours later.** A stage whose checkpoint has trained fewer hours than asked for is not finished: raise
its hours and it continues where it stopped, from the Hub if the machine is new. When the codec trains again
after the refiner or the singing model, they warn that they need more hours too, and the evaluation is
measured again whenever the singing model has trained since.

**Memory.** 765M parameters in bf16 with fp32 master weights and Muon momentum is about 8 GB; activations for
12 s clips (300 codec frames) are small per clip, so the batch is what fills the card. `--batch 0` (the
default) starts at 64 clips and halves on the first out-of-memory until it fits, which is how the 96 GB is
pushed to its edge without a hand-tuned number; `--clip-seconds` trades clip length for batch.

**Throughput (planned, not measured).** An RTX PRO 6000 Blackwell is inferred at roughly 500 dense bf16
TFLOPS. At 35 % utilisation the trunk + decoder + encoders process on the order of 15-20k codec frames a
second, that is 600-800 s of audio a second, or well over 1,000 hours of audio a day. The run is therefore
**data-bound, not compute-bound**: the whole clean-singing corpus passes in minutes, and the 200 hours are
spent on augmented epochs and the speech prior. The codec stage is the compute-heavy one (it runs at sample
rate with a discriminator), hence its larger budget.

**What to expect after the budget.** A working codec, a model that converts and edits dry vocals in the
registers and accents the data covers, and a gaps report naming the rest. It will not match Seed-Music or
commercial SVS on breadth: they train on orders of magnitude more licensed singing. It can match or beat them
on *your* voices if those voices are in the uploads folder.

---

## 9. Evaluation (`stage eval`, `tests/test_music.py`)

* **pitch**: F0 RMSE in cents and voicing error against the control track, on held-out singers;
* **voice**: cosine similarity between the speaker embedding of the output and of the reference, versus the
  similarity to the *source* singer (conversion must move it);
* **cleanliness**: clicks and dropouts per minute from `detect_glitches`, clipping fraction, leak dB from
  `bleed_report`;
* **accent leakage**: a probe classifier's accuracy on the content stream (lower is better, chance is the
  goal) and a listening check that an `unknown` accent tag yields the reference's accent, not the corpus's;
* **range**: the same metrics split by range bucket, so a weak whistle register is seen, not averaged away;
* **the critic**: AUC of the prior score against DEAM arousal peaks, and against your own chill timestamps
  once collected;
* **listening**: comparative MOS on naturalness, similarity and "chills" between the plan with and without the
  conductor's interventions (the only test that measures the thing itself).

---

## 10. What cannot be claimed, and the ethics

* **No model has been trained.** Sizes, losses, pipelines and tests run at toy scale on a CPU; every quality
  statement above is a plan or someone else's published number.
* The critic predicts a **population tendency** from literature priors. It is not a dopamine meter, it does
  not know any individual listener, and its weights are hand-set until it is fit on labels.
* **Data**: under 100 hours of commercially usable clean singing exist in the open; the research sets are
  non-commercial and the program keeps them out unless `--include-research` is given for evaluation.
* **Separation**: only HT-Demucs (MIT) is cleanly shippable; the in-house separator is a research baseline.
* **Consent**: clone only voices you own or have written permission for; the uploads manifest records the
  singer id and the consent field is yours to fill. Mark generated audio (a watermark such as AudioSeal,
  checking its licence, or a spread-spectrum mark) before anything leaves the lab, keep the plan and the report
  with every output, and do not present a converted performance as a recording of the referenced singer.

---

## 11. Using it (see also section 12 for the fail-safe loop)

```bash
pip install "helix-lm[music]"                      # soundfile + HT-Demucs for separation
helix tristream sizes                              # ts-tiny / ts-300m / ts-765m
helix tristream demo --steps 10                    # forward, backward, edit, pitch head at toy size
helix music sources --commercial                   # data a product may use
helix music analyze song.wav --top 5               # tempo, key, sections, chills candidates and why
helix music plan song.wav --low 55 --high 79 --out plan.json
helix music swap song.wav reference.wav --out out.wav [singer_to_replace.wav] [--root /workspace/tristream]
helix music prepare ~/takes --out /workspace/tristream/uploads --singer nathan --accent jamaican

# the 96 GB program: paste notebooks/tristream_molab_cell.py into one cell (token, GPU hours, run), or by hand:
!pip install -q "helix-lm[music]"
!python -m helix_lm.scripts.tristream_molab --root /workspace/tristream --stage all \
    --hf-repo CorxLabs/Tristream-V2-SVS --size ts-765m --emilia-hours 300 \
    --codec-hours 240 --refiner-hours 48 --train-hours 200 --push-every-hours 2
!python -m helix_lm.scripts.tristream_molab --stage eta      # the time the budgets add up to
```

The token for the Hub goes in `$HF_TOKEN` or `/root/hf_token` on the machine. Every stage creates its own
folder, resumes from its own checkpoint and from the Hub's, and keeps the hours it has already used.

On molab a session ends after 12 hours. From 2.4.0 the program knows when its session started (from
`HELIX_SESSION_START`, or the oldest of its parent processes), saves, pushes and stops 30 minutes before the end
(`HELIX_SESSION_HOURS` sets another limit, 0 for none), and the next session's cell goes on from there. The
benchmark ([BENCHMARKS.md](BENCHMARKS.md)) runs at the end of each eval and uploads `bench/LATEST.md`.

---

## 12. Hardening (2.2): what if it fails

Three failure modes were named against the 2.1 design, and each is real. This section says what was built
against each, what detects it when it happens anyway, and what the system does then. Everything below is in
`helix_lm.audio.refiner`, `helix_lm.music.artifacts`, `helix_lm.music.humanize`, `helix_lm.music.failsafe`
and the 2.2 changes to `tristream.py`, with the tests in `tests/test_hardening.py`.

### 12.1 "Lossy compression": the 25 Hz codec smears consonants, breath and air, and can phase

What is true: a 40 ms frame cannot carry a 5 ms burst or the phase relations between harmonics; the codec's
decoder has to guess them back, and the guess is where metallic phasing and smeared fricatives come from.

What was built:

* **The refiner** (`HarmonicNoiseRefiner`) stops asking the codec to do those jobs. It runs at the sample
  rate after the codec with three paths: a **harmonic oscillator bank** whose phase is accumulated sample by
  sample from a 100 Hz F0 curve (coherent by construction, aliasing excluded by construction), a **noise
  path** shaped by band gains at 100 Hz (a /t/ lands at 10 ms, not 40), and a **snake-activated residual
  network** that corrects what those two cannot express. A learned gate decides how much of the codec's
  output to keep. Its losses are multi-resolution STFT, a **transient loss** on 5 ms spectral-flux curves,
  a **high-band loss** above 6 kHz, time-domain L1 and the multi-period discriminator. The molab program
  trains it in its own stage (`refiner`, 48 h by default) on (codec reconstruction, original) pairs.
* **A 50 Hz codec option** (`CodecConfig.at_frame_rate(50)`, `--codec-rate 50`): half the averaging per
  frame at twice the decoder's sequence length.
* **The flow decoder already works on continuous latents**, never on quantised codes; the quantiser is
  for the language-model path, not for singing.

What detects a failure anyway: `frame_rate_buzz` (the frame rate leaking into the amplitude envelope),
`harmonic_coherence` (harmonics-to-noise along the F0 and its flicker on held notes), `hf_character` (the
band above 6 kHz tonal where the reference is noisy: metallic), `consonant_sharpness` (how much onset
energy survives at the reference's onsets).

What happens then: the loop escalates steps and guidance and re-seeds; if consonants or air still fail it
**transplants the source vocal's own unvoiced high band** (unvoiced bursts carry little identity, so this
is nearly free in similarity and large in crispness); if harmonics still phase or buzz it renders the span
from the **source-filter sketch** (`render_sketch`), which has no learned parameters and cannot phase.

### 12.2 "Cross-stream desynchronization": the streams slip against each other in runs and belts

What is true: the lyric stream is the only one not on the frame grid, and a model that reads pitch at 25 Hz
cannot represent a 60 ms glide or a 6 Hz vibrato faithfully; the classic result is a formant track that
follows the pitch (the "chipmunk" or the robot).

What was built:

* **Sub-frame F0**: the source stream reads the F0 at four points inside every frame (100 Hz) as offsets from
  the frame's value (`source_features(..., f0_fine=...)`, 11 channels), and the refiner's oscillator follows
  the same 100 Hz curve, so a run is a run and not its average.
* **A monotonic alignment prior** on the lyric cross-attention (`alignment_bias`): with the durations
  (ground truth in training, the duration head's prediction at inference) a frame can only attend near the
  phoneme that is sung there. The lyric stream cannot drift against the pitch stream because it is not free to.
* **Formant / pitch decoupling** as a loss: on half of every batch the source stream is shifted by up to
  seven semitones and the envelope the model sketches must not move (`formant_invariance`, weight 0.05).
  This is the invariance the source-filter theory promises, enforced rather than hoped for.
* The source, filter and noise streams were already frame-synchronous; the decoder is bidirectional.

What detects a failure anyway: `sync_lag` (cross-correlation between the control events, voicing onsets
and note changes, and the audio's onsets at 10 ms; vibrato is deliberately not an event), and the pitch
error of the output against the control curve.

What happens then: the failing span is regenerated through the editing path with more steps; the sketch
fallback is coherent with the control curve by construction.

### 12.3 "One-block stale indexing": the trunk cannot react mid-block

What is true: the index strand chooses landmarks at block boundaries from the previous block's end. In a
streaming language model that is a one-block lag. In an offline singing model it is a choice, and the
wrong one, because the whole song is known in advance.

What was built:

* **Look-ahead conditioning** (`lookahead_frames = 8`, one block): the trunk's input at frame *t* also
  carries the source and noise streams at *t + 8*. The index decision at a block boundary is made with
  the *next* block's pitch, breath and energy already in hand: the index is one block early, not one
  block stale. The local strand covers the inside of the block as before.
* **An event track** (`event_features`): beat phase, downbeat, section change and loudness surge from the
  song analysis, fed for the current frame and one block ahead. The drop, the pivot and the sudden entry
  are in the conductor's plan before a note is rendered; the trunk is told.
* **Sway sampling and adaptive steps**: the flow's time grid bends towards *t = 0*, where structure is
  decided, and sampling stops once the velocity field has settled (`adaptive=True`), so the budget goes to
  the hard spans.
* **Classifier-free guidance** on the voice and the sliders (`cfg_dropout = 0.1` in training, `guidance`
  at inference): sharper identity and control when a take comes out vague.

### 12.4 "No robotic sound": the humanizer and the ear for it

A synthesizer gives itself away in the pitch curve before anything else. `humanize` renders a note list
the way a larynx does (portamento with an S-shaped glide and overshoot, preparation from below,
vibrato that starts late, ramps in, drifts and grows, a slow wander and a fine jitter, releases that fall
away, attacks and phrase arches in loudness, a breath before each phrase, onsets never exactly on the
grid), at 100 Hz, with named styles (`pop`, `soul`, `classical`, `reggae`, `ethereal`, `aggressive`) and a
seed per singer. The conductor now renders through it by default and picks the style from the song's
vibe cue. `robotic_score` is the ear for the same tells (fine fluctuation on held notes, constancy of the
vibrato extent, instantaneous jumps instead of glides); on the test curves a machine curve scores above
0.5 and the humanized one below 0.1.

### 12.5 The loop (`failsafe.synthesize_with_gates`)

```
generate (steps, guidance, seed)
  -> listen: artifacts, pitch error, voice similarity, sync lag, level
  -> ok? ship
  -> local failure (clicks, dropouts, a smeared onset)? regenerate that span only, through the editing path
  -> otherwise: steps x2, guidance +0.5, new seed, again (up to max_rounds)
  -> still smeared consonants or air? transplant the source's unvoiced high band
  -> glitch repair, then listen again
  -> still failing any sound gate? render the span from the source-filter sketch (it cannot phase or glitch)
  -> still failing, and this is a conversion? ship the source vocal unchanged and say so
  -> limiter, and a report that says which rung was reached and why
```

Nothing that fails its gates is shipped as it is. An undertrained model produces noise; the loop's last rungs
turn that into either a physically coherent sketch of the planned voice or, for a conversion, the original
voice untouched, with the report naming the failure. That is the guarantee against "weird sounds": not
that the model cannot fail, but that a failure never reaches the listener as noise.

The report is attached to every conversion (`Converter.last_report`), printed by the molab `eval` stage per
held-out clip (pass rate, rounds, fallback rate, buzz, HNR, lag, robotic score alongside pitch error and
similarity), and is what a listening test should be read against.

### 12.6 What this does and does not claim

Each mechanism is implemented, runs on a CPU at toy scale, and is tested for the property it was built
for (phase-true oscillator, aliasing excluded, detectors that fire on injected buzz, smear, lag and machine
pitch, a loop that escalates and falls back without ever returning a non-finite sample). None of it has
been trained at size, and "bulletproof" is a claim only a listening test on a trained model can make. What
can be said is that every named failure mode now has a mechanism against it, a detector for it, and a
fallback that is coherent by construction, which is more than a one-shot generator can say.

---

## 13. Hardening, round two (2.2): the production failure modes

Five more ways it fails in the real world were named, and each is right. The same discipline applies:
a mechanism against it, a detector for it, a fallback that is correct by construction.

### 13.1 Alignment drift on long tracks

**What is true.** A 5 ms error per chunk, accumulated across a five-minute track, is a quarter beat by the
last chorus; sub-frame F0 and a monotonic prior do not help if the clock itself drifts.

**What was built** (`helix_lm.music.longform`). Nothing accumulates: frame *i* is the samples
`[i*hop, (i+1)*hop)` of the whole track for the codec frames, the F0 curve, the durations and the output,
and every chunk is pasted back at its absolute position (`render_long`). Chunk edges snap to beats
(`plan_chunks`) and overlaps are crossfaded with raised cosines; the alignment prior is re-normalized
inside each chunk, so an error cannot be carried forward. The refiner's oscillator accumulates phase in
float64 and wraps it. Drift is **measured** (`drift_curve`: the sync lag in 20 s windows; `drift_rate`:
its slope in ms per minute and the constant offset) and a measured slope is cancelled by `time_warp` on
the controls before the affected chunks are regenerated. `Converter.convert` switches to this path above
30 s and reports the measured drift with every long conversion.

### 13.2 Extreme formant stretching

**What is true.** A tract does not scale with the pitch; a baritone pushed two octaves up through a
formant-invariant model is a hollow, resonance-less sound, because physics has nothing to offer there.

**What was built** (`helix_lm.music.register`). The reference voice's **tract scale** is measured from its
first three formants (LPC); its **comfortable range** from its F0 distribution. `register_plan` says how far
the melody leaves that range, which register the voice will be in there (chest, head, falsetto, whistle,
beyond physics), what the plan should do (sing as written; F1 tunes to F0 on the top notes, Joliveau et
al. 2004; move the top line down an octave; compress), and the **bounded formant ratio** the model may
apply: a quarter of the pitch excursion in log terms, capped at the 15-20 % a real tract spans. The model
warps its sketched envelope by that ratio (`warp_envelope` inside `TriStreamForSinging.sketch`), the swap
pipeline logs the register verdict, and `hollow_score` detects the failure when a conversion was pushed
past the limit anyway (F1-region deficit against the reference, flat formant contrast). Two octaves up from
a baritone is reported as "beyond physics" with the melody moved; it is not pretended.

### 13.3 Air above the codec's Nyquist

**What is true.** A 24 kHz pipeline has nothing above 12 kHz, whatever the frame rate; the air of a
sibilant and the breath of a close microphone are there, and a studio monitor shows their absence.

**What was built** (`helix_lm.audio.refiner.AirBandExtension`). The body is taken from 24 to 48 kHz and the
top band is filled with shaped noise whose per-band gains are predicted from the body's spectrum and
whose time envelope follows the 4-11 kHz band (sibilance drives air): spectral band replication with the
gains learned from 48 kHz recordings instead of transmitted. `air_report` measures the missing air in dB
against a reference and `pre_echo_score` the backward smear of transients that is the "mp3" sound; both
join the artifact report at 44.1 kHz and above. For conversion the source vocal's own air is transplanted
where it exists (`transient_transplant` with a higher cutoff), because unvoiced air carries almost no identity.

### 13.4 Out-of-distribution audio and separator residue

**What is true.** Development audio is dry stems; user audio is rooms, noise, rips, clipping and
phase-cancelled separator output, and a refiner will sharpen the damage with the voice.

**What was built** (`helix_lm.music.intake`). `assess_input` measures bandwidth, noise floor, clipping,
room T60, codec holes and summarizes them as a quality in [0, 1]; `clean_input` runs only the steps that
measurement calls for (declipping, click repair, spectral-gate denoising from the signal's own quiet
frames, Lebart late-reverb suppression) and records each; `separation_sanity` catches phase-cancelled
residue (negative vocal/instrumental correlation in the voice band) and invented energy. The quality
travels with the batch as a **condition** (`quality_in` in the filter stream), so the model is told the
input is dirty rather than left to imitate the dirt, and it scales the refiner's residual path (`trust`),
so a rough input gets the physical paths and the codec but not an amplifier. Training sees the same
world: `augment` now adds codec holes, a noise floor and anti-phase separator residue to its rooms,
echoes, muffles and loud instrumentals.

### 13.5 Zero-shot reference contamination

**What is true.** A ten-second reference with a chorus behind it, a bathroom around it or a shout in it
becomes, through a pooled embedding, the singer's "permanent" timbre.

**What was built** (`intake.reference_embedding`). The reference is cleaned, cut into one-second windows,
and windows that are whispered or silent (little voicing), shouted (loud and bright well above the clip's
own norm) or too quiet are dropped; the rest are embedded one by one and combined by a **trimmed mean**
around the medoid, so one window cannot steer the voice. The report lists what was dropped and the
**contamination**: how far the naive pooled embedding sat from the robust one; the swap pipeline warns
when it is large. `condition_invariance_loss` trains the speaker encoder so that a clip and its augmented
twin (room, noise, music, band limit) embed the same and different voices do not. `Converter.embed` uses
the robust path by default.

### 13.6 Still not claimed

Every mechanism above runs and is tested at toy scale on a CPU (`tests/test_hardening2.py`). The
formant estimates are the phonetics recipe, good to a few percent on clean vowels and worse on dense
mixes; the intake's cleaners are classical and will not rescue a 32 kbps rip; the air band needs 48 kHz
training data you supply; and the drift controller corrects a measured slope, not an unmeasurable one.
What is claimed is narrower and true: each named failure now has a measurement, a mechanism and a
fallback, and the system reports which of them it used.

---

## 14. Hardening, round three (2.3): the traps in training

### 14.1 The melisma trap

A spoken syllable is short; a sung vowel can last four seconds under a run with vibrato. A rigid monotonic
prior would hurry it. The prior is now **sustain-aware**: `sustain_profile` reads the source stream and
measures how long the current pitch has been held (voiced, under half a semitone of motion per frame);
the alignment prior's width grows with it, up to four times (`sustain_sigma_gain = 3`), so a frame deep in
a held vowel may attend to that vowel's phoneme however far its centre is, while moving syllables keep the
narrow prior. Durations come from the data in training (melismas included) and from the duration head at
inference, fitted to the clip. The spoken domain also carries half the loss weight, so the duration head is
not a speech-pacing head.

### 14.2 Codebook starvation on the high register

A quantizer trained mostly on speech spends its codes between 300 Hz and 4 kHz. Three measures: clips
whose F0 reaches 500 Hz get a **fixed share of every codec batch** (`--high-register-share 0.25`); a
**high-band loss** above 6 kHz (weight 2) joins the codec's losses; and the **codebook audit**
(`codebook_usage_by_register`) runs every 2,000 steps on a fixed high-register and a fixed low-register
audit set, logs the share of codes each tier uses on each, writes `codec/audit.json` (pushed with the
checkpoints) and flags starvation when any upper tier uses under half as many codes on the high register
as on the low. If the flag shows, raise the share or the loss weight; the number is the evidence, not the hope.

### 14.3 The noise-floor shortcut

The singing sets are dry studio stems; Emilia is the wild. Any discriminator or encoder could learn
"clean means sung". So no domain is clean: every training loop (codec, refiner, TriStream) passes a clip
through `augment` with probability `--augment-prob 0.5`, which now includes a **per-band synthetic room**
(`synthetic_room`: random decays with highs dying faster, pre-delay, wet mix) and a **random EQ**
(`random_eq`: tilt up to 6 dB per octave and one peaking band) besides the echoes, muffles, noise floors,
codec holes, loud instrumentals and separator residue it already had. For TriStream the augmented copy is
the **input** and the dry take stays the **target** (`batch["target_frames"]`), so the model learns to
listen through a room, never to paint one.

### 14.4 The formant wall

A baritone sent up to a falsetto hook crosses a register boundary, and a formant move taken as a step at
that boundary is a click. The formant move is now a **per-frame curve** (`tract_ratio_curve`): nothing
inside the voice's own range, a sigmoid ramp over three semitones past its top, a quarter of the excess in
log terms, capped at 1.2, held through unvoiced gaps and low-passed over 150 ms; `warp_envelope` applies it
frame by frame, and the converter carries it through long-form chunks. In training a **formant smoothness
loss** (weight 0.02) penalizes envelope jumps between frames of a held pitch. `register_break_report`
checks every boundary crossing of an output for a level jump over 12 dB or a click within 100 ms and the
molab `eval` reports `register_pops_per_minute`.

### 14.5 Index staleness at the drop

The one-block look-ahead (section 12.3) is always on. On top of it, the song-event track now switches on a
**two-block look-ahead** (`ahead2`) in the frames leading up to a downbeat or a section change: the trunk's
input carries the source and noise streams from two blocks ahead exactly where a drop, a key change or an
ad-lib on the one is coming, so the index decision at the boundary is made with the drop in hand. The local
strand covers the inside of the blocks as before. In long-form conversion the chunk edges snap to the
song's transitions (`transition_frames`: section starts and downbeats with a loudness surge), so the first
block after a transition is computed from the transition itself, never from the intro's context.

### 14.6 Measured here

Each mechanism is tested in `tests/test_hardening3.py`: the prior widens on held notes and not on moving
lines; the codebook audit returns per-tier usage and a starvation flag; the augmentation emits rooms and EQ
and the model trains with a dirty input against a dry target; the formant curve has no step larger than
0.02 and the pop detector catches a click at the crossing; the transition anchors land on chunk edges and
the extra look-ahead changes only the frames before the drop.

## 15. The check before a B300 run (2.6.1)

Before a paid run on one B300 (24 CPU cores, 346 GB RAM, 512 GB disk) the program was read line by line, run on
real recordings for the first time, and its download sites were tested live. This section says what was found,
what changed, and what is still untested.

### 15.1 What was wrong

1. **Almost no real recording passed the dryness check.** The check timed how long the band above 2 kHz took to
   fall 20 dB after each onset. A held note does not fall after its onset, so singing and speech read as one to
   four seconds of room. On real data: 3 of 48 VocalSet takes accepted, 0 of 240 Emilia clips. The made-up test
   voices passed, which is why no test saw it. The singing model trains on accepted clips only, so a run would
   have trained on a few minutes of audio while the log reported hundreds of hours prepared.
   `analysis.decay_fall` now measures the level lost in the 100 ms after the voice really stops (held for
   80 ms, then at least 6 dB lower for 200 ms). On the same real clips: 47 of 48 VocalSet takes and 240 of 240
   Emilia clips read as dry (median 0.19 s and 0.18 s). Put through simulated rooms, the measure reads 0.30 s
   for a 0.3 s room, 0.58 s for 0.6 s, 0.9 s for 1 s and 1.2 s for 1.5 s. VocalSet was recorded in a booth:
   its room is measured and written in the tags, but never a reason to turn a take away. A clip with no stop
   in it cannot be measured and is kept. A source with under half its clips accepted is said loudly, with the
   reasons, and a run with no accepted clip stops.
2. **Training did not teach conversion.** `Converter` masks every frame and gives the model the pitch, the
   energy, the content codes of the input and a voice from a reference. Training masked 10 to 50 % of a clip,
   never passed the content codes, and took the voice from the clip itself. The content table was never
   trained and the all-masked case never seen. Now 60 % of the batches (`--convert-share`) are conversion
   lessons: all frames masked, content codes from what the model hears, the input played up to 20 % faster or
   slower so its pitch and formants are another singer's (`--timbre-shift`), and the voice from another clip of
   the same singer. The rest are editing lessons as before, with the content codes. The technique tag
   (VocalSet's belt, breathy, vibrato, straight) and the input quality are passed too, because the conductor
   and the intake pass them at inference. This is the standard recipe for voice conversion, but it has not
   been trained here yet: the first run is the test of it.
3. **Two sets were not CC BY.** Zenodo lists Dagstuhl ChoirSet as CC BY-NC-SA 4.0 and ESMUC as CC BY-NC 4.0.
   They are fetched and trained on only with `--train-on-noncommercial`. The licence each publisher states is
   read at download time, and a set that turns out non-commercial or no-derivatives is refused.
4. **The preflight did not exist.** With no GPU visible the stages trained on the CPU without a word. `HF_HOME`
   was set after the Hub library had read it. The speech archives were assumed to hold 50 h (one holds 68 h)
   and were fetched one call at a time, each call listing the whole dataset.

Smaller ones: singer numbers depended on the order files were read in (now from the name); the codec and
refiner checkpoints held no optimizer state, so a resume started with cold moments; an out-of-memory error
left the batch referenced; a rate-limit answer from Zenodo (429) counted as a failed attempt.

### 15.2 The preflight (`--stage check`, first in `all`)

It takes about three minutes and stops the run, with what to do, when something is wrong:

* a GPU is visible, and a bf16 step with fused AdamW, the FFT and STFT, the batch augmentation and the pitch
  tracker run on it (an old PyTorch on a new card fails here, not an hour in);
* CPU cores, RAM, shared memory and free disk against what the run fills;
* MP3 is read (the speech clips are MP3);
* the token is valid, writes to the repo (one small marker file), and reads the gated speech data: the first
  archive is fetched, timed and kept for the data stage;
* each singing set's download route answers and its licence is the expected one;
* **the rehearsal**: every training stage for a few seconds on made-up voices in a scratch folder, the model at
  its real size, the discriminators on from the first step, a save, and a resume from that save.

`--no-check` skips it, `--no-rehearsal` skips the last part, `--allow-cpu` lets a test run without a GPU.

### 15.3 Using the whole machine

A B300 with 24 CPU cores is short of CPU, not of GPU. One core augments a clip in 16 to 39 ms and tracks its
pitch in 18 ms, so 22 workers built about 1,000 to 1,700 clips a second and a large card waited. Now the
workers only read and cut. The rooms, echoes, EQ, band limits, codec holes and noise are made for the whole
batch on the GPU (`regularize.augment_batch`: one multiplication in the frequency domain), and the refiner's
100 Hz pitch track is made there too. Workers that only read files run well as threads, so a container with a
small `/dev/shm` no longer loses speed. AdamW uses its fused kernel. The batch grows by doubling while clips a
second rise by more than 8 %, as before: the log line "GPU waited for data" should now stay near 0 %. Hub
transfers use the fast path (`HF_XET_HIGH_PERFORMANCE`: 145 MB/s here against 14 MB/s on one connection), all
speech archives come in one call, and pushes run in the background so training does not wait for an upload.

### 15.4 Fail-safes

* **A loss that is not a number**: the step is skipped, weights and optimizer untouched. After 10 in a row the
  stage leaves bf16 for full precision; after 20 it stops and restarts from the last checkpoint. Weights are
  checked before every save, so a checkpoint is always one a run can go on from.
* **Backups**: beside each checkpoint an earlier one (`*.backup.pt`), replaced when it is two training hours
  behind. A file that does not load is set aside and the backup takes its place. Both are on the Hub.
* **Pushes**: after each push the sizes on the Hub are compared with the disk before the history is squashed.
  A push on the schedule reads hard links, so training can replace a file while it is uploading.
* **Stops**: SIGTERM or one Ctrl-C ends the step, saves and pushes; a second one stops at once. Checkpoints
  every 20 minutes, so a machine that dies loses at most that.
* **Disk**: a save that would not fit is refused before it is written.
* **Out of memory**: the batch goes back to the last size that fit, and the references are dropped first.

### 15.5 What was tested, and what was not

Tested here, on a CPU machine with the real token:

* every download site, live: the Zenodo API and both download routes for each record, the Hugging Face dataset
  (gated; one whole 1.09 GB archive fetched at 145 MB/s, unpacked to 25,482 clips of 820 speakers, 68.1 h),
  the HT-Demucs weights, PyPI;
* the prepare, codec, refiner, train and eval stages on real audio: 48 VocalSet takes pulled from the Zenodo
  archive by range requests and 240 Emilia clips, with bf16 forced on the CPU;
* the preflight and its rehearsal, a resume in every training stage, the late paths (discriminators on, the
  lowered waveform weight, codebook audits);
* 61 tests for the program, among them the dryness measure against simulated rooms, the backup and the
  fallback load, the checked and the background push, the stop signal, and the refusal of a machine without
  a GPU.

Not tested: **anything on a GPU.** There is none here. The code is the same on both devices and the preflight
runs it on the card first, so an error only a GPU shows should stop the run in its first minutes instead of
costing hours, but that is a safeguard, not a result. Not measured: the speed on a B300, and how good the
model is after training. The write to the model repo was not exercised from here, on purpose; the preflight
does it on the first run.

## 16. Engineering in place of data (2.6.2)

The open singing data is about ten hours, and code cannot turn ten hours into a thousand. What code can do
is make each training step ask for more of the right things, and make conversion use the model better. This
section goes through the weak spots one by one. Everything here runs and is tested for being correct (shapes,
finite losses, gradients, a rehearsal of every stage); **none of it has been measured on a trained model**,
because none exists yet. The benchmark at the end of the first run is the first measurement.

### 16.1 Voice likeness

* **A voice prompt** (`--prompt-share 0.7`, `--prompt-seconds 4`). In most conversion lessons four seconds of
  another take of the singer are laid before the clip and never masked. The model reads the voice from real
  frames of it and carries it into the clip, as Voicebox and F5-TTS do; one embedding vector cannot hold a
  voice as well. The model does this inside (`TriStreamForSinging._with_prompt`), so the fail-safe loop and
  the editor see no change. `Converter.voice_prompt` picks the stretch of the reference with the most sung
  frames.
* **A lesson for the speaker encoder** (`--contrast-weight`). The voice read from the reference must be nearer
  to the voice read from the clip than to any other singer's in the batch (`voice_contrast`). Before, the
  encoder was trained only through what the model did with its output.
* **The voice is checked** (`--voice-weight`). The frames a step would produce are read by the speaker encoder,
  with its weights held still, and must sound like the voice shown.
* **New singers** (`--transpose-share 0.35`). A batch is played up to 15 % faster or 8 % slower, target,
  reference and pitch track together (`shift_timbre`, exact band-limited resampling). That is a new singer in
  another register, the way speaker recognition multiplies its speakers.

### 16.2 Words

* **The content is checked** (`--content-weight`). The frames a step would produce are read back through the
  codec's first codebook (`semantic_logits`) and must give the content codes of the target.
* **A teacher for the content codes** (`--teacher auto`). A frozen HuBERT (base, Apache-2.0) tells the codec's
  first codebook what is being said, as Mimi and SpeechTokenizer do. It is used in training only. Without
  `transformers` or `torchaudio` the codec trains without it and says so.
* **The same words in another voice** (`--invariance-weight`). A clip played faster or slower is encoded again
  and must read as the codes of the clip itself. What stays in the first codebook is what was said.

### 16.3 Consonants and breath

* `onset_loss` in the codec (`--onset-weight`): the log-spectrum error on 10 ms windows, each frame weighted
  by how much the target rises in it, up to eight times.
* In the model, a loud frame without pitch counts double (`--consonant-weight`).

### 16.4 High notes

Transposition (16.1) gives the top register clips it did not have. The codec is trained on transposed
clips too, next to its fixed share of high-register files.

### 16.5 Leftovers of music

`music_bleed` makes a backing-track residue from nothing: a chord with harmonics under slow swells and noise
hits on a beat, dulled, 8 to 22 dB under the voice. It is one more thing `augment_batch` may put on what the
model hears, so no music is needed to teach singing through leftovers.

### 16.6 Getting more out of the hours

* **Learning rate**: a warm-up of 1,000 steps, then a cosine down to a tenth as the stage's hours run out
  (`--warmup-steps`, `--lr-floor`), in all three training stages.
* **Averaged weights**: an exponential moving average of the model and the speaker encoder is saved beside the
  trained weights, and eval and conversion use it.
* **Flow times** are drawn near the middle of the path (logit-normal), where the field is hardest.
* **Batch size**: a doubling is kept only when it gives 30 % more clips a second (`--batch-gain`), because a
  doubling also halves the steps in an hour. Before, 8 % was enough.
* **At conversion**: three tries from different noise, judged before decoding by voice likeness and content
  agreement; the best is kept (`Converter.best_of`).

### 16.7 Two errors only a GPU would have shown

Found by forcing bf16 on the CPU for hundreds of steps. Under bf16 the quantizer's restart of a dead code
wrote bf16 values into its float codebook, which is an error: the codec stage would have stopped at its first
dead code on the card. And the search for the nearest code ran in bf16, which cannot tell 2,048 codes on a
unit sphere apart, and at times gave gradients that were not numbers. The quantizer and the content reading
now always run in full precision.

A third one, in the fail-safes of 2.6.1: while a checkpoint became its own backup it was missing for an
instant, and a push in the background that fell in that instant failed and waited for the next checkpoint.
The backup is now made as a second name for the file, which is never missing.

### 16.8 What is still out of reach

Styles the data does not hold (pop, rap, rough voices) are helped by transposition and by the speech data,
not solved. Only recordings in those styles fix that: the `uploads` folder is the place for them. And a model
of this size trained for forty hours from nothing should not be expected to pass systems trained on
thousands of hours. These changes raise the odds of a good first model; they do not promise one.


## 17. Pretrained parts in place of a codec trained in the run (2.7)

Until 2.6 a run trained three things from nothing: a codec, a refiner and the singing model. The codec took
about half of the GPU hours, and how a consonant, a breath or a belted note came out depended on what those
hours and ten hours of singing could teach a waveform codec with a discriminator. That was the weakest link,
and the one most likely to fail quietly: a codec that is a little metallic makes everything after it a little
metallic.

2.7 adds a second backend that trains no codec at all (`--backend pretrained`; `BACKEND` in the cell). The
first one is still there (`--backend own`), and a run that has started keeps the one it began with. As in
section 16, everything here runs and is tested for being correct; **none of it has been measured on a trained
model**.

### 17.1 The pretrained backend

`helix_lm.audio.pretrained.MelCodec` answers the calls the codec answered, with parts trained elsewhere:

* **Frames** are a log-mel spectrogram: 100 bands, 93.75 frames a second at 24 kHz, brought to zero mean and
  unit spread with the mean and spread of the run's own audio. A frame is 10.7 ms where the codec's was
  40 ms. Flow models over mel frames are what the zero-shot systems with the best likeness use (Voicebox,
  F5-TTS, Seed-VC).
* **Sound** comes from BigVGAN v2 (`audio/vocoder.py`; NVIDIA, MIT): the 24 kHz, 100-band generator, written
  out for inference with the weight normalization multiplied out, 112M weights. On twelve real VocalSet takes
  on the CPU, copy-synthesis (sound to mel to sound) kept the pitch within 4.5 cents at the median (6.4 at
  worst) and the voicing on every frame.
* **Content codes** come from HuBERT base (`audio/content.py`; Meta, Apache-2.0): nine of its twelve layers,
  written out for inference with the names of the released file, so nothing of `transformers` or `torchaudio`
  is needed. Against the reference implementation on real singing the features differ by 3 parts in a
  million. A k-means with a spread-out start cuts them into 2,048 units, fitted on the run's own audio (half
  sung, half spoken) by the codec stage, which now takes minutes.
* **A reader** (`FrameReader`, 5M weights) is trained beside the singing model on real frames. It reads the
  unit and the pitch back from frames, so the checks of section 16 work on mel frames too, and a third check
  joins them (17.4).

The codec file of such a run (`codec/codec.pt`, about 0.75 GB) holds the vocoder, the content model's nine
layers and the units. A model can be used later without fetching anything. No refiner is trained: there is
nothing for it to put back.

The codec's and the refiner's hours go to the singing model. With `GPU_HOURS = 40` that is about 36 hours of
training in place of 16.

### 17.2 One place that makes the model's inputs

Training, evaluation and conversion each built the model's inputs themselves, and twice they drifted apart.
`helix_lm.music.inputs` now makes them for all three:

* **Pitch on the codec's own frames.** The pitch is tracked on the GPU, in the training loop, at the codec's
  frame rate. Before, a track prepared at 25 frames a second was read as if it were at the codec's rate,
  which was only right at 25. An octave slip of a frame or two is put back (`mend_octaves`); a real leap stays.
* **A melody from elsewhere** (25 frames a second, after its range was moved) is brought to the codec's frames
  without the in-between pitches a plain interpolation sings at every onset (`resample_pitch`). In a voice
  swap the pitch is tracked again at the codec's rate, and the moves made to the melody are laid on it.
* **One level.** The vocoder was taught on clips at full level, and a model taught on clips at their own level
  learns which corpus a clip is from by how loud it is. With the pretrained backend every training clip is
  brought to a peak of its own between 0.3 and 0.95. At conversion the vocal is brought to one level for the
  whole track, and the result is given back at the vocal's own level.

### 17.3 Two leaks closed

* **The noise stream.** It read 32 projections of the whole input frame. Most of the input's spectrum, and
  with it the input singer's voice, went around the content codes into the model. In a conversion that is a
  leak from the voice to be replaced. In an edit it let the model copy the span it was asked to fill in. It
  now reads four measurements of the sound (`measured_noise`): how far a frame is from periodic, the share of
  its power above 4 kHz, the flatness of its spectrum and the level of its top band. That is where a breath,
  an /s/ or a /t/ sits and how strong it is, and next to nothing about whose voice it is.
* **Guidance.** A share of the rows had the speaker vector dropped, so that guidance could compare "with the
  voice" and "without". The voice prompt stayed in both, and the prompt is where most of the likeness comes
  from: guidance could not sharpen it. Those rows now lose the prompt too (`_hide_prompt`), and conversion
  uses a guidance of 2.

A model of 2.6 keeps its old inputs: the model's configuration says which recipe it was taught with
(`noise_input`, `guide_prompt`, `level_peak`, `trunk_block`), and the code reads it from there.

### 17.4 What the freed hours are spent on

With no codec to train, the GPU hours are many times what the singing data needs: the model passes over the
same few hours of singing thousands of times. The danger moves from "too few steps" to "too many". So:

* **A score on singers that are never taught**, every twenty minutes: the averaged model on fixed held-out
  clips with fixed noise, sung and spoken apart. The best one by the sung score is kept as `best.pt`, and
  evaluation, the benchmark and conversion use it. If the score stays more than 2 % past its best for six
  hours of training, the stage ends early and says how many hours it did not use (`--patience-hours 0` trains
  to the end). The model is then the one from before it started to learn its clips by heart. The sung clips
  of that score are VocalSet's five benchmark singers. The model is never trained on them, but the checkpoint
  is chosen by them, so the benchmark's numbers for those singers lean a little in the model's favour.
* **Dropout** of 0.1 in the model's encoders (`--dropout`).
* **More speech** (300 hours where 150 were fetched), because voices and words come from speech, and a fifth
  of every batch stays spoken to the end.
* **The words in another voice** (`--cycle-share`). From 30 % of the hours on, in a quarter of the conversion
  batches, the averaged model sings some of the clips in the voice of another singer of the batch. That is
  turned into sound and heard by the content model, and those content codes are what the model is given. Its
  target is still the real clip. The speed change of the usual lesson only makes the same singer smaller or
  larger; this is a different voice altogether, so what the units still carry of the singer stops helping. A
  rendition that lost the words is not used: it must keep at least half as many content codes as the same
  clip merely played at another speed keeps (and never fewer than one in twenty), a measure that sets itself
  whatever the number of units.
* **The pitch is checked** (`--pitch-weight`). The frames a step would produce are read by the reader and
  must be at the pitch that was asked for, next to the checks of content and voice. All three now start at
  zero and grow over the first 2,000 steps, while the readers learn.
* **A prompt of its own length** each time, from half to all of the four seconds: a reference in use is as
  long as it is.
* **The trunk's block** follows the frame rate (32 frames at 93.75 a second), so it covers the same third of a
  second it covered at 25.

### 17.5 The check before the run

The preflight fetches the pretrained parts and runs them once on the card (frames, units in bf16, the reader,
sound). The rehearsal runs the backend the run will use, makes its first steps one of each lesson (a
conversion with a prompt, transposed, heard in another voice; an edit), scores, saves, resumes, and then
converts a made-up clip with what it just trained, through the same code a finished model is used with.

### 17.6 The gates, held against real singing

A vocoder that reproduces real singing made a test possible that could not be run before: send real takes
through the vocoder and back, which is what a perfect model would produce, and put the result to the
fail-safe loop's gates. A perfect model must pass. On 24 real VocalSet takes it did not:

* **The pitch gate failed 12 of 24.** It was one number, the RMSE in cents against the pitch asked for, with a
  limit of 60. A pitch tracker slips an octave for a frame or two on a breathy or creaky note, and one frame
  1,200 cents off among 500 is 54 cents of RMSE by itself. The median error on every one of those takes was
  2 to 7 cents. The gate now counts the two apart (`pitch_errors`): the RMSE over the frames within 300 cents
  (5 to 22 cents on these takes; limit 60) and the share of frames further off (0 to 3.7 %; limit 10 %). A
  model that is out of tune fails the first, one that sings other notes fails the second, and a tracker's
  slips fail neither.
* **The buzz detector failed 8 of 24, all of them men.** It looks for a beat in the level at the frame rate. At
  25 frames a second no sung pitch is near that. At 93.75 a baritone's own pitch is, and it read as buzz. A
  take whose pitch sits on the frame rate is no longer measured for it.
* **Lip trills, straight tones and hard onsets** fail the coherence, robotic and click detectors as
  recordings. In a conversion the loop now measures the vocal that is being converted once, and a detector
  the vocal itself fails as badly is not held against the output (`artifacts.as_bad`).

Every one of these would have ended the same way: a good output judged bad, more steps and more guidance
spent on it, and at last the unconverted vocal handed back in its place. After the three changes all 24 pass.
The gates are still calibrated on 24 takes of one corpus; rough voices and other styles may show more.

One more fault of the same kind, found by reading and not by measuring. The model's encoders add a learned
vector for each position in the sequence. Training showed them 12 s clips with a prompt in front. A long
track was converted 30 s at a time, so from the thirteenth second of every chunk the model read positions it
had never been taught. The model's configuration now records the length of its training clips, and the
converter never cuts a chunk longer than that (`conversion.chunk_for`; 12 s for a checkpoint of 2.6).

### 17.7 What was tested, and what was not

Tested here, on the CPU: 42 new tests, 41 of them on small stand-in networks (nothing is downloaded) and one
on the published weights against the reference implementation; the gates on real takes sent through the
vocoder; the rehearsal with both backends and bf16 forced; the whole program from prepare through evaluation
and the benchmark with real VocalSet takes; and a seven-minute training of a tiny model on those takes with
the published weights, in which the reader went from 8 % to 48 % of units read right in 60 steps and the
scores on held-out singers fell (flow 2.21 to 2.07, content 0.51 to 0.47, pitch 0.52 to 0.38). That shows the
new signals teach; it says nothing about how good a full model gets.

Not tested: anything on a GPU. And nothing here says how good a trained model is. A vocoder trained at scale
removes one way for the run to fail; it does not add singing data. The honest limits of section 16.8 stand.

## 18. The hard kinds of singing, and voices far apart (2.8)

2.7 ended on a warning: the model may still slip on belting, rapid runs and heavy vibrato. That was a guess.
For 2.8 the slips were looked for on real takes before anything was changed: 47 takes from VocalSet of the
kinds that are hard (belting, vibrato, trills, trillo, fast runs loud and soft, messa di voce, straight tones),
each sent through the pitch tracker, the vocoder, the content units and the gates as a perfect model would
send it. Two requests came on the way: a published converter as a teacher, and a conversion between voices
that are far apart, a soprano's song in a low man's voice shown by four seconds of speech, with harmonies
stacked under the lead. At the end the whole program was run on the CPU with the published weights
themselves, and that run found more (18.7).

### 18.1 What was found

| where | what was wrong | how it showed |
|---|---|---|
| pitch tracker | the frame was centred, and not the stretch it compares | the pitch reported was 9 ms old: a vibrato of 200 cents at 7.5 Hz read 58 cents wrong, a run a frame late |
| pitch tracker | a period was taken as soon as its dip was deep enough | a voice with one strong harmonic read an octave or a twelfth up for whole notes: a man's scale on "u" in a fifth of its frames |
| pitch tracker | nothing above 1100 Hz; each frame chose alone | every frame of a held 1400 Hz wrong; octave slips on breathy notes and under a second voice |
| gates | the buzz detector read folded pitch as frame-rate buzz | a faithful copy of 6 of 47 real takes refused; 14 takes of men not measured at all |
| gates | a note counted as held when two neighbouring frames agreed, under a window eight frames long | fast runs and trills read as flicker |
| gates | an output was excused only when the reference failed outright | a copy 0.5 dB on the wrong side of a line refused (4 takes) |
| gates | the pitch gate compared the frames in which both the sound and the melody have a pitch | a sound that has lost its pitch altogether had no frame to be wrong in, and passed |
| model inputs | technique, accent and quality are given with every training clip, and were left out by conversion, by evaluation and by the score that picks `best.pt` | the model ran with two of its inputs missing whenever it was used |
| lesson in another voice | a rendition was kept when enough of its content codes were the clip's own | the codes know the singer (18.4): the renditions kept were the ones whose voice had not changed |
| range | a melody out of the reference's range was squeezed towards its middle; the range was read from the reference's own pitch | another tune; and a spoken reference gave a range a fifth wide at the bottom of the voice |
| noise stream | it measures the breath of the vocal it is given | an airy singer converted into any voice came out airy |
| training data | VocalSet's spoken takes (each singer reads the words of the songs) were prepared and drawn as singing | speech taught as song; the one recording of a voice speaking beside the same voice singing was not used for that |
| evaluation | it took the first fifty held-out clips in the order of the files | one singer's arpeggios; a slip on a belt or a fast run never reached the numbers |
| evaluation | it scored what the fail-safe loop hands over, and the loop hands back the take when the model fails its gates | a model trained for 35 steps read as perfect: pitch 0 cents, every clip passed |
| rehearsal | a stage whose one step was skipped read as a stage that cannot train; the evaluation was not rehearsed | a healthy machine failed the check one time in many; an error in the last stage would have shown after the last hour |

### 18.2 The pitch tracker

YIN compares a stretch of the sound with the stretch one period later. The frame was centred on its 40 ms of
samples, but what is compared lies in the first `20 ms + period` of them, so the value belonged to a moment
before the frame's middle: about 9 ms for a soprano. The tracker (`helix_lm/audio/yin.py`) now works in three
steps:

1. YIN as before, with frames timed for a middle pitch, keeping the five deepest dips of every frame;
2. one dip is picked for each frame along the whole clip at once (below);
3. the period is measured again around the chosen one, on about three periods centred on the frame's own time.

**Which dip.** A sound that repeats every T also repeats every 2T, so a dip is never alone, and YIN's rule is to
take the shortest period whose dip is deep enough. That rule fails on a voice with one strong harmonic. A man
singing "u" has the vowel's resonance on his second harmonic; a belt has it there by design. Half the period
then explains nearly all of the sound, its dip is under the threshold, and the note is read an octave up. On
VocalSet this is not rare: a man's scale on "u" (`m4_scales_straight_u`) was read an octave up in 124 of 580
voiced frames, a trill on "o" at each of its upper notes, where the fundamental is 30 dB under the second
harmonic. What tells the two periods apart is what the shorter one leaves unexplained: the other harmonics are
still there, 15 to 20 dB down, and its dip is that much shallower than the dip at the true period. A period
that is merely twice too long fits no better than the right one. So the path's cost for a dip is

* what it lacks in depth;
* six times whatever it is shallower by than the deepest dip of the frame, past a small allowance (0.02, more
  in a breathy frame, where dips differ by chance);
* a little for being longer than the frame's shortest candidate, so that between two periods that fit alike
  the shorter one is taken, and a leap up an octave is followed at once;
* 0.4 when nothing sounds at its own frequency (40 dB under the frame's loudest partial). The common period
  of two voices a third apart is such a dip: neither voice sings there.

Moving is free up to three semitones a frame and costs by the octave after that. This is a Viterbi path. It
is found without a loop over the frames, by two running min-plus products, so it costs a few dozen tensor
operations whatever the clip's length. Dips above the old ceiling (1100 Hz, up to 2100 Hz now) count only
when they are nearly perfect.

On voices whose pitch is known exactly (harmonic voices at 93.75 frames a second; the fine error is over
frames within three semitones, "far" is the share of frames further off):

| case | 2.7 | 2.8 |
|---|---|---|
| vibrato of 200 cents at 7.5 Hz, on 440 Hz | 57.7 cents | 3.4 cents |
| vibrato of 300 cents at 8 Hz, on 700 Hz | 96.1 cents | 2.7 cents |
| a run, a note every 45 ms, from 330 Hz | 49.9 cents | 3.5 cents |
| a held 1400 Hz | every frame far | 2.3 cents, none far |
| a belt at 300 Hz, odd harmonics at 0.3 of the even ones | 77.6 % far | none far |
| the same at 0.2 | every frame far | none far |
| a man on "u" at 220 Hz (fundamental 15 dB under the second harmonic) | 99.6 % far | none far |
| the same with the fundamental 23 dB down | every frame far | none far |
| a low voice with its third harmonic strongest (the others 16 dB and more down) | every frame far | none far |
| a breathy 180 Hz | 40.4 % far | none far |
| octave leaps every 120 ms | 6.7 % far | none far |
| a third above the lead, 6 dB under it | 79.7 % far | none far |
| a fifth above the lead, 6 dB under it (lead at 262 Hz) | 79.7 % far | 0.4 % far |
| mean share of frames far off, 112 cases | 33.5 % | 9.6 % |

Against a tracker from outside: SoulX-Singer ships the pitch its own neural tracker (RMVPE) gave for a sung
example. On that clip the new tracker is 7.3 cents away with voicing agreeing in 98.7 % of frames. The old
one was 18.7 cents away on the same time grid, and 5.9 cents on a grid half a frame later: the timing error,
seen from outside.

What it still gets wrong, and what it gave up:

* a second voice as loud as the lead (3 dB under it: 78 % far for a third). Which voice is the lead is then
  no longer in the signal;
* a fifth above a lead at 392 Hz from 6 dB under (29.5 % far);
* a voice an octave **below** the lead. One voice with a strong second harmonic and two voices an octave
  apart are the same sound. 2.7 read the upper one until the lower was 6 dB under it; 2.8 reads the lower
  one from 10 dB under (at 16 dB under, the lead). That is the price of reading belts and men's voices
  right, and it was taken because those are what the model is trained on;
* a harmonic so strong that the rest is 1 % of the sound (odd harmonics at 0.12 of the even ones on 300 Hz;
  a third harmonic 22 dB over everything else): read at the harmonic, which is also what is heard;
* it costs three to four times what the old tracker did (0.65 s against 0.18 s for eight clips of 12 s on
  four CPU cores).

A manifest written by the old tracker has its clips' pitch measured again by the prepare stage.

### 18.3 The gates, again

**Buzz.** The detector took the envelope's spectrum at the frame rate. At 93.75 frames a second that is a
baritone's pitch, and the envelope was sampled at 1 kHz, so the harmonics of any voice folded onto it. It now
lays the frames on top of each other: a mark a model leaves in every frame (a dip at the edge, a step where
two meet) stays, and everything else averages out. The measure is that pattern against the pattern of the same
frames each slid by a different amount, in dB, for the level and for the sample-to-sample jump. Frames whose
pitch is locked to the frame rate (within 6 % of a whole or half multiple) are left out. On the 71 real takes:
the takes read at most 4.5 dB and their copies through the vocoder at most 3.6 dB, against a limit of 8; a
level pattern of 2 dB planted in every frame is caught on 61 of the 66 takes that can be measured, one of 3 dB
on 64, one of 1 dB on 32.

**Coherence.** A note is held when its pitch stays within a quarter tone for as long as the analysis window
reaches (85 ms, eight frames), not when its two neighbours agree.

**No worse than the take.** An output is excused by a detector when it is no worse than the reference by that
detector's own measure, whether or not the reference itself fails. (A trillo may have twice the take's clicks:
its re-articulations read as clicks, and a copy has one more or one fewer.)

**A pitch that is not there.** The pitch gate measured the error over the frames in which the output and the
melody both have a pitch. An output that is noise where a note was asked for has no such frame, so its error
was 0 cents and it passed. The gate now also counts the share of the frames asked to have a pitch in which
the output has none, and fails over 30 % (`Gates.max_f0_missing`); the best of three tries counts it too.

A perfect model now passes the gates on 71 of 71 real takes. In 2.7 it passed 62.

### 18.4 A teacher: the same take in two voices

The singing model learns to convert from recordings in which the voice it hears and the voice it is asked for
are the same singer. It never sees a take in one voice next to the same take in another, because no open set
has that. A converter that already works can make it.

**The converter.** SoulX-Singer-SVC (`Soul-AILab/SoulX-Singer`, `model-svc.pt`, Apache-2.0): the encoder of
Whisper base for the words, 361 pitch steps of 20 cents, a flow transformer of 22 layers that draws a mel
spectrogram in 32 steps after the voice prompt's own, and a Vocos vocoder, at 24 kHz. That is the rate of
this run's vocoder, so its output has no dead band above 12 kHz that the rest of the training audio would
not have. Its own code pins PyTorch 2.2.0 and `transformers` 4.41.2 and would replace the machine's PyTorch.
So its conversion path is written into this package (`helix_lm/audio/teacher.py`) against the released
files, and was run against the original code in an environment with the original's pinned versions, on the
same inputs and the same noise:

| part | largest difference |
|---|---|
| the sound brought to 16 kHz | 0.0000002 |
| Whisper's features | 0.00003 |
| Whisper's encoder | 0.0004, of values up to 20 |
| the prompt's spectrogram | 0 |
| the pitch steps | equal |
| one pass of the transformer | 0.000006 |
| the vocoder | 0.000004 |
| a whole conversion, 32 steps, guidance 3 | 0.00007 (90.9 dB under the sound) |

**The stage** (`--teacher-hours`, between the units and training; `TEACHER = True` in the cell gives it a
twentieth of the hours, between half an hour and two). `helix_lm/music/distill.py` plans who sings whom: takes
of the hard kinds first, each take once before any twice; 35 % of the voices shown by speech; half of the
sung voices at least five semitones from the take's own register; never a singer with themselves, and never
a singer the model is scored or benchmarked on. The melody is moved for each voice as a conversion in use
moves it (18.5). Every rendition is judged:

* its **pitch** against the take's melody moved by the same interval: at most 10 % of voiced frames more than
  three semitones off, and 50 cents on the rest (the fail-safe loop's own limits), at the lag where the two
  melodies line up (below);
* its **words**: how the content model's features move, against the same slid by a second (below);
* its **voice**, by the long-run shape of the spectrum: a score from -1 (the take's voice) to 1 (the voice
  shown), which has to be above -0.5. The bar is low on purpose: the measure is rough (below), and it is
  there to catch a rendition that stayed in the old voice;
* its **onsets**, its level, clipping.

What misses a limit is dropped, and of all the pairs the worst quarter by merit (`--teacher-drop`). The stage
has hours of its own and is never a reason for the run to stop: if the converter cannot be fetched or fails,
the stage says so and training goes on with the pairs it has, or without.

**From one machine to the next.** A run is several sessions, each on a new machine. The renditions go to the
Hub as they are made, 2,000 to a tar, with their list and the hours the stage has spent, and the next machine
pulls them: the stage's hours are spent once. They go to a private repo only. A rendition is a real person's
voice singing what that person never sang; it is there to train on. With `--public` they stay on the machine
and are made again on the next.

**Two lessons from a pair.** Forward: the real take is heard, the other voice is shown, and the rendition is
asked for. Reverse: the rendition is heard, another clip of the take's own singer is shown, and the real take
is asked for. The reverse lesson asks for a recording, so the converter's mistakes are in the input, where
they do no more harm than a rough microphone. 40 % of the conversion batches are pairs (`--distill-share`),
which is 24 % of all batches, and a pair that may be used forward is, half of the time. So the converter's
rendition is the target in about 8 % of the batches, and a recording in all the others.

**What the real converter did here**, on four CPU cores (44 s for 5 s of sound at 32 steps). Four pairs
chosen by hand, then eight that the stage planned itself in the run of 18.7:

| take, and the voice shown | moved | far off | fine error | voiced as the take | onsets kept |
|---|---|---|---|---|---|
| a woman's belt, a man singing | -12 | 0 % | 40 cents | 96 % | 0.62 |
| a man's fast run, a woman singing | +6 | 0 % | 27 cents | 97 % | 0.82 |
| a woman's vibrato, a man speaking | -12 | 12 % | 18 cents | 99 % | 0.75 |
| a trill, another woman speaking | 0 | 0 % | 28 cents | 99 % | 0.87 |

It follows a belt, a run, a vibrato and a trill. The third is over the limit for frames far off and would be
dropped.

**Its notes are right and a little early or late.** In the run of 18.7 half of the first eight renditions
failed on pitch, both fast runs among them, at 62 and 66 cents. Measured in steps of 2.7 ms, their melodies
were the take's: 8 to 16 ms early in five of the eight, 8 and 13 ms late in two, on time in one, while the
onsets stayed within 5 ms in six. The converter works in frames of 20 ms. Frame against frame, a fast run
was out of tune by its timing, and the takes the pairs are made for were the ones turned away. The judge now
compares the notes at the one lag, within 21 ms either way, at which the two melodies agree best
(`distill.melody_kept`). A rendition that is flat or sharp gains nothing from a lag. The two runs then read
34 and 25 cents, and seven of the eight renditions are within every limit. The eighth has its note's first
two harmonics 23 to 34 dB under the third for a tenth of its frames: a note heard a twelfth up, and rightly
dropped. For training the lag does no harm: the pitch a lesson is given is measured on the sound it asks
for.

**The content codes know the singer.** On those pairs 3 to 8 % of the frames kept their content code, where
the same take played 12 % faster keeps 40 to 70 %. With fewer units it is the same (32 units: 20 to 52 %
against 68 to 88 %). The codes of a sung vowel say who sings it and how high. Two things follow. The words of
a rendition cannot be checked by its codes, so they are checked by how the content features move: with each
clip's mean taken off, take and rendition point the same way frame by frame (0.29 to 0.50) and not when one
is slid by a second (0.00 to 0.16). And the lesson in another voice of 2.7, which kept a rendition when
enough of its codes were the clip's own, kept the wrong ones. It uses the same measure now. This is also the
case for the pairs: they are the only lesson in which the codes come from one real voice and the target is in
another.

**No judge here knows a singer by their speech.** 14 singers of VocalSet both sang and read their words. From
a sung take, the long-run spectrum puts the singer's own spoken take first in 20 % of 55 takes (chance: 7 %),
and gets the sex right in 96 %. A published speaker model (ECAPA-TDNN, `speechbrain/spkrec-ecapa-voxceleb`,
Apache-2.0, written into `helix_lm/audio/voiceprint.py` and equal to SpeechBrain's own to one part in half a
million) does the same 20 %, and 82 % for the sex; between two stretches of speech it is right every time. So
the voice check catches a rendition that stayed in the old voice across a man and a woman, and little more,
and a pair whose voice was shown by speech teaches in the reverse direction only, where nothing depends on it.

### 18.5 A conversion between voices far apart

**The key** (`helix_lm/music/key.py`). A voice shown by speech sings from three semitones under the middle
pitch of the speech to sixteen over; a voice shown by singing sings where it sang, never taken narrower than
an octave and a half. The melody is moved by the interval that leaves the least of it outside that range, a
note under the range counting three times a note over it. `--key octave` (the default for a song) moves by
whole octaves, so the tune stays in the key of the accompaniment; `--key free` by any interval, the
accompaniment moved with it by a phase vocoder; a number is taken as asked; `none` moves nothing. Nothing is
squeezed: what is still out of reach is sung as written, and the report says how much of it. On 14 real spoken
voices and a woman's belted arpeggio (259 to 558 Hz): every woman's voice sings it where it is, every man's an
octave down.

Whether a reference is speech or song cannot be read from it safely. Its pitch range was tried, and held
notes (VocalSet's singers read their words on nearly one note), and how the spectrum moves: the best of them
is wrong on one clip in twenty. So `--reference-kind spoken|sung` says it. Left at `auto`, a reference whose
pitch covers more than nine and a half semitones is read as sung and any other as spoken, and the report says
so when the other reading would have moved the melody differently. That rule was chosen by counting, on 85
real references (14 spoken, 71 sung) and four melodies, two of women and two of men, moved by whole octaves:
the plan was the one made when the kind is told for 49 of 56 spoken and 269 of 284 sung. The rule first
written for 2.8 planned both readings and took the smaller move: 35 of 56 and 279 of 284. It left a man's
melody where it was for a woman who was heard speaking, under her voice. The use this was built for shows
a voice by a few seconds of speech, so the misses were moved to the sung side. Say what the reference is,
when it is known.

**A held note in a voice shown by speech.** A few seconds of speech have no note in them, and the model has
to hold one in that voice. The lesson for it needs the same person speaking and singing, and VocalSet has
that: each singer reads the words of the songs. Those takes now count as speech wherever they are used, and
for a quarter of a singer's sung clips (`--spoken-prompt`) the voice shown is that singer's own spoken take.
It is a small lesson, from the singers the set has, and the only one of its kind that is a recording on both
sides.

**Breath from the new voice.** The noise stream's four measurements are moved, on voiced frames, by the
distance between the middle values of the reference and of the whole vocal: how breathy or rough the result
is comes from the voice asked for, and the vocal keeps the say in what changes from frame to frame. Unvoiced
frames, where the consonants are, stay as measured. Training does the same in the pair lessons.

**The lead out of a stack.** A stereo song has its vocal stem split (`helix_lm/music/lead.py`): what both
channels agree on is the lead, and what is spread around it (harmonies, doubles) is given back apart, to be
laid under the new lead as it is (`--backing keep`), left out (`drop`), or sung in the new voice side by side
(`convert`). On a lead with a voice hard left and another hard right, 6 dB under it: the lead keeps all but
2 dB of itself, and the sides are 13 dB and 42 dB down. Harmonies left in the middle stay with the lead; for
those the tracker holds its line (18.2), and 15 % of the conversion batches in training hear a second voice
under the lead (the clip itself a third to a fifth away, or another clip) and are still asked for the lead
alone.

**The best of three tries** is now also judged on its held notes alone (where a voice shown by a few seconds
of speech drifts back to a voice like any other, and a mean over the chunk hides it), on its pitch, and on
its onsets.

### 18.6 Training and scoring for the hard kinds

A frame counts more where the pitch moves fast (a semitone a frame counts half again) and where it sits high
(from 500 Hz, an octave above counts half again), as loud frames without pitch already did. Clips of the hard
kinds are drawn twice as often as other sung clips, inside the share that singing has. Half of the technique
labels are left out, since a conversion in use has none: "plain" has to cover a belt.

The evaluation takes its clips in turn from every kind of singing and every held-out singer, and reports
belting, vibrato, trills, fast runs and swells apart (`by_kind` in `eval/summary.json`, a line each in the
log). A mean over all clips hid the few that are hard.

It also reports the model's own singing. The fail-safe loop never hands over a sound that fails its gates:
at the last rung it hands back the take unchanged. That is right for a conversion and wrong as a score, since
the numbers are then the take's own. Each kind's line now says on how many clips the model passed the gates
by itself, the pitch error, the frames far off and the onsets kept of what it sang in its last try, and on
how many clips the take was handed back. So whether a trained model slips on a belt is a number in its own
run.

### 18.7 The run with the published weights, and what was not tested

Everything above was first tested on small stand-ins: 44 tests in `tests/test_tristream_frontier.py`, with
nothing downloaded, in a suite of 368 that passes. The converter's path and the speaker model were checked
against their originals (18.4), and the gates on 71 real takes (18.3). Then the whole program was run on the
CPU with the published parts themselves (BigVGAN v2, HuBERT base, SoulX-Singer-SVC and Whisper base): 71 sung takes of the
hard kinds from 20 VocalSet singers, seven of those singers' own spoken takes, seven more spoken takes as a
speech set, a model of two million weights. The check and its rehearsal, the prepare stage, 493 content units
from 19,734 feature vectors, the teacher's stage (eight pairs at 32 steps in seven and a half minutes), four
minutes of training on recordings and pairs, the evaluation by kind and a song with a stack of voices
converted to a voice shown by four seconds of speech. It found what stand-ins could not:

* **The rehearsal made no pairs.** The converter took longer to load than the rehearsal's seconds, so the
  stage ended with nothing and the lessons on pairs were not rehearsed. A stage of the rehearsal now takes its
  steps, and the teacher makes its few pairs, whatever the seconds are. The same rule ends a failure that
  came up once in a test run: a stage's only step was skipped for a loss that is not a number, and the stage
  read as one that cannot train.
* **The judge turned fast runs away** (18.4): right notes, 8 to 16 ms off.
* **The tracker read a man's "u" an octave up** (18.2), and one rendition a twelfth up.
* **A good rendition was dropped as clipped.** The converter does not hold its sound under full scale: one
  rendition came out 1.8 times as loud as its take. A rendition is brought under full scale before it is
  judged and written.
* **A pair named its files by where they were** on the machine that made it, and the pairs stayed on that
  machine: on the next one every lesson on pairs would have failed to find its take, after the stage had
  spent its hours a second time. Pairs carry names now, and go to the Hub.

* **The evaluation scored the take.** After 35 steps the model sings noise, and the evaluation read pitch
  0 cents, voice 1.0, every clip passed: the fail-safe loop had handed back the take on all six clips, and
  the take was what was measured (18.6). Behind it was the pitch gate's hole (18.3).
* **A stop was answered late.** The run was stopped here during the benchmark, which does not look at the
  stop flag: it went on for minutes. A stop now ends the benchmark at its next line.

With all but the last two in, the stage made eight pairs again, six within every limit (the seventh is the
clipped one, the eighth the one heard a twelfth up), and kept five: three taught in both directions and two,
whose voice was shown by speech, in one. Judged again with their level under full scale, seven are within
every limit and six are kept. The corrected tracker changed three of the plans on the way: a woman's fast run
for a man's voice was left where it was before and goes an octave down now, because his voice is no longer
read an octave too high. Training ran its lessons: in 35 steps, 22 on conversion, 10 of them on the pairs
with 8 clips asked for the converter's rendition, one with a second voice under the lead, one clip heard in
another voice, and the singers' own spoken takes shown for a quarter of their sung clips. The score on
held-out singers moved from 1.8769 to 1.8733. The evaluation took six clips from five kinds and said of each
that the model's own singing passed its gates on none of them and that the take was handed back, which is
the truth about a model of 35 steps. The song (a woman's belted line in the middle, a second woman's take
spread to the sides, chords under them, and a man's four seconds of speech as the voice) came back in 29
seconds with this in its report: separated; the lead taken from the middle, 6 % of the vocals' power spread
around it and kept as it is; the melody moved an octave down for a voice that, read from speech, sings 81 to
244 Hz, 16 % of it still above that by up to three semitones; breath and roughness set to the new voice's.

That shows every part runs on real sound and says what it did. It says nothing about what a trained model
is worth.

Not tested:

* anything on a GPU. The teacher runs in half precision there; the same kind of casts were made on the CPU
  on a small model, and the sound stayed what it was;
* how fast the teacher is on a B300. On four CPU cores it made 65 pairs an hour, so the number of pairs a
  run gets is not known, and neither is the disk they take (the stage stops making pairs when the disk
  holds no more than training needs for its checkpoints: 35 GB for ts-765m, from 2.8.1);
* the pairs' way to the Hub and back against the Hub itself. It was tested against a folder standing in for
  the repo, and it sends each tar by the call the checkpoints go by;
* whether the pairs make a better model. They are the one lesson with a real voice on one side and another
  voice on the other, and the converter that makes them follows a belt, a run, a vibrato and a trill. That
  is a reason to expect it, and no measurement of it;
* a voice shown by speech in a rendition: no judge here can check it (18.4);
* how good a trained model is. The honest limits of section 16.8 stand, and the evaluation now says where a
  trained model slips, kind by kind.

### 18.8 Seven reviews before the paid run (2.8.1)

Before the first run on a B300, the package was read again by seven reviews at once, each given one part:
the pitch tracker and the gates; the teacher; conversion; the program's life across restarts and machines;
training and the evaluation; what only a GPU does; and the package as it installs. A finding counted only once
a test or a measurement showed it on 2.8.0. About eighty did. The fixes have their tests in
`tests/test_review_281_*.py`, and the reviews' own tests there fail on 2.8.0. These are the findings that
would have cost the run something.

**The data.**

* Files at 44.1 or 48 kHz were brought to 24 kHz by a straight line between samples, which folds the top
  octave back into the band as noise. Every VocalSet take is at 44.1 kHz. They are now resampled with a
  band-limited filter (a windowed sinc). A folder prepared the old way is prepared again, and only the clips
  that were resampled are measured again.
* A clip measured before the tracker of 2.8 kept its old pitch: the record of a clip did not say which tracker
  made it, and a record was read back as finished. Records say so now, and a record from an older tracker has
  its pitch, range and breaths measured again from the prepared vocal, once.
* Three of the fifteen VocalSet singers who are not benchmark singers were held out by a hash on top of the
  benchmark split: a fifth of the singing that can be taught. They are taught now.

**Training.**

* A clip could be shown as its own voice prompt when its singer had other clips (one time in two for a
  speaker with two clips). The model is then asked for what it was just shown, and learns to copy the
  prompt. The prompt is another clip whenever there is one, in the lessons on pairs too.
* After a resume, the AdamW half of the optimizer read every step counter back from the card: 1,180 waits a
  step for ts-765m. The counters live on the CPU again.
* The checkpoint a stage resumed from stayed on the card for the whole stage, a second copy of the model and
  of its average that the batch sizer could not use. It is let go once read.
* With few pairs from the teacher, two fifths of the conversion batches would have been drawn from those few.
  Under 2,000 pairs the share falls with their number.
* A cut of a clip that is all room noise, raised to a singing level, had every frame counted as a consonant.
  A frame under -60 dB of full scale as recorded is not counted as one.
* The workers that build batches are stopped however the stage ends, so a stage started again after an error
  does not run a second set beside the first. The end of training pushes the last weights and `best.pt` at
  once, not after the evaluation.
* The content units were computed in TF32 on a GPU (the program turns it on for every product), and a few
  frames in a hundred got another unit than the same sound gets in a conversion that never turned it on. They
  are computed in full float32 now.

**The tracker and the gates.**

* Where two readings of the pitch cost the same, the tracker's path could take one in one frame and the other
  in the next: an octave jump that the cheapest path never makes. It now follows its back-pointers.
* The glitch gate compared each moment with the level 20 ms before it by a circular shift, so the loud end of
  a clip came round to its quiet start and read as a dropout. With the band-limited reading, a faithful copy
  of three of 71 real takes began a little quieter than the line and failed. The shift no longer wraps. A
  click of the output that the take has as steeply within 2 ms is the take's own (an inhaled note did this)
  and is not held against the output. On the 71 takes, a faithful copy now passes every gate.
* The buzz gate left out every frame above 500 Hz (its margin grew with the pitch), so a buzzing output on a
  woman's take was never measured. On the 71 takes it now measures all of them (66 before), finds a planted
  1 dB frame pattern in 57 (32 before) and a 3 dB one in all, and reads a faithful copy at 7 dB at most,
  under its line of 8. The coherence gate counted the change from one held note to the next as
  flicker. The robotic gate read the curve the sound was asked to follow, the same in every try, and not the
  sound.

**The teacher.**

* On a GPU the converter's ear (Whisper's log-mel) ran in half precision. A silent row gave minus infinity, the
  rendition was not a number, and the stage ended. It runs in full precision now. A group that still comes out
  wrong is made again in full precision once, and left out if it fails again; five such groups in a row end
  the stage.
* A voice prompt shorter than six seconds was padded with silence. It is played again from its start.
* The stage stopped making pairs at 5 GB free, which left training no room for its checkpoints. It now stops
  at what training needs: 35 GB for ts-765m.
* A pull of the pairs that failed on a new machine made them all again, and the first push then wrote over the
  Hub's copy. Now the stage waits for a pull that works, a download is tried four times, and a push never sends
  a shorter list than the Hub holds.
* The plan drew the same take and voice twice now and then, and the run had fewer pairs than it asked for. The
  judge's voice score could leave its range of -1 to 1. The draw of near and far voices fell back to the far
  ones, so "half" was four in five on VocalSet. A pair whose merit was not a number turned others away.
* No pairs are made once the singing model has trained. More teacher hours asked for on a later start would
  have changed what the lessons draw from halfway through.

**Conversion.**

* A reference refilled in place (the same tensor holding a new sound) got the voice prompt of the one before:
  the cache knew a reference by its address.
* A chunk edge that moved to a later turn of the song could make a chunk longer than a chunk, and the
  conversion cut it again around the same turn, without end. An edge now moves only to a turn within reach.
* The intake cleaned the whole mix before separation; it now cleans the vocal after it. A hard-tuned line
  moved by a fourth was retuned in the old key. A lead panned to one side was left in the backing. A key that
  is not a finite number was taken.
* `helix music swap --root DIR` with no model in DIR handed the song back unchanged. It now says so and stops,
  and `--key` is checked before anything is loaded.

**The program and the cell.**

* The run's first pull from the Hub was not guarded: a download cut off on the way ended the run. It is tried
  five times, and the run never goes on from an older state than the Hub's.
* A failure that came back with other numbers in its text (the free memory, the free disk) counted as a new
  one, and two failures that took turns were never counted: the run could try again a thousand times. Failures
  are told apart without their numbers, and counted since a stage last finished.
* A run lock left by a killed run, whose process number another process had taken since, stopped the next
  run. The lock now checks what the process is.
* The setup stage installed demucs when it was missing. That brings a torchaudio, and with it a torch other
  than the one built for the machine. demucs is now installed only beside a torchaudio that is already there,
  and the cell installs helix-lm without extras for the same reason.
* A stopped cell no longer read the program's output while it saved and pushed: a full pipe held the push up
  until the cell killed the program. A thread reads it to the end now.

**The command line.** `helix train --size ...`, `helix sft train ... -- ...` and `helix tristream demo
--steps ...` did not parse as the README shows them. They do now. The package ships its `py.typed` marker.

**What was not changed.** The reading of a reference whose kind is not given (18.5) stays as it was. It is a
guess, and it was measured again: of VocalSet's fourteen spoken takes it reads three as sung, and sixteen of
sixty-five four-second cuts of them. `--reference-kind spoken` says what it is. The texture of the new voice
is still given to the noise stream only in the lessons on pairs: in every other lesson the clip heard and the
clip asked for are the same singer, and the noise stream has to describe what is asked for.

Not tested, as before: anything on a GPU. The paths that only a GPU takes were run on the CPU with stand-ins:
half precision by casts, out-of-memory errors raised by hand once in each place that catches them, and the
waits on the card counted.

## 19. A produced lead: pitch correction, delay, reverb, doubles, colour (2.9)

A vocal stem taken out of a dancehall or trap song is not a dry voice. The producer put a chain on it, and
separation keeps the chain on the lead: a pitch corrector set to snap, delay throws on the last word of a
line, a plate or a hall, a double or a chorus, saturation, a telephone EQ, and compression that takes 10 to
20 dB off the peaks. 2.8 converted all of it as if it were the voice. The tracker read the repeats as notes,
the content model read the tails as words, and the model was asked to sing the first singer's snaps, jitter
and all.

2.9 measures the chain, takes off what can be taken off before the pitch and the words are read, gives the
model the melody a singer would sing, converts a dry voice, and puts the production back on it. Five lines of
work measured one family each on real takes (VocalSet: 71 sung, 14 spoken) with the effect put on at known
settings, so the clean take is the truth. A sixth measured the joins. No real dancehall stems are in the
tests: every effect here is synthetic.

### 19.1 What a conversion does now

`swap_voice(..., fx="keep")` (the default, `helix music swap --fx keep`):

1. `vocal_fx.analyze_fx` measures the lead: pitch correction (at 93.75 frames a second), echo and delay
   (timed to the song's tempo when it is known), a long reverb, and colour;
2. `clean_for_analysis` takes the echo's repeats off, lowers the reverb's late tail, and turns down what
   compression lifted between the lines (breaths, clicks, bleed);
3. the pitch is tracked on that, with the fundamental made again where a telephone EQ took it
   (`for_the_tracker`), and `melody_for_model` turns the snaps into glides;
4. the model sings it in the new voice, dry;
5. `reapply_fx` puts the chain back in a vocal chain's order: the corrector (in the key the melody was
   moved to), the colour, the delay, the long reverb. A short room is put back by `match_reverb` as before.

`fx="dry"` stops after step 4: the new voice comes back with no production and no room. `fx="off"` is 2.8.

### 19.2 Hard pitch correction (`fx_tuning`)

**Finding it.** A hard-tuned voice sits on a grid: most voiced frames on held notes, each note flat to the
tracker's own noise, every note's centre on the grid to a few cents, steps in a few tens of ms. A singer's
notes wander 5 to 20 cents and sit 10 to 20 cents off the grid from note to note. Two steps at least are
needed: one held note is on some grid whatever it is.

| | found |
|---|---|
| natural takes (71 sung, 14 spoken) | 0 of 85 |
| hard-tuned at 0 ms | 73 % of 15 takes (11) |
| at 10, 25, 50, 100 ms | 67, 53, 40, 33 % |
| at 0 ms with A4 moved 23 cents | 73 %, the grid read to 0.04 cents (worst 0.29) |

The takes it misses at 0 ms are a messa di voce, two trills and a fast piano arpeggio: one long note, or notes
too short to hold. At 25 frames a second it finds 53 % at 0 ms, which is why the lead is read at 93.75.

A produced lead is harder than a tuned one. On a test lead tuned at 0 ms, then compressed (12:1), driven
(8 dB) and put under a 2 s plate, the tracker's wobble on the held notes rose from 0.5 to 3.0 cents, and the
detector, which gave a note full marks under 2 cents and none over 4, missed it (0.48 where 0.5 is needed).
The other evidence was clear: 81 % of the voiced frames on notes, 2.7 cents off the grid (natural singing is
3.7 or more). The wobble test now runs from 3 to 6 cents; on the 85 natural takes it still finds nothing, and
at 25 frames a second it finds more (53 % at 10 ms, was 40). The corrector is also looked for first, before
the echo, and once more with the echo and the reverb taken off when they hid it.

**The steps, stair by stair.** A corrector at 0 ms takes a slide from C to D through C#, for as long as the slide
is near C#: a stair of a few frames. 2.9's first timing went from C to D, read 37 ms on a test line, and would
have put the corrector back at 44 ms: soft, where the source was hard. Each stair is timed now, and the speed is
read from the quicker steps (the first quartile): a reverb tail or a compressor smears some steps for the
tracker, never all of them. Under the 2 s plate a 0 ms corrector read 52 ms by the median of its steps and 16 ms
by the first quartile; a 50 ms corrector read 31 ms either way. On the 15 takes, speeds of 0, 10, 25, 50 and 100
ms read as 9, 12, 19, 30 and 50 ms, and `retune_speed` maps them back. The melody given to the model does not
keep a stair as a note either: a run of notes under 45 ms each, stepping one way between two notes held at least
twice as long, is part of the slide. A fast run's notes are as short as their neighbours and stay notes. (A first
rule, 60 ms with no look at the neighbours, took notes of fast runs for stairs and put one 71 cents off.)

**The corrector** (`hard_tune`, TD-PSOLA in torch). It decides at 1 kHz (the nearest scale note to the pitch
smoothed over 20 ms), with the retune speed, Humanize and Flex-Tune of a commercial corrector. Measured on 12
takes at three settings:

| | error to the intended staircase (median of takes, worst take) | clicks | HNR change (median) |
|---|---|---|---|
| chromatic, 0 ms | 0.69 cents (4.38) | 0 of 12 | -2.2 dB |
| major key, 0 ms | 0.70 cents (2.15) | 0 of 12 | -0.8 dB |
| chromatic, 25 ms | 1.78 cents (4.20) | 0 of 12 | -1.2 dB |

Unvoiced sound 20 ms or more from the voice comes out sample for sample as it went in. The spectral envelope
moves 1.4 dB on average at 0 ms (trills most, 2.3 to 2.8 dB, where it snaps six times a second). It takes 0.29 s
for 10 s of audio on one CPU thread.

**The melody the model sings** (`natural_f0`). The notes are kept, and each snap becomes a glide as a singer
makes it: an S-curve of 40 to 150 ms by the interval, a slight overshoot that settles in 60 ms, a small scoop
into a phrase's first note, drift on notes over 150 ms and a late vibrato on notes over 0.4 s. On 11 hard-tuned
takes the glides take 23 ms (10 to 90 %, median; 20 to 53 ms by take). Of the 203 notes the singers held, the
worst one's median in the melody is 7.4 cents from its plateau. Two stairs were glided through, both passed on a
slide; no held note was. The robotic score of the melody is 0.09 (the natural takes: 0.06). Before it,
`clean_snaps` takes the tracker's jitter off the held notes: 0.96 to 0.43 cents (median), 3.9 to 1.7 cents (95th
percentile).

**Back on the new voice.** The corrector goes back with the key it found, moved by the whole semitones the
melody was moved for the new voice, and its grid by what is left over (a move of 2.3 semitones puts A4 30
cents up). With no key found it corrects to every semitone, which keeps each note the natural melody sang.

**Training.** One clip in ten (`--tuned-share 0.1`) is sung pitch-corrected, as the target: a model that only
ever sang natural pitch has never made a step in an instant. Of the clips heard as a produced vocal, 45 % go
through the corrector first (a third at 0 ms; chromatic, major or minor key; Humanize and Flex-Tune on some).

### 19.3 Echo, delay and throws (`fx_space`)

**Finding it.** A repeat `w` times the dry sound `D` later is a sharp peak of height `w` at quefrency `D` in the
power cepstrum of the whole lead; feedback puts the next one at `2D`. Per band the peak gives the tone of the
repeats. Whether it is thrown comes from a send measured along the lead: what is found again `D` later. At the
shipped line (score 25, level 0.05), on 22 takes each:

| delay | found | delay error (median, worst) |
|---|---|---|
| slapback 60, 110, 145 ms | 22, 21, 21 | 0.001, 0.002, 0.000 ms (worst 0.006) |
| 1/8 at 120, 1/4T at 140, 1/8D at 95 | 19, 22, 22 | 0.001 to 0.002 ms (worst 0.007) |
| 1/4 at 90, 1/4D at 100 (900 ms) | 22, 22 | 0.001 ms (worst 0.005) |
| 1/4 at 120, 16 dB down | 17 | 0.004 ms |
| ping-pong 1/4 + 1/8D at 110, mono | 22 (the first time) | 0.003 ms |
| throws on phrase ends | 1 of 18 | |

False echoes: 2 of the 85 dry takes. Throws are the weak point: an 8 s take has 0 to 2 phrase ends, so their
evidence is a few hundred ms of sound. A song has dozens.

A hard-tuned lead holds every note at exactly one pitch, and that breaks a guess the detector was built on: that
a held note's own cepstral peaks (one at every multiple of its period) smear with the singer's drift. On a
tuned test line they stay sharp, and where the multiples of two notes meet (12 periods of D4 are 16 of G4,
40.9 ms) the peak read as a delay of 0.07, which the conversion took off the lead and put on the new voice as
a slapback. A peak is now passed over when the voiced frames explain it as a whole number of their periods far
more often than chance (over 12 % and two and a half times what a lag unrelated to the pitch gets); on the tuned
line the four sharpest peaks were of that kind. A tuned lead's echo also has to be 0.1 of the dry sound (20 dB
under it) to count: the notes' own peaks reached 0.07, and a produced delay sits 16 to 0 dB under the voice. On
the real takes neither changes anything: the same delays are found and the same two false echoes stay.

A vibrato makes sidebands that read as an echo one vibrato period long, and twice that. The guard against them
measured the vibrato rate on the pitch minus a running mean; in a line that moves, the mean ramps at every new
note and the rate was not found, so the test line's 5.5 Hz vibrato read as a 180 ms throw. It is a running
median now. The guard also barred three times the period, 430 to 600 ms, where a quarter-note delay of most
tempos sits, and no false echo had been there; it bars once and twice the period.

**Taking it off.** A constant delay is undone by its exact inverse; a thrown one by the measured send. Against
the clean take (13 takes, tracker at 93.75 frames a second):

| | phantom voiced frames | content units that agree |
|---|---|---|
| slapback 110 ms: as it is / taken off | 13 % / 2.7 % | 0.73 / 0.94 |
| 1/4T at 140, feedback 0.5 | 42 % / 21 % | 0.62 / 0.84 |
| 1/8D at 95, feedback 0.4 | 39 % / 16 % | 0.65 / 0.86 |

**Putting it back.** A feedback delay with its tone filter in the loop (each repeat darker), ping-pong summed
to mono, and throws sent on the new voice's own phrase ends through a gate with raised-cosine ramps.

**Training.** 60 % of the produced clips get a delay: a slapback, a tempo delay from a sixteenth to a half
note at 70 to 180 bpm (half of them ping-pong), or throws on the clip's own phrase ends.

### 19.4 Long reverb

Heavy reverb does more damage than echo: on 9 takes under a 2.5 s plate, 22 % of the content units agree with
the clean take, against 62 to 78 % under the delays. 2.8's measure of the room missed long tails:
`capture_effects` read 1.33, 1.75, 0.84 and 0 s for plates and halls of 1.3, 2.1, 3.0 and 3.8 s (1 to 4 kHz),
so a long hall came back as a dry voice. `detect_reverb` reads 1.36, 1.71, 2.35 and 2.89 s for the same, but
finds a free decay on few 8 s takes (8, 3, 2 and 1 of 17). On 120 dry takes it reads a tail of 0.8 s or more
on 4, all 13 to 35 dB under the voice, where a produced plate or hall sits 0 to 12 dB under it. A reverb of
0.8 s or more, at most 12 dB under the voice, goes back on the new voice by its measure (decay per band,
pre-delay, direct to reverberant). Otherwise the room is put back as in 2.8.

Taking the tail off is conservative (a floor of -18 dB): with the reverb's true settings, content units agree
0.08 to 0.10 more and pitch errors drop 15 to 20 %; with the settings read from the take, as little changes as
the reading finds. Plates of 1.5 to 3 s and halls of 2 to 4.5 s, 0 to 60 ms pre-delay and 0 to 12 dB
direct over the tail, are half of the produced clips in training.

### 19.5 Chorus, flanger and doubles (`fx_doubling`)

They pull a moving pitch by a few tens of cents more than they break it: at 93.75 frames a second, 2.0 %
(chorus), 1.4 % (flanger) and 2.9 % (double) of the frames are 50 cents off, octave slips under 0.5 %.
Smoothing the track does not help (a running median made it worse, a parabola fit changed nothing). A detector
would be found on dry voices as often as on doubled ones: a dry voice's own harmonics beat about as much as a
realistic copy makes them (at its best line: 5.6 % of dry sung takes, 2.8 % of chorused ones). So there is no
detector and nothing is taken off. The model learns to hear through them: 35 % of the produced clips get a
double (10 to 30 ms, 5 to 20 cents), a chorus (1 to 4 voices) or a flanger.

### 19.6 Saturation, a telephone EQ, heavy compression (`fx_color`)

What each does to what the model reads (29 takes; content units that agree with the clean take):

| | units | frames 50 cents off |
|---|---|---|
| soft clip 6, 12, 20 dB | 76, 63, 42 % | 0.2, 0.3, 0.8 % |
| hard clip 3, 6, 12 dB | 92, 77, 58 % | 0.0, 0.1, 0.3 % |
| tape 10 dB | 67 % | 0.4 % |
| phone 300 to 3400 Hz | 78 % | 3.9 % |
| phone 500 to 2500 Hz, 48 dB an octave | 59 % | 46 % (45 % an octave) |

**The telephone.** A high-pass over the voice's fundamental is found where it took the fundamental away (13 of 15
takes under the hard phone band). For the tracker only, a fundamental is then made from the voice's own harmonics
(a half-wave rectified copy holds every difference between neighbouring harmonics) and added back under the
corner. Frames 50 cents off: 35 % to 5.0 %, octave slips 10.5 % to 1.8 %. Under the milder band it is found on 2
of 15 takes, and nothing was needed: 1.8 % of the frames off either way. The words and the sound are read from
the vocal as it is.

**Compression.** Found from the short-term level range (dry takes: 7.3 dB at the least; the line is 6.5) or
a lifted floor between the lines. Then `quiet_between_lines` turns down what is between the lines by up to
24 dB and leaves every line as it is: its onset consonant, its tail. Its first version turned a vocal with no
gap for four seconds down by 24 dB everywhere (a held note, a dense verse raises the floor to its own level,
and the lines read as gaps). A periodic frame within 12 dB of the loud level is now a line whatever the floor
does, and a gate that would still turn down more than a fifth of what is sung changes nothing. Measured again
on the takes cut into lines with breaths, clicks and bleed added: the gaps go from 23 to 31 dB under the lines
(8:1) and from 16 to 22 dB (20:1); every line frame of the sung takes keeps its full level, 99.6 % of the
spoken ones, and no onset or tail is cut (the first version cut the onset of one spoken take and the tail of
another by 24 dB).

**Putting it back.** On the whole vocal at once, so no seams: compression set to the measured level range,
the drive, the band. A band no mix engineer gives a lead (a low-pass under 2 kHz, a high-pass over 1.2 kHz) is
taken for a misreading and not put back (2.9.1): a bare tone read as a low-pass at 252 Hz, which would have
muffled the new voice to nothing.

**Training.** Of the produced clips, half get heavy compression with the leftovers it lifts (a bleed bed,
clicks, a breath before each line), 60 % saturation (soft, hard, tape or a bit crusher), 30 % a telephone band.

### 19.7 Seamless joins (`seams`)

| join | 2.8 | 2.9 |
|---|---|---|
| chunks of a long song, 1 ms and 1 dB apart: worst dip | -8.1 dB | -4.1 dB |
| chunks rendered with a new phase: worst dip | -3.2 dB | -0.06 dB |
| a repaired dropout, against leaving the hole | 3.3 to 4.7 dB worse | bridged by the voice's own period |
| the band ducked under a vocal onset | 1.9 to 2.4 dB in 10 ms | 0.97 dB in 10 ms |
| the band moved for a new key, last 20 ms | cut | tapered |

Two renders of the same notes are only partly alike, so an equal-gain fade between them loses up to 3 dB in
the middle and is heard as a phasey swell. The chunks are now aligned (up to 2 ms), cut at the quietest point
of the overlap, and faded by their measured correlation, so the level holds through the fade.

### 19.8 What was not tested

* No real dancehall or trap stems. Every effect is synthetic, on VocalSet takes (classical exercises, vowels).
  A separator's own floor may hide a low-pass from the 11 kHz rule.
* Nothing ran on a GPU. The training lessons ran on the CPU in the rehearsal, each forced once.
* Throws on short takes, the second time of a ping-pong (it is left in), modulated tape delays, a delay on top
  of a reverb, and the reverb's own detection on most takes.
* Saturation before or after a band-pass is not knowable from the stem: after it, the drive is not found.
* The backing vocals around the lead keep the old voice, its echoes and its plate's sides (11 dB under the
  lead in the joins test song): only the lead is converted.

## 20. Eighteen reviews before the paid run (2.9.2)

Before the run on a B300, eighteen reviews read the package at once, each given one part: the checkpoints, the
Hub, the downloads, the check, the program's restarts, the batch feeders, training, the lessons, the model, the
teacher, the pretrained backend, the prepare stage, audio input, the evaluation, conversion, the production
effects, the cell, and one that tried to break the whole run. A finding counted once a script showed it on
2.9.1. The tests are in `tests/test_review_292.py` and beside the tests they changed. These are the findings
that would have cost the run something, and what the program does now.

### 20.1 What would have stopped the run

* **The trunk's attention on the card.** The first block of frames has no earlier block to read, and its row
  reached the attention kernel with every key masked. On a GPU that row is NaN, bf16 turns the mask's minimum
  into minus infinity anyway, and NaN times the zero meant to hide it is still NaN: the first training step
  would have gone NaN. Such a row now reads its blocks evenly and is zeroed as before. The check runs the trunk
  on the card in bf16 and in full precision before anything is downloaded.
* **The glitch repair on the card.** The joins of 2.9 made one count on the CPU. The first evaluation clip with
  a click would have stopped the evaluation after the 32 hours, three times, and the run. Every tensor of the
  joins is made on the clip's device, a bridge near a clip's edge keeps its length, and a repair that fails is
  left out and said.
* **One unreadable clip.** A file cut short (a full disk, a kill) stopped the stage at its first draw after
  every restart. Another clip is drawn in its place, and the log counts them. Files are written whole or not
  at all.
* **A repeated fault.** The same error three times ended the run, also when it came back hours apart and also
  when its numbers changed (a worker's number, a pid). Faults are now told apart without their numbers and
  counted while the run gets no further (no stage done, no checkpoint step). A network fault is waited out,
  longer each time, before it counts.

### 20.2 What would have wasted the paid hours

* **The Hub.** A listing that failed (a 502, a timeout) read as an empty repo: a new machine trained from
  nothing and its first push wrote over the Hub's checkpoints and squashed their history. Only a repo that is
  not there is empty now; any other fault is tried again for half an hour. A push never writes over a
  checkpoint the Hub holds further on, and the history is squashed only after the sizes and the hashes match.
  A push in the background that stalls is left behind after an hour, and the last push fails loudly: the cell
  says when the newest state is only on the disk (code 5).
* **The GPU's context.** An illegal address or a device-side assert breaks every later call in the process.
  The program pushes, ends with code 75, and the cell starts it again in a fresh process, three times at most.
* **A loss that blows up.** It started again at the same rate and blew up the same way. It now starts again at
  half the rate, from the backup the second time, and the push guard lets that backup replace the bad state.
* **Out of memory.** The batch search reaches the card's limit, and cuFFT, cuBLAS and cuDNN say so as plain
  errors that were not caught. They count as out of memory now, the memory is freed outside the handler (it
  could not be inside), and the allocator keeps 5 % of the card for those libraries.
* **The batch feeders.** A worker that died was raised inside a training step; one that hung held the run
  without a word. Both now hand over to threads, and threads that stop raise, so the stage starts again.
* **A stop of the cell.** A notebook's interrupt reaches the whole process group, and the cell passed it on: two
  stops, the second one at once, before the last save. The program runs in a session of its own, and two
  signals within five seconds are one stop.
* **Restarts.** The early end, its patience, the batch size measured on this card and the learning rate after
  a blow-up are saved with the checkpoint, so a restart does not search or wait again.
* **A rented container.** It sees the host's boot time, cores and memory. The cell counted the machine's hours
  from that boot (days earlier, so a run with MACHINE_HOURS set would have ended before it began); the program
  now counts from the oldest process above it that started within those hours, the container's first. Newer
  container runtimes also start a process with 1,024 open files, and the batch workers pass every chunk through
  one: the limit is raised toward the hard one, and running out moves the feeder to threads.
* **The check.** A failed check wrote `no-teacher`, which went to the Hub and turned the teacher off on every
  machine. It is written only after a passed check, and only for a teacher that does not work on this machine.
  The disk is checked first and counts what is already there. Network tests are asked again before they fail.
* **The teacher.** A failed pull of the pairs ended the run on its third try, and a failed last push left the
  next machine without the list of pairs. The list is made again from the pairs, pushes are tried three times,
  a converter that hangs ends the process for a restart, and hours the teacher did not need go to training.

### 20.3 What would have made a worse model

* **The content units.** Nothing tied a model to the units it learned on. A disk from an earlier session, or a
  refit, gave the model other meanings for the same numbers without a word. The codec file, the model and
  best.pt carry a fingerprint of the units, a pull brings the codec the model learned with, a model is never
  used with other units, and no refit happens under a trained model.
* **The data.** A Zenodo outage of twenty minutes trained a model of speech (no VocalSet); one speech archive of
  five counted as all of them. Both are insisted on now, and a run with no singing stops before training.
  Folders licensed for non-commercial use that an earlier run left on the disk are never trained on.
* **The score.** One failed score deleted best.pt here and not on the Hub, which handed the old file back. After
  three failures best.pt follows the averaged weights. The early end needs three scores past the margin.
* **The lessons.** The training reverb was 3 dB wetter than drawn, a compressor buried a short line, the
  formant lesson compared two trunk depths, and the teacher's pairs cut the speech share to three quarters.
* **Conversion.** A chunk that failed lost the song; the band moved 15 semitones where 3 give the same key; a
  limiter clipped every mix softly; the new lead sat 3 dB low. Each is mended, and a chunk that fails is handed
  back alone.

### 20.4 What was not changed, and why

* The pitch tracker's smoothing flattens breathy vibrato at 25 frames a second. A new tracker would mix two
  kinds of pitch in one run: it waits for the run after this one.
* The prepare stage's measurements are not pushed: a run on one machine does not need them, and a run that
  moves to a new machine prepares again (3 h 10 min on the B300, for 300 hours of speech; section 21.4).
* The flicker gate is about three times lenient at 93.75 frames a second. It reports and does not gate until
  the 71 takes of section 18.3 are measured again with it.

## 21. After the B300 run (2.9.3)

The first paid run, on one B300, made 9,806 pairs with the teacher and trained the singing model for 9 hours
(17,700 steps). Its score on held-out singers (sung flow) fell from 2.07 to 0.1047 at step 7,645, about 4 hours
in, and then rose again: 0.1266 at step 8,318, 0.136 at 9,753, 0.2256 at 17,439. Its pushes stopped going
through after step 7,600. 2.9.3 mends both causes, and a run can go back to its best weights.

### 21.1 The singer adversary ran away

The trunk was trained against a singer classifier through a gradient-reversal layer: the classifier learned to
name the singer from the trunk's pooled state, and the trunk learned to make the classifier's cross-entropy as
large as it could. A cross-entropy has no top. The trunk found that out: the singer adversary's loss went from 3
at the start to 24 by step 7,380 and past 400 later, with a classifier sure of the wrong singer every time. The
pooled state that served the flow decoder was pushed further and further out, and the flow loss rose with it.
The accent adversary had the same form, and nearly every clip's accent was `unknown`: it taught the content
stream against the label "unknown".

Now both are bounded (`regularize.confusion_loss`). The classifier learns from the pooled state detached, so it
cannot move it. The trunk learns only to leave the classifier guessing: each clip's guess, read through the
classifier's weights held still, is pulled towards the guess averaged over the batch. That is 0 once every clip
gets the same guess, and the pull stops there. A clip whose accent is not known is left out of the accent
adversary. No weight was added or renamed: a checkpoint of 2.9.2 loads as it is.

A test runs both forms on a toy trunk that has room the task does not use, as a 768M trunk has
(`tests/test_review_293.py`). Through gradient reversal, the task's error went from 0.0046 at step 1,500 to
0.27 at step 3,000, the features grew from a length of 1.8 to 17,700, and the classifier's loss reached 948.
With the bounded form the task's error went on falling, from 0.0034 to 0.0023, the features stayed at a length
of 31, and the classifier's loss at 1.4.

### 21.2 The Hub's storage filled up

Each push replaces the checkpoints and squashes the repo's history to one commit. The Hub still keeps every
earlier version of every file, and counts them against the owner's storage. The repo held 32 GB of files and 98
GB in all when the pushes began to fail ("storage limit"). From then on no checkpoint reached the Hub.

Now each push deletes, for good, the stored files that no branch, tag or pull request holds any more: before
the commit, after an attempt that failed, and after the squash (`free_old_versions`). It leaves alone a file
pushed in the last 15 minutes (another machine may be about to commit it) and the files of the push under way.
It deletes nothing when one file in the repo is not among the stored ones: two listings that do not name files
the same way would make everything look old. With `--no-squash` the history keeps the old versions, and so does
the clean-up. It never stops a push.

### 21.3 Going back to best.pt

`--from-best` (the cell's `RESTART_FROM_BEST`) starts the singing model again from best.pt, the averaged
weights that scored best, instead of from latest.pt. The optimizer's moments are not taken: they belong to the
steps left behind and would steer the weights back that way. The learning rate warms up again over a quarter of
the first warm-up. The averaged copy starts from best.pt's weights with its long memory. The patience starts
from zero, and an early end decided on the steps left behind is forgotten. The count of steps goes on from
latest.pt's, so the Hub takes the next push. The state gone back to is saved at once and kept as the backup
too: a loss that blows up later goes back to it, never to the steps left behind. Then best.pt's weights are
scored on the clips of this machine, and that is the score to beat. A new machine prepares the clips again, and
one clip more or less changes which clips are drawn to score on: the score best.pt was kept with, on the first
machine's clips, would be beaten there too easily, or never. It all happens once per run: a run that went back
goes on from latest.pt after a fault or a new start, with the flag still on.

### 21.4 What a second session costs

On a new machine the prepare stage runs again. On the B300 it took 3 h 10 min for 300 hours of speech and the
singing sets; the check took 8 minutes, the downloads 3, and the content units 18 seconds. The teacher's pairs
and the units come from the Hub. The machine that ran the first session kept its prepared folder only while it
existed: a terminated machine starts from the downloads.

## 22. Listening to best.pt (2.9.4)

best.pt of the B300 run (step 7,645) was heard converting singers it was never taught: four conversions between
the held-out VocalSet singers f2, f8, m3, m5 and m10 (female to male, male to female, male to male, female to
female), each sung in the voice of another and heard against another take of that singer. It sounded wavering,
breathy on low notes, and still like the singer it heard. Measured, with real singing alongside:

* clarity, the harmonics-to-noise ratio: 11.9 dB, where real singing has 19.3;
* notes lost, the sung frames that came out without a pitch: 9.7% (19% from female to male, 18% male to male);
* pitch wobble on held notes: 16.4 cents, where the source moves 10.9;
* timbre flutter, the frame-to-frame change of the spectrum on a held note: 0.100, the source 0.073;
* the voice, by speaker verification (WavLM base plus, fine-tuned for it): 0.729 from another take of the singer
  asked for and 0.680 from the singer heard. A singer's own two takes score 0.93 to 0.97, and two different
  singers of the same sex about 0.90.

### 22.1 What was wrong

* **The end of the flow's path was never learned.** The model was trained with logit-normal flow times, which
  put 1.4% of its lessons past 0.9 and 0.16% past 0.95: the stretch where the last noise is taken off the
  frames. Its frames kept that noise. Measured on the frames themselves, their fine structure was 0.078 against
  0.050 to 0.060 for real singing, and 32 flow steps (more of them in that stretch) were worse than 16. The
  noise sounds breathy and wavering, and on a low note, where the harmonics in the frames are a fine ripple,
  it drowns them: a male singer converted into his own voice, at his own pitch, came out at 6.1 dB with 24% of
  his notes lost, while every conversion that ended above 330 Hz stayed at 17 to 21 dB.
* **The content codes know the singer.** With 2,048 units the codes carry part of who sang them, and the
  conversion lessons of training mostly heard the same singer slightly moved (+-20%): the model learned to take
  the voice from the codes. The lesson that hears the words in another voice starts after 30% of the hours,
  8.3 hours into the B300 run: best.pt, from hour 4, never had it.
* **The tracker's jitter was sung.** The pitch track moves 13 to 21 cents from one frame to the next on a held
  note (the 90th percentile, more on a low voice), and the model sings what it is given.

What was not wrong: the vocoder (a real male take through it keeps 16.9 of its 17.5 dB), the separator and the
production steps (the model alone gave the same 7.3 dB), the texture of the new voice (7.3 dB with it, 7.1
without), the noise stream (four measurements of breath and noise, nothing of whose voice it is).

### 22.2 What a conversion does now

| (four conversions, one try each) | clarity | notes lost | in tune | wobble | flutter | voice: to target / heard |
|---|---|---|---|---|---|---|
| as 2.9.3 converted | 11.9 dB | 9.7% | 91% | 16.4 c | 0.100 | 0.729 / 0.680 |
| starting at 0.6 of the noise | 14.1 dB | 5.8% | 93% | 14.8 c | 0.084 | 0.774 / 0.733 |
| the path ended from 0.8 | 13.3 dB | 6.1% | 91% | 16.4 c | 0.094 | 0.785 / 0.728 |
| guidance 1 (instead of 2) | 12.4 dB | 7.0% | 91% | 15.2 c | 0.100 | 0.774 / 0.707 |
| 2.9.4: 0.6, ended from 0.7, steadied, hidden | 14.8 dB | 5.1% | 94% | 14.8 c | 0.081 | 0.780 / 0.683 |

* `TriStream.sample(temperature=, finish_at=, solver=)`: the converter and the fail-safe loop now start at 0.6 of
  the noise and end the path in one step from 0.7 (`SAMPLE_TEMPERATURE`, `SAMPLE_FINISH_AT`);
* `inputs.steady_melody`: the tracker's jitter is taken off a held note before the model sings it, nine tenths of
  a vibrato's depth kept;
* `Converter.hide_voice`: what the model hears of the vocal is played at the speed that moves its formants to
  the new voice's, within the +-20% training moved them by, as every conversion lesson hid the input's voice.

From male to female and female to female the result is now within 0.5 to 3 dB of real singing, with no notes
lost. Into a male voice it is not: 8.8 and 9.3 dB, 9% and 11% of the notes lost, and from male to male the
result is still nearer the singer heard (0.770) than the one asked for (0.712). Those are the model's own, and
the next run is for them.

### 22.3 What the next run does

* `--flow-times uniform` (the default now): the lessons fall as often at the end of the path as in its middle,
  about nine times as many past 0.9 as before;
* the cell's `VOICE_LESSONS`: the teacher's pairs 0.6 of the conversion lessons (0.4 before), the way round that
  hears the teacher's rendition and asks for the real take 0.7 of them (0.5), and the words heard in another
  voice 0.5 of the lessons (0.25), from the start of a run that goes on from best.pt;
* `pick_by_listening` at the end of training (`music/listen.py`): best.pt and the last averaged weights each
  convert held-out singers into each other's voices and are heard for the voice (speaker verification), the
  sound and the notes; the last weights become best.pt when their voice margin is 0.02 better and they sound no
  worse (`eval/pick.json`). The flow score that keeps best.pt measures a singer sung back in their own voice,
  and a run that learned voices better would otherwise have handed on its old best.pt.

### 22.4 Flat, and wavy: what the first listening missed

Heard next to the real singer, the 2.9.4 conversions sounded flat: clean, and lifeless. Nothing measured that.
Clarity, notes, pitch and voice all said better, and the colder sampler that made them better had taken the life
out of the top band. Two measures now hear it (`bench/metrics/liveliness.py`), each a ratio to the take the
conversion was made from, since a conversion keeps that performance:

* **tone movement**: how much the top band (4 kHz and up: the breaths, the s and the t, the air) moves over the
  voiced frames (its global variance, the measure of over-smoothed speech since Toda et al. 2007). Below 1 is flat;
* **warble**: how much the vowels' envelope (below 4 kHz, smoothed across bands so the harmonics moving with the
  melody are not counted) moves at 2 to 13 Hz. Above 1 is wavy: the "rowww rows" a listener described.

On conversions between held-out VocalSet singers (the first two rows: the four of 22.2; the others: eight, four
of them into a male voice, every variant on the same noise):

| | tone movement | warble |
|---|---|---|
| 2.9.3 as it converted (temperature 1) | x1.05 | x1.29 |
| temperature 0.6 | x0.90 | x1.21 |
| 0.6, ended from 0.7, steadied, hidden (2.9.4 first) | x0.91 | x1.25 |
| 0.6 in the notes, 1.0 in the top band | x1.07 | x1.29 |
| 0.5 in the notes, 0.9 in the top band | x1.02 | x1.27 |
| 0.6, the vowels' wavering calmed (`calm_warble`) | x0.90 | x1.13 |
| **2.9.4: 0.5 in the notes, 0.9 in the top band, calmed** | **x1.02** | **x1.14** |

Against the first 2.9.4 conversions on the same eight, the last row also has 15.1 dB of clarity (14.9), 6.3% of the
notes lost (7.2%; into a male voice 12.6%, from 14.2%), the words at 0.748 (0.743) and the voice where it was
(0.799 from the singer asked for, 0.733 from the singer heard).

The colder start flattened the top band and took a little of the warble off; no sampler took the warble off.
None of the knobs left it: the 2 to 13 Hz wavering is in the model's frames, 1.2 to 1.4 times the take's, and the
trunk's blocks are not the cause (the modulation at their rate, 2.93 Hz, and the jump at their edges are the
take's own).

* `inputs.band_temperature`, `SAMPLE_TEMPERATURE = 0.5`, `SAMPLE_TEMPERATURE_TOP = 0.9`: the notes' bands start at
  0.5 of the noise, the top band at 0.9, rising from 1.5 kHz to 4 kHz. Against one start of 0.6 for every band,
  on the eight conversions: tone movement x1.02 (x0.91), clarity 15.0 dB (14.9), notes lost 6.6% (7.2%), the
  voice's margin over the singer heard 0.080 (0.065), the words as they were (0.744 and 0.743);
* `postfilter.calm_warble`, `Converter.calm` (on by default): the vowels' envelope is followed in time and what
  moves at 2 to 13 Hz is scaled down to the take's own, term by term, never up (an exact split in frequency, the
  curves mirrored at their ends). What moves slower (the vowel, a crescendo) and faster (onsets), the harmonics and
  the top band are kept. On the eight conversions: warble x1.25 to x1.13, notes lost 7.2% to 6.4%, clarity 14.9
  to 15.0 dB, the words 0.743 to 0.746, the voice as it was (0.801 and 0.799);
* the pick by listening keeps no weights or sampler that sounds flatter or wavier than what it replaces (a guard
  of 0.1 on the two ratios' distance from 1), and the benchmark reports `liveliness_error`.

### 22.5 The low voice

Into a male voice the conversions stay breathy: 9 dB of clarity where real male singing has 15 to 17, and 13% to
14% of the notes lost. The vocoder is not why: a real male take through it keeps 16.9 of its 17.5 dB. The frames
are. A note's harmonics sit about three mel bands apart below 1 kHz in a low voice (nine in a high one), and their
comb is what the vocoder hears a note in. Fitted against a flat harmonic series on the melody asked for, real
singers' frames hold 0.50 to 0.66 of its depth, the conversions into a female voice 0.63 to 0.69, and those into
a male voice 0.37 to 0.46. Deepening the comb after the model, at the pitch asked for, gave 0.2 to 0.4 dB: the
vocoder does not hear a comb painted on. It has to be learned.

* `--low-band-weight 2` (the default): in the flow's loss, the bands below 1.5 kHz of a voiced frame sung below
  300 Hz count up to twice (fully from 150 Hz down). Each band's loss is still a squared error, so the frames the
  model should make do not move, only where its effort goes;
* with uniform flow times (22.3) the end of the path, where the fine structure of the frames is finished, is
  taught as often as its middle;
* the pick by listening also chooses the sampler (`SAMPLERS`): a model taught the whole path may sing better
  finishing it. The one heard best is saved with best.pt (`"sampler"`) and the converter uses it.

### 22.6 Controls for the person converting

`music/style.py`'s `VoiceStyle`, `swap_voice(style=)`, the swap command's flags and `notebooks/
tristream_convert_cell.py`. Every control changes what the model is given or how its sound is drawn; nothing is
painted on afterwards, and the defaults change nothing:

| control | range | what it moves |
|---|---|---|
| `strength` | 0 to 2 | the guidance on the voice (and the fail-safe loop's) |
| `depth` | -1 to 1 | the voice sample heard bigger or smaller, within the +-20% training moved voices |
| `breath` | 0 to 1 | how much of the new voice's breath and grit replaces the singer's |
| `liveliness` | 0 to 1 | the sampler, around the one the model sounds best with |
| `vibrato` | 0 to 2 | the vibrato's depth in the melody the model sings |
| `tune` | 0 to 1 | pitch correction of that melody (`tune_speed_ms` how fast) |
| `steady` | on, off | the tracker's jitter off held notes |

The model's ten slider inputs (breathiness, power, warmth and the rest) are not offered: training never gave it
any, so they move nothing it learned.

Three things the song swap did wrong until now. The fail-safe loop it goes through kept its own sampler (best.pt's
sampler and the style now reach it). It made one try, where a direct conversion made three (the first round now
makes `candidates` tries, and keeps the one heard nearest the voice, with the fewest pitch errors). And soft
consonants alone sent the take back unconverted: a female voice sung as a male one keeps less of the onsets'
flux by nature, failed the consonant check in all three rounds, and the swap returned the female voice. Soft
onsets no longer lead to the sketch or the take as it came in; the input's transients are put into the new voice,
and the report says the consonants are soft. A failure of the sound itself (buzz, pitch, glitches, the level, the
air) still falls back as before.

### 22.7 A review before the paid run (2.9.5)

* **Scores on two scales.** 2.9.4 changed the loss a held-out score is read from (uniform flow times, a low voice's
  bands counted twice). A run that went on from latest.pt kept the best score of the old loss: on the new scale no
  step could beat it (or every step did), and the patience would have ended a paid run with the old best.pt. The
  recipe a score is read with is now compared with the checkpoint's (`scoring_recipe`), and when it differs best.pt's
  weights are scored again on the clips here before training goes on (`--from-best` already did this when it went
  back).
* **The sampler pick.** It used the rule for weights, which asks for a better voice: a sampler draws the same
  voice, so a cleaner one could never be chosen. `listen.sounds_better` asks for 0.5 dB more clarity or 2% fewer
  notes lost, with the voice, the clarity, the notes and the tone as guards. The checkpoints it listens to are read
  on the CPU (latest.pt holds the optimizer too, beside the training's own model on the card).
* **Smaller ones.** Depth averaged a stereo voice sample's channels into one voice (it laid them end to end); the
  strength scales the fail-safe loop's climb in guidance as well as its start; a converter built by hand keeps the
  loop's own sampler (`Converter.sampler_set`); the liveliness measures read a wave on the card.

### 22.8 Two traps, and a published converter beside the model (2.9.6)

A note from outside named two ways this work could still fall short. Both are real, and neither showed in the
numbers above.

* **Hiding the singer heard too hard.** The converter plays what the model hears of the input at the speed that
  moves its formants to the new voice's (22.2), within the +-20% training used. Pushed further, it blurs fast
  consonants and the words with them. On the four pairs of 22.2 it cost 0.005 of the words measure: too few pairs
  to say it costs nothing. Two guards now. No pick at the end of training may take a better voice at the cost of
  the words (the content model's features of the result against the take's, aligned: 0.02 at most) or of the
  consonants (the take's onset flux kept: 0.1 at most). And the end of training converts every held-out pair a
  second time without hiding. When that keeps clearly more of the words (0.01) or the consonants (0.05) and gives
  up nothing else (0.01 of the voice at most), best.pt is saved to convert without hiding.
* **A few pairs are not a verdict.** Four or five conversions can confirm a fix. They cannot rank a model. The pick
  and the evaluation now hear every held-out singer sung into every other: VocalSet's five benchmark singers make
  20 conversions (12 into a man's voice, 8 into a woman's), and other held-out singers raise it to 30. Every
  number is also given for men's and women's voices apart.
* **A published converter beside it.** After training, SoulX-Singer-SVC (Soul AI Lab, Apache-2.0, the teacher of
  the conversion lessons) converts the same pairs, one draw each on the same noise, and both are heard by the same
  judges (`eval/head_to_head.json`). `eval/blind`, pushed with the scores, holds each take, the voice asked for,
  and the two results as A and B in an order drawn for each pair; the key is in `key.json`, for people to listen
  before they look. With `--soulx-eval` (the cell's `SOULX_EVAL`) both are also compared on SoulX-Singer-Eval: 50
  singers neither model was taught, 25 singing in Mandarin and 25 in English, put with the low or the high voices
  by their pitch. It is licensed CC BY-NC 4.0, so it is off by default, never trained on, and its sound stays on
  the machine.

None of this makes the model better by itself, and a few dozen conversions do not crown anything. HQ-SVC (AAAI
2026), the other converter the note named, publishes its code and weights (Apache-2.0) but runs from its own code
and environment; it is not wired in here, so it is not compared yet. A claim against either converter waits for
people to do the blind listen.

Checked here on a CPU: best.pt of the B300 run (taught before the 2.9.4 lessons) against the real SoulX-Singer-SVC,
on two held-out pairs (f2 sung as m3, m3 sung as f2), heard by WavLM, through the same code the run uses:

| | TriStream best.pt | SoulX-Singer-SVC |
|---|---|---|
| the voice asked for | 0.60 | 0.93 |
| into the man's voice: asked for (the singer heard) | 0.50 (0.75) | 0.94 (0.39) |
| clarity | 18.0 dB | 19.6 dB |
| notes lost | 0.2% | 0.9% |
| words kept | 0.61 | 0.71 |
| consonants kept (onset flux) | 0.73 | 0.74 |
| warble, against the take | x1.02 | x1.18 |

The published converter takes on the new voice far better, a man's voice most of all, where this best.pt still
sounds like the woman who sang. It keeps more of the words too. This best.pt loses fewer notes and wavers less.
Two pairs say little about a model, but a gap this wide is not noise: the next run's voice lessons (22.3) are
where it has to close, and the head-to-head at the end of that run says whether it did.


## 23. A real song, and scores that only go up (2.9.7)

Three things came from the owner after 2.9.6: a whole song of his own swapped into another voice and listened to
(the handover's section 4b), the plan for the next paid run, and one complaint about every score so far: "one
keeps going up while another goes down; it is like rolling dice." This section is what was built for each, with
what was measured and what was not done.

### 23.1 The song went up an octave

The song's lead is a man singing between 123 and 279 Hz. It came back twelve semitones up, in falsetto, with
beeps in it. The voice shown was ten seconds of a man singing held notes at 178 to 287 Hz. Two causes, both
needed, both measured on that song's pitch tracks:

* The reference's pitch covers 8.3 semitones, under the 9.5 that reads as sung. So it was read as speech, and a
  voice is taken to sing well above where it speaks.
* Read as sung, the range that ten seconds show (142 to 426 Hz) ended above 37% of the line, and an octave up
  left a little less of the line outside (a cost of 1.22 against 1.66). So the octave was taken.

The fixes are in `helix_lm.music.key`. A reference with 95% of its voiced frames in unbroken runs of half a second
and more is sung, whatever its spread (`long_runs`; speech breaks its voicing at consonants and pauses). And the
melody moves by whole octaves only when that clearly helps: what is left outside the range is at most half of
what is outside now, and no more than half of it is above the range (`plan_key`). A number of semitones given as
the key still moves it as asked. The convert cell has `VOICE_KIND` to say what the reference is.

On real references (VocalSet sung and spoken takes, Emilia and two more spoken clips, cut to 4 s and 10 s) and
four melodies, the plan made untold against the plan made when the kind is told:

| | before | now |
|---|---|---|
| sung references, the same plan | 252 of 312 | 303 of 312 |
| spoken references, the same plan | 149 of 168 | 146 of 168 |
| sung references read as sung | 43 of 78 | 74 of 78 |
| spoken references read as spoken | 29 of 42 | 27 of 42 |

Then 50 seconds of the song itself, the same weights and the same reference, with 2.9.6 and with the fix:

| | 2.9.6 | with the fix | the take |
|---|---|---|---|
| melody moved | +12 semitones in 9 of 10 windows | 0 | |
| narrow steady tones not in the take (beeps) | 0.98 s | 0.10 s | |
| loudness contour against the take's (correlation) | 0.81 | 0.948 | |
| dynamic range | 24.4 dB | 23.2 dB | 19.6 dB |
| the loudest tenth above the rest | 11.0 dB | 9.7 dB | 8.5 dB |
| voice against the voice asked for (WavLM) | 0.528 | 0.548 | |
| voice against the singer of the take | 0.752 | 0.883 | |

Six chunks, none failed its gates and none was the sketch. The beeps and most of the flattened dynamics were the
octave. The voice was not: with the melody where the singer sang it, the result is heard nearer the singer of the
take than before (0.883) and hardly nearer the voice asked for (0.548). A man's voice into a man's voice is where
the model changes least, and no setting at conversion fixes that. It is the next training run's work.

A long conversion now also says where each chunk that was handed back or sketched lies in the song, and which
gates its last take failed (`Converter.chunks`; in the report as `(0:36.0 to 0:45.2: pitch, robotic)`).

### 23.2 The judge says when it is missing

Voice match is heard by WavLM's speaker verification (`microsoft/wavlm-base-plus-sv`). Until 2.9.7 it resampled
with torchaudio, which a machine can lack with everything else in place, and any failure to load came back as
"no judge": the listening went on with the model's own speaker encoder, on another scale, without a word. On the
B300 that is what happened.

Now the judge needs `transformers` and its weights and nothing else. When it cannot be loaded,
`Judge.speaker_verification` raises `JudgeUnavailable` with the reason, and whoever asked says so: a listening in
training is skipped with a line in the log (after three in a row there are no more), the end pick hands on the
weights that hold the highs or leaves best.pt as it is, a conversion's report says "the voice not heard" and why.
Nothing takes its place unasked. `HELIX_LISTEN_JUDGE=encoder` asks for the model's own
encoder by name, for tests and machines without a network; such a judge is named with a hash of its weights, and
what one judge heard is never held against what another heard.

The tries of a conversion are picked by the words, the pitch and the consonants, with the voice heard by this
judge. The model's own speaker encoder no longer picks (see 23.5 for what that is worth).

### 23.3 Scores that stay

The benchmark's conversions were already made on fixed noise, so the dice were not there. They were in how the
weights handed on were chosen: best.pt was the checkpoint with the best flow score, which says nothing of the
voice, and one listening at the end could trade one measure for another (its rule allowed up to 1 dB of clarity
and 0.02 of the notes to be given up for 0.02 of voice).

The lock replaces that. Every `--listen-hours` (2 by default) the averaged weights convert the held-out pairs,
each on the same noise as at every other listening, so two listenings differ by the weights alone. Nine measures
are locked, and the voice of each group (men's, women's) besides:

| measure | counts as moved by |
|---|---|
| voice, and voice less the singer heard (margin) | 0.01 |
| voice of one group | 0.02 |
| words kept | 0.01 |
| consonants kept (onsets, capped at 1) | 0.03 |
| clarity | 0.5 dB |
| notes lost | 0.005 |
| tone against the take's (liveliness) | 0.05 |
| pitch off | 3 cents |
| frames far off pitch | 0.005 |

Weights are kept (as `voice.pt`, with the highs in its sidecar) only when no locked measure falls under its high
and at least one rises. The highs are the best of everything kept. A high that a listening could not measure
counts as fallen. At the end of training `voice.pt` is handed on as best.pt. The settings saved with the weights
(the sampler, whether the singer heard is hidden, and now the strength: 1.0, 1.5 or 2.0) are taken only when
their own rule says better and no high falls. `eval/listen.json` holds every listening, what it scored, and which
highs kept it out.

So what is handed on from one stage to the next cannot score lower in anything locked. The highs are heard
again, on the weights that hold them, when they were heard another way (another judge, other pairs, another
version of this code): the log says so, and what those weights score then are the highs. The price of the lock
is that weights with a much better voice and slightly fewer words are not kept; the listening log shows them,
and a person can decide.

The suite keeps highs too: `bench/records.json` holds each main metric's best, and a run says which are at their
highs and which are under them.

Checked on a CPU with tiny weights and listenings set by hand (the numbers are a script's, not a model's): the
weights handed on last time (voice 0.74, clarity 17.9 dB), this stage's best by the flow score (voice 0.80,
clarity 16.9 dB) and the last averaged weights (voice 0.82, words 0.03 lower). 2.9.6 hands on the second: the
voice goes up and the clarity goes down a decibel. 2.9.7 hands on the first, and every high is held. The
training loop's own listening, the pick, a pick that cannot listen and the pushes are covered in
`tests/test_review_297.py`.

### 23.4 The next model of the family

The run after this one trains TriStream-2.1 from TriStream-2's weights. Three things stood in its way.

* `--from-best` went back to best.pt once, ever: the Hub's checkpoint already carries a `restarted_from`. A
  release other than the one the checkpoint was trained as (`--release 2.1`) now goes back once more, for it.
* The teacher made no pairs once a model had trained. For a new release it plans again (`--teacher-pairs`).
* **GTSinger** (`AaronZ345/GTSinger` on the Hub, CC BY-NC-SA 4.0): 20 singers (11 women, 9 men), 9 languages,
  each take with its technique, and spoken takes of the same words. It is one of the non-commercial sets, used
  only when a run is told to train on them, and weights trained on it are CC BY-NC-SA too (the model card says
  so). Every folder of the set numbers its takes from `0000.wav`, so each take is given a name of its own from
  its place (`EN-Alto-1_breathy_<hash>_0003.wav`). The set counts as fetched only when at least 18 singers and
  20,000 takes are there.

What the teacher's pairs on the Hub turned out to be: 16,098 made in 0.56 h, 9,806 kept. 71% of the kept pairs
go into 15 sung voices and 29% into 1,212 spoken voices, a few each. A pair into a voice shown by speech teaches
in one direction only: the rendition is heard and the real take is asked for (a spoken voice gives the judge
nothing to check the rendition's voice against, 23.5). So the voices the model is asked to produce are the
singers with real recordings, and in the forward lessons the teacher's renditions of those same 15 sung voices.
Pairs into speakers vary what is heard, not what is asked for. More voices to become therefore come from more
singers with recordings (GTSinger's 20), not from more pairs into speakers.

### 23.5 What the judge's number is worth, and three tries

The owner's bar for a release is a voice match of 0.90. On real VocalSet takes, two clips of one singer score
0.81 at the median by this judge (a tenth of them under 0.72, a tenth over 0.89, the highest 0.94), and clips of
two different singers 0.74 (a tenth over 0.86). A singer against the same person speaking scores 0.69, and
against another person speaking 0.61: spoken references cannot be told apart by it. So 0.90 on held-out pairs is
above what two real takes of the voice reach, and a result that scored it would be nearer the one clip shown
than the singer's own other takes are. The head-to-head now prints, beside each voice score, what two real takes
of the voice asked for score on the same pairs (`real_takes`), so that the number is read against it.

Three tries, picked the 2.9.7 way, were measured on four held-out conversions, the voice heard against another
take of the singer asked for:

| | voice |
|---|---|
| the first take | 0.736 |
| a take on average | 0.743 |
| the take 2.9.7 picks | 0.726 |
| the take the model's own encoder would pick | 0.744 |
| the best take there was | 0.765 |

Four conversions cannot tell 0.726 from 0.744. They do show that neither way of picking finds the best take, and
that three tries bring no gain in voice over one. The tries still guard the words, the pitch and the consonants.
`TRIES = 1` is three times faster on a CPU.

### 23.6 What was not done

* A chunk that fails its gates is not yet tried again with more tries and a lower strength before it is handed
  back. Its time and the gates it failed are in the report now.
* Breath and grit are still taken from the reference whatever its length. Nothing measured says when they should
  not be.
* Nothing makes the result follow the take's loudness beyond what the model does. With the octave fixed the
  contour correlates 0.948 with the take's.
* The output is still mono at 24 kHz.
* `register.tract_scale` reads the vocal tract of the woman in the listening pairs as longer than the man's
  (1.239 against 0.784). It is used when the singer heard is hidden and in the register plan. Not fixed: it needs
  its own measurement on more voices first.
* Training stops by hours. A stop when the listenings stop rising is not built; the listening log is there for a
  person to read.
* There is no loss in training that asks for the judge's voice directly.

## 24. A review of 2.9.7, answered (2.9.8)

On 6 December 2026, before the paid run, the owner sent a review of the 2.9.7 cell: five reasons the run could
still fall short of the published converters, and two things to check before starting it. Each was read against
the code and measured where a CPU could measure it. One fault that was not in the review turned up on the way,
and it would have stopped the run. This section says what the review had right, what it had wrong, and what
2.9.8 builds. Nothing here was trained on a GPU; 24.8 lists what that leaves unproven.

### 24.1 The check would have stopped the run

2.9.7 made GTSinger a set the run trains on. The data stage fetches it from the Hub. The check before it still
asked every set for its Zenodo record, and GTSinger has none: a `KeyError`, raised a second time inside the
handler that was meant to report it. With `NONCOMMERCIAL = True`, which is how the cell is set, and GTSinger not
yet on the disk, the run ended at its check with a traceback, before it trained.

On the 2.9.7 commit, with Zenodo answered by a stand-in and an empty disk:

```
check: esmuc answers ...
KeyError: 'zenodo'        (stage_check, twice)        check marker: False
```

On 2.9.8, against the real Hub:

```
check: gtsinger answers (40,948 files listed in AaronZ345/GTSinger on the Hub, 36 GB)
check: passed             check marker: True
```

No test of 2.9.7 ran the check stage with the licensed sets on. Two do now, and the rehearsal test runs with
them on as well.

### 24.2 Risk 1: the lock can turn away the best weights

The review: the lock is zero-tolerance, so a clarity wiggle of 0.1 dB or a dip of 0.01 in the consonants on the
step where the voice jumps would lose that step, and since old checkpoints are pruned, the weights are gone.

What is wrong in it: the lock is not zero-tolerance. Each measure has a slack (23.3): 0.5 dB of clarity, 0.01 of
the words, 0.03 of the consonants, 0.005 of the notes lost, 0.05 of the tone, 3 cents of pitch. A clarity
wiggle of 0.1 dB is not a fall, and neither is 0.79 against 0.80 in the consonants.

What is right in it: a step that is far better in voice and worse than the slack in one other measure is turned
away. The review's own example is one: step 27,946 lost 0.6 dB of clarity. And what the lock turned away was
written over at the next save, so nobody could choose it.

The slack is not widened. A wider slack lets a score slide, which is what the lock is there to stop. The weights
the lock turns away are kept instead:

* `contender.pt` holds the best weights the lock turned away that take on the voice clearly better (the margin
  of the voice over the singer heard up by 0.02 or more) and give up no more than the pick allowed before there
  was a lock (1 dB of clarity, 0.02 of the notes, 0.1 of the tone, 0.02 of the words, 0.1 of the consonants).
* It sits beside `voice.pt` in the run folder and on the Hub, with what it scored, what fell, and the highs it
  was held against. `eval/listen.json` marks the listening it came from.
* It is never handed on by itself. The end of training says in `eval/pick.json` and in the log what it scores
  beside the weights handed on, and the head-to-head hears it on the same conversions as best.pt and the
  published converter.
* When the locked weights pass it, the log says so and it stops being offered.

So the choice the review asks for is there to make, with both sets of numbers, after the run.

### 24.3 Risk 2: more pairs are not more voices

The review is right, and 23.4 had said the same: the teacher's pairs put the training singers in each other's
voices. They add no voice. As the cell is set, the voices that sing are VocalSet's 15 and GTSinger's 20.

What published systems are trained on, from their papers:

| system | trained on |
|---|---|
| SoulX-Singer ([arXiv 2602.07803](https://arxiv.org/abs/2602.07803)) | 42,000 h of singing |
| Seed-VC ([arXiv 2411.09943](https://arxiv.org/abs/2411.09943)) | Emilia, about 101,000 h of speech |
| YingMusic-SVC ([arXiv 2512.04793](https://arxiv.org/abs/2512.04793)) | 2,000 h of speech from Emilia, about 230 h of solo singing from six sets, and multi-track songs of its own |
| TriStream-2.1, as the cell is set | 300 h of speech (about 4,100 speakers), about 90 h of singing by 35 singers, and from 2.9.8 the sets below |

A run of 49 hours on a disk of 231 GB cannot close that by size. What it can add is voices that sing.

**Two sets were added.** ACE-Opencpop and ACE-KiSing ([arXiv 2401.17619](https://arxiv.org/abs/2401.17619);
`espnet/ace-opencpop-segments` and `espnet/ace-kising-segments` on the Hub, open, CC BY-NC 4.0) are the scores of
Opencpop and KiSing sung again by a singing synthesizer, ACE Studio, in 30 and in 34 voices. One of the 34 is
the singer the others follow. They are renditions and not people, and every place that names them says so.
ACE-KiSing's voices carry the names of the synthesizer's voice library, some of them known virtual singers;
`--skip ace-kising` trains without that set.

Measured on the sets themselves before anything was built:

| | |
|---|---|
| train split of ACE-Opencpop | 100,510 phrases of 30 singers in 89 shards, about 125 h |
| train split of ACE-KiSing | 24,362 phrases of 34 singers in 19 shards, about 24 h |
| the same phrases in every voice | yes, but for 50 phrases of one voice in each set (the validation split) |
| one phrase in two voices, number of samples | the same, 410 of 410 |
| one phrase in two voices, where the loudness peaks | 0 ms apart at the median, within 20 ms for 153 of 156 |
| a phrase | 4.4 s at the median |

What the run does with them:

* **Fetch** (`fetch_ace`): the train shards are read with pyarrow, four at a time. Three consecutive phrases of a
  song are joined into one take (12.7 s at the median; a lesson is 12 s, and one phrase would leave two thirds
  of it silent). A take's name says which phrases it holds, the same for every voice. Takes are kept as FLAC:
  the same samples in 48% of the room. A shard is deleted once unpacked, is not fetched twice, and one that
  fails leaves the set "not whole" for the next try. Against the real Hub, ACE-KiSing whole came in 30 seconds.
* **`--ace-hours`** (30 of the 149): the same takes are kept for every voice, so each voice still has the
  others singing what it sings. 30 hours are about 50 minutes of each ACE-Opencpop voice and 8 of each ACE-KiSing
  voice. The disk decides the number: the run fills about 215 GB of the 231 GB the machine had free.
* **The sampler** holds these renditions to a quarter of the sung clips drawn (`--ace-share`), whatever their
  number. They add voices. They do not get to outnumber the recordings of people.
* **No ACE voice is held out.** The score and the listenings stay people, and the same people as before, so a
  listening of 2.9.8 means what a listening of 2.9.7 meant.
* **The teacher leaves them out**, as takes and as voices. Its pairs were planned over every sung training
  clip, and with these sets among them about a fifth of the 28,000 pairs would have been the published
  converter singing a synthesizer's takes or into a synthesizer's voice. The teacher sings takes of people in
  the voices of people; the ACE sets have the lesson of 24.4 instead.
* **The check** asks the Hub for both sets and for pyarrow before the run.

Looked at and not taken:

| set | why not |
|---|---|
| M4Singer, OpenSinger | not taken in 2.9.8, which read them as given on application. That was wrong: their authors' pages link the archives (section 25, 2.9.9) |
| JVS-MuSiC (100 singers) | its terms do not allow passing it on, and it is kept on a drive that needs a person |
| `laion/singing-voice-1k` (146,640 clips made by a song model) | nothing measured says its voices are clean enough to be asked for |
| LibriTTS-R (2,456 speakers, CC BY 4.0) | speech, and Emilia already gives 820 speakers for each 68 h |
| more hours of Emilia | each 68 h is 14 GB more on the disk and 21 minutes more of prepare; the disk has no room left for it beside the sets above |

### 24.4 Risk 3: the content model knows the singer

The review: HuBERT's features keep some of the singer heard, and the run relies on the teacher's pairs and the
lesson in another voice to teach the model to ignore it.

The symptom is real, and it is this model's main fault. Into a man's voice, best.pt of 2.0 was heard at 0.50
from the voice asked for and 0.75 from the singer of the take, where the published converter was heard at 0.94
and 0.39 (22.8). On the owner's song the result was 0.548 from the voice asked for and 0.883 from the singer
(23.1). The result stays the singer it heard.

What already works against it: the model is not given HuBERT's features but the nearest of 2,048 units, which
drops much of the voice; every conversion lesson hears its input at another speed, so its formants are another
singer's; and the 2.1 run gives six tenths of the conversion batches to the teacher's pairs, where the voice
heard is not the voice asked for. Each of those is something made: a speed change, or a rendition.

What 2.9.8 adds is the same lesson with nothing made for it. Of the conversion batches, a
tenth (`--parallel-share`) hear a take in one voice of the ACE sets and are asked for another voice's take of
the same phrases, cut at the same place, and shown that voice by another of its takes. The content codes come
from one singer and the frames asked for from another, on the same words and the same notes. The take asked for
is never the one that shows the voice, and both singers are ones the model trains on. What is asked for is a
synthesizer's rendition, which is why it is a tenth and not more.

The content model itself is not changed. A model learns what each unit number means, so other units are another
model, trained from the start (3b). The evidence that another content model would help singing is also mixed:
ContentVec led in the Singing Voice Conversion Challenge 2023 and did not in later comparisons, and the top
systems of the 2025 challenge ([arXiv 2509.15629](https://arxiv.org/abs/2509.15629)) pair a language model with
a diffusion decoder, which is another design altogether.

### 24.5 Risk 4: no loss asks for the voice directly

The review: the flow loss does not ask for the voice, YingMusic-SVC adds Flow-GRPO to optimise similarity, and
without something like it the last 0.05 will not come.

Three things in that needed checking.

**There is such a loss.** Since 2.6.2 each step's own estimate of the frames is read back by the model's speaker
encoder and held to the voice shown (`voice_check`, `--voice-weight`), beside the checks for words and pitch.
What is true is that the ear is the model's own small encoder, not the judge.

**Flow-GRPO did not raise similarity in its own paper.** YingMusic-SVC's table gives speaker similarity 0.804
before the reinforcement step and 0.800 after it. What that step raised was the aesthetics score.

**A direct gradient from a speaker-verification model mostly fools that model.** This was measured. Real frames
of one voice were moved, as free numbers, down the gradient of (1 − cosine to another voice's clip), heard
through BigVGAN by one speaker-verification model. A second model, which the frames were not optimised against,
then read the same sound. Voices are six of ACE-KiSing's, two seconds each, 24 steps
(`scripts/voice_loss_probe.py` repeats it on any folder of prepared takes).

| the loss is heard by | that model's cosine to the voice asked for | the other model's, on the clip shown | the other model's, on a take never shown | frames moved |
|---|---|---|---|---|
| UniSpeech-SAT (read by WavLM, 4 pairs) | +0.384 | +0.066 | +0.063 | 0.11 |
| WavLM, the judge itself (read by UniSpeech-SAT, 3 pairs) | +0.468 | +0.098 | +0.079 | 0.11 |
| UniSpeech-SAT and wav2vec 2.0 together, through random shifts, levels and noise (read by WavLM, 3 pairs) | +0.222 | +0.069 | +0.050 | 0.11 |

The frames moved by a tenth of their spread, which is hardly a change to the sound, and the model the loss was
heard by went to 0.99 from wherever it began (0.38 to 0.80). The model that was not optimised against heard a
fifth of that. Heard by
two models at once, through changes a real voice survives, the gain by those two was smaller, and the third
model still heard 0.05 to 0.07. So of what such a gradient finds, 0.05 to 0.07 is the voice and the rest is a
way to please the model it is heard by.

What follows:

* **The judge must never be trained against.** A loss heard by WavLM could take the number the release is held
  to into the 0.90s, and the number would stop meaning that the voice is nearer. This is now a rule in the
  handover (3b).
* Frames moved freely are the worst case. A model's steps are also held by the flow loss, and the part of the
  gradient that is the voice points the same way on every clip, where a blind spot differs from clip to clip.
  DMOSpeech ([arXiv 2410.11097](https://arxiv.org/abs/2410.11097)) shows it can work: a loss from a
  speaker-verification model, distilled into the generator's own latent space and applied to a few-step
  generator that is also held to its teacher's distribution, raised speaker similarity, and listeners heard
  the gain.
* It is not built into the paid run. It decodes sound in the training step, which no run of this model has
  done, and what it does to the voice and to the memory on the card can only be found with a GPU: a short run
  with it and one without, heard by a model it was not trained against. That is a run of its own.

What the research does point to for the voice of a singer never heard is not a loss but a better description of
the voice. Seed-VC gives its model the timbre vector of a speaker-verification model trained on 200,000
speakers beside the prompt's frames, and names that pair as why it generalises. TriStream's vector comes from a
small encoder trained with the model on the run's own voices. A pretrained voice vector beside it, starting at
zero as 3b asks, is the first thing to try for the voice, with a GPU for two short runs side by side. It is not
in 2.9.8: a part added to a model that is already trained is used only as far as it lowers the loss on voices
the model already knows, and whether that carries to a new voice is what the two runs would have to show.

### 24.6 Risk 5: the strongest comparison was switched off, and what 0.92 measures

The cell now has `SOULX_EVAL = True`. After training, the model and SoulX-Singer-SVC convert the same pairs made
from the 50 singers of SoulX-Singer-Eval, as well as the 20 from VocalSet. The pairs are this program's: each
singer's first segment sung in the voice of another, shown that singer's first segment and heard against the
second. The set is CC BY-NC 4.0, is only listened to, and its sound stays on the machine.

Reading the published number needed one more thing. SoulX-Singer reports a speaker similarity of 0.92. Its
evaluation code (`Soul-AILab/SoulX-Singer-Eval`, `eva_server.py`) computes `prompt_gen_cos_sim`: the result
against the very clip that showed the voice, by `microsoft/wavlm-base-plus-sv`. That is the same judge as here,
but the listenings here hear the result against another take of the singer, which is the harder number: two
real takes of one singer score 0.81 at the median on VocalSet (23.5).

So every listening now carries both. `voice` is the result against another take, and it is what the lock
holds. `voice_shown` is the result against the clip shown, as published results measure it. It is reported and
not locked. On four conversions of TriStream-2.0 the two were 0.74 and 0.75: the model is not near 0.92 by
either.

**What real takes score on SoulX-Singer-Eval.** The set was fetched and its 50 singers' two segments were heard
by the judge, with no converter in between:

| | mean | median | a tenth under | a tenth over |
|---|---|---|---|---|
| two real segments of one singer | 0.917 | 0.928 | 0.857 | 0.971 |
| two different singers of the set | 0.721 | 0.763 | 0.472 | 0.922 |

English singers 0.915, Mandarin 0.919, low voices 0.896, high voices 0.923; 37 of the 50 are at 0.90 or more.
So the 0.92 that SoulX-Singer reports is what a singer's own second segment scores on that set. Its two
segments are cut from one recording; VocalSet's takes of a singer are different exercises, and score 0.81.
This settles what the owner's bar means. On SoulX-Singer-Eval a voice in the 0.90s is a result as near the
singer as the singer's own other segment, and it is a fair bar. On VocalSet the same bar is 0.81, and 0.90
there is above what real takes reach (23.5). The head-to-head prints both suites, each with what its real takes
score (`real_takes`), and the bar of 1.01 times the published converter on each.

**The bar.** The owner's goal for the release is the voice in the 0.90s and every benchmark at 1.01 or better.
The head-to-head now holds each measure to that: TriStream better than the published converter by a hundredth
of the converter's value or more, where more is better and where less is. It says how many measures meet it and
names the ones that miss, for best.pt and for contender.pt:

```
[head-to-head] TriStream against SoulX-Singer-SVC on held-out singers: 6 of 10 measures at 1.01 times or
better: voice 0.97x (0.752 against 0.774) MISSED; words 1.03x (0.870 against 0.845); ...
```

(The numbers in that line are made up to show its shape.) The reading of "1.01" as a ratio to the published
converter on each measure is this program's, and `eval/head_to_head.json` gives the numbers under `bar` for
any other reading. It measures the goal. It does not reach it.

### 24.7 What a run on 2.9.8 costs more than one on 2.9.7

| | more |
|---|---|
| the data stage | about 54 GB through the machine for the two sets, deleted as it is unpacked: a few minutes |
| prepare | about 8,500 takes: a quarter of an hour |
| the disk | about 13 GB (215 GB in all; the machine had 231 GB free) |
| training | nothing: the lessons take the place of other conversion lessons |
| the end | SoulX-Singer-Eval: 60 MB and 50 conversions by each converter |

`ACE_HOURS = 0` in the cell trains without the two sets, and then without the lesson on takes sung alike.

### 24.8 What was not done, and what is not proven

* Nothing in 2.9.8 was trained on a GPU. That the ACE voices and the lesson on takes sung alike raise the voice
  match on singers never heard is a reasoned bet, and the listenings every two hours are what will show it. The
  lock means the run cannot hand on weights that score worse than the ones it started from.
* What is asked for in those lessons is a synthesizer's rendition. That is why they are a tenth of the
  conversion batches and the renditions a quarter of the sung clips at most.
* A loss that asks for the voice by a speaker-verification model is not built (24.5), and neither is a
  pretrained voice vector beside the model's own.
* The content model is HuBERT's units, as before.
* The speech is 300 h, as before. The disk is what limits it.
* M4Singer and OpenSinger were left out as sets given on application. They are not: section 25 (2.9.9).
* The three items left open by 2.9.7 are still open: a chunk that fails is not retried harder before it is
  handed back, breath and grit are taken from the reference whatever its length, and nothing makes the result
  follow the take's loudness beyond what the model does.

## 25. Two more sets of people singing, fetched by the run (2.9.9)

Asked for by the owner on 7 December 2026, for the run after 2.1 on a 500 GB disk: code that fetches the extra
sets by itself. This section is that code. The run it is for has not been planned yet; its hours and its release
name wait for the results of the 2.1 run.

### 25.1 What was wrong in section 24

24.3 and 24.8 said the authors of M4Singer and OpenSinger give access on application. Their own pages, read on
2026-12-07, say otherwise. `github.com/M4Singer/M4Singer` links a Google Drive file "for free use" under
CC BY-NC-SA 4.0 ("if you are using M4Singer, it means that you have accepted the terms of license").
`github.com/Multi-Singer/Multi-Singer.github.io` gives "a Google Drive share link for all the applicants" for
OpenSinger under CC BY-NC-SA ("anyone who downloads this dataset will be deemed to agree to the dataset sharing
license"). Both ask for their paper to be cited. The run takes the archives from those two links and from
nowhere else. Copies on other accounts are still not used.

### 25.2 What the archives hold

Read from the archives themselves on 2026-12-07 (the zip's directory by ranged requests; the tar by streaming):

| | M4Singer | OpenSinger |
|---|---|---|
| the file | `m4singer.zip`, 8,786,016,380 bytes | `OpenSinger.tar.gz`, 14,046,666,684 bytes |
| takes | 20,896 WAV files, 11.1 GB, 44.1 kHz mono | not counted whole: Drive cut the pass off. The first 500 MB hold 1,561 WAV files, which scales to about 44,000 |
| singers | 20: Soprano 1 to 3, Alto 1 to 7, Tenor 1 to 7, Bass 1 to 3 | men numbered up to 27 and women up to at least 40 were seen; not counted whole |
| layout | `m4singer/<Voice-N>#<song>/<nnnn>.wav`, with `.mid` and `.TextGrid` beside each | `OpenSinger/<Man or Woman>Raw/<n>_<song>/<n>_<song>_<k>.wav`, with `.lab` and `.txt` |
| a take | a phrase of a song, 6 s on average | a phrase of a song |

Real takes of four singers of each were pulled out and put through the fetch and the prepare stage: 19 of 19 and
13 of 13 accepted.

### 25.3 Google Drive refuses, and what the run does about it

On the day this was built Drive stopped handing both files out: "Quota exceeded. Too many users have viewed or
downloaded this file recently ... it may take up to 24 hours." First it refused requests for the whole file while
still answering ranged ones, then it refused ranged ones too, then it answered again, then it refused in the
middle of a pass. A paid run cannot depend on that. So:

* **`--sets-repo`** (the cell's `SETS_REPO`): a dataset repo of the run's own account, private, that keeps the two
  archives as `sets/<file>`. It is asked first. The first run that gets an archive from Drive puts it there
  before unpacking it, with a note of where it is from and its licence. Every later machine fetches that copy at
  the Hub's speed and never asks Drive.
* **From Drive** the program's own downloader is used: sixteen ranged connections, resumed where they stopped,
  and only passes that gain nothing count against it. Before it starts, one byte is asked for, so that a refusal
  is said in Drive's own words and not as a broken file.
* **The check before the run** asks for each archive the same way and stops the run, before any hour is spent,
  when neither the repo nor Drive has it. It says the three ways on: run again later, put the file in the repo by
  hand, or `--skip` the set.
* **What is taken is checked**: the size to the byte against the size read on 2026-12-07 (a file of another size
  is not taken), a sha256 where one is known, every member's checksum as the zip is unpacked, the gzip's own at
  the end of the tar, and then the number of singers and of takes against the archive's own. A set that is not
  whole is not marked as fetched, and the data stage goes on with it at its next try, as with every other set.

### 25.4 How the takes are used

* A take keeps a name of its own (`Alto-5_<song>_0025.wav`, `Man-24_<song>_7.wav`; the song is eight letters of
  a hash, so the names are plain ASCII). The men and the women of OpenSinger are numbered apart, so `Man-3` and
  `Woman-3` are two singers.
* They are singing by people, recorded in a studio: prepared as GTSinger is, with no dryness gate, and the
  teacher may sing their takes and into their voices.
* **None of their singers is held out.** The hash that splits singers would have held a twentieth of them out,
  and the validation score of a model that is trained on would then be of other singers than before. The
  listenings and the head-to-head are on VocalSet's five and SoulX-Singer-Eval's fifty, as before.
* Each singer is counted as a man or a woman in the listenings' sums by its name.
* M4Singer is one of the sets of the benchmark suite's `full` tier (`--data`, research licences). A model trained
  with 2.9.9's sets has heard those singers: its `full` scores on M4Singer are not of unheard voices, and must
  be said so where they are shown.

### 25.5 What it costs

| | |
|---|---|
| to fetch | 22.8 GB |
| on the disk while unpacking | 51 GB (each archive beside what it unpacks to; OpenSinger's 17 GB unpacked is an estimate) |
| on the disk after | 28 GB of takes and 14 GB prepared |
| prepare | 80 h of singing more, at the run's rate about 80 minutes on a B300 (not measured there) |
| the whole run with these and `ACE_HOURS = 30` | 280 GB by the program's sum (215 GB without them) |
| the whole run with these and `ACE_HOURS = 149` | 322 GB by the program's sum (257 GB without them) |

### 25.6 What was not done, and what is not proven

* No whole archive was fetched by the program from Google Drive. This machine has 16 GB of disk free, and Drive
  was refusing. What was run for real: the address, ranged requests at 90 MB/s, the sizes, the zip's whole
  directory, the first 500 MB of the tar and a pass that reached the women's folders before Drive cut it off, and
  real takes of both through the fetch and the prepare stage.
* No sha256 is pinned yet for either archive, for the same reason: `fetch_archive_set` checks one when the
  set's record has it. Until then the size to the byte and the archives' own checksums are what is checked.
* OpenSinger's numbers of singers and takes in the program (40 and 30,000) are floors, not the archive's own
  counts. They catch a set that is named wrong or half there; they are to be replaced by the real counts.
* The copy in `--sets-repo` has not been made: making a repo on the owner's account is the owner's to say.
* Whether these 80 hours raise the voice match is not measured. Both sets are Mandarin pop; the singers are new,
  the style is narrow.
* The hours, the teacher's pairs and the release name of the run these are for are not set.
