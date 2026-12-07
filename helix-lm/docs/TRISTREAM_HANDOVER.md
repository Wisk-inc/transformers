# TriStream handover: every problem so far, where it stands, and how to spend the next run

Written after the second B300 run (helix-lm 2.9.6) for whoever overhauls TriStream next. It collects the problems
met from the first paid run to now, what fixed each one, what is still open, and a plan for the next budget
(about $290 of B300 time). The long story is in `TRISTREAM.md` sections 15 to 24; this file is the short map.
Section 4d says what 2.9.7 built from this plan, what it measured, and what it left open. Section 4e says what
2.9.8 built after the owner's review of 2.9.7, and what it measured and did not build.

## 1. Where the model stands

TriStream-2 `ts-765m`: a rectified-flow singing voice converter on a Helix trunk, BigVGAN at 24 kHz, HuBERT
content units, taught partly by SoulX-Singer-SVC (Apache-2.0) through 9,806 teacher pairs. Checkpoints are in the
Hub repo `CorxLabs/Tristream-V2-SVS` (private). The final best.pt is step 44,313 (about 25 h of training in all,
held-out sung flow score 0.127); latest.pt is step 45,400.

### What it is good at

| measure | TriStream (final) | SoulX-Singer-SVC |
|---|---|---|
| words kept (content features, DTW) | **0.71 to 0.74** | 0.65 to 0.71 |
| consonants kept (onset flux) | **0.89 to 0.94** | 0.74 to 0.78 |
| notes lost | **1.0%** | 6.8% |
| clarity (HNR) | 11.8 dB | 11.6 dB |

### What holds it back: the voice

| voice match | TriStream | SoulX |
|---|---|---|
| WavLM, 2 pairs, default | 0.74 (male 0.64, female 0.84) | 0.93 |
| WavLM, 2 pairs, VoiceStyle strength 2.0 | 0.76 (male 0.64, female 0.87) | |
| WavLM, step 41,846 at strength 2.0 | 0.79 (male 0.70, female 0.87) | |
| model's own encoder, 20 pairs (B300 run) | 0.36 (male 0.30, female 0.45) | 0.60 (male 0.49, female 0.76) |
| built-in suite `speaker_similarity` | 0.435 (unchanged input scores 0.38, a DSP baseline 0.56) | |

**The release bar set by the owner: voice match 0.90 or more (WavLM) before release.** The gap is mostly
conversions into a male voice. Words, consonants and notes are already ahead of SoulX; nothing done to the
voice may give those up (the `kept_the_song` guards in `music/listen.py` enforce that at the end of training).

What 0.90 means on this judge (measured for 2.9.7 on real VocalSet takes): two clips of one singer score 0.81 at
the median (a tenth of them under 0.72, a tenth over 0.89, the highest 0.94), and clips of two different singers
0.74. So 0.90 on held-out pairs is above what a singer's own other takes reach; SoulX's 0.93 on two pairs is
nearer the one clip shown than the singer is to themself. The head-to-head prints what two real takes of each
voice asked for score on the same pairs (`real_takes`), so every voice score can be read against it. The bar is
the owner's to keep or restate.

Measured for 2.9.8 on SoulX-Singer-Eval, by the same judge: two real segments of one of its 50 singers score
0.92 on average (median 0.93, a tenth under 0.86; 37 of 50 at 0.90 or more), and two different singers 0.72.
Its segments are cut from one recording. So SoulX-Singer's published 0.92 is the level of real takes on its own
set, and 0.90 is a fair bar there: as near the singer as the singer's own other segment. On VocalSet the equal
bar is 0.81. With `SOULX_EVAL = True` the head-to-head hears both suites.

Other published converters, by WavLM on the same 2 pairs: SoulX 0.93, Seed-VC 0.93 (GPL-3), NeuCoSVC 0.93,
kNN-SVC 0.89, Vevo1.5 0.89 (CC BY-NC-ND), kNN-VC 0.75 (41% notes lost), HQ-SVC 0.67. kNN and concatenative
methods reuse the target's own frames, which inflates a speaker-verification score; read their voice numbers
with that in mind. Two pairs cannot rank models: any claim needs the 20-pair head-to-head and the blind listen
in `eval/blind`.

## 1a. The TriStream family: how models are named

TriStream is a family, named like other model families: the architecture is the headline, and each model in it
says its generation, its point release and its size.

`TriStream-<generation>.<release>-<size>`, for example `TriStream-2.1-765M`.

| part | changes when | example |
|---|---|---|
| generation (2, 3, ...) | the architecture is upgraded: new streams or inputs, a new backbone, a new capability that needs a new design (changing lyrics is planned for a later generation) | TriStream-2 to TriStream-3 |
| release (.1, .2, ...) | the same architecture is trained further or fine-tuned: more data, new lessons, a better pick at the end; best.pt of the release before loads into it | TriStream-2.0 to TriStream-2.1 |
| size | the same design at another scale | -300M, -765M |

- The model now is **TriStream-2.0-765M** (step 44,313). The voice-match run of section 4 continues from it with
  the same architecture, so its result is **TriStream-2.1-765M**.
- **TriStream-3** is the next architecture upgrade, released only when it beats the last TriStream-2 release on
  the head-to-head and keeps the 0.90 voice-match bar. It may start from TriStream-2's weights where the shapes
  allow.
- Each model has its own Hub repo under CorxLabs (`CorxLabs/TriStream-2.1-765M`), with its model card, licence,
  scores and the release it came from. The training repo (`CorxLabs/Tristream-V2-SVS`) stays private and holds
  the checkpoints.
- The model's name is not the code's version. helix-lm (2.9.6 now) is the package that trains and runs every
  TriStream model; its version number moves with the code. Write both in each model card ("trained with helix-lm
  2.9.7").

## 1b. How to work on this project (read before changing anything)

The owner checks every change. These rules exist so that every change can be checked, and so that nothing is
weakened, hidden or done twice. Breaking one is a failed change even when the tests pass.

**Do exactly what was asked, and say what you did not do**

- Make only the changes asked for in this file or by the owner. No extra rules, filters, limits, defaults or
  "safety" behaviour that nobody asked for. If you think one is needed, propose it in your report; do not add it.
- If you will not or cannot do something (a refusal, a limit, a part you skipped, a test you could not run), say
  so plainly in the report, with the reason. Never do a weaker version and present it as the full one.
- Never ignore an explicit setting or preference the owner gave. If you think it is wrong, say so and still
  follow it, or stop and ask.

**One problem, one fix**

- Each problem gets one fix, at its cause. No second fix stacked on the first, no workaround beside a fix, no
  "belt and braces" copy of the same check in two places.
- Before fixing, write down the cause and the evidence for it (a measurement, a failing test, a log line). A fix
  without a shown cause is a guess: do not commit guesses.
- If a fix does not work, revert it before trying another. Never leave a failed attempt in the code.
- If two problems share one cause, fix the cause once and say which problems it covers.

**Nothing quietly weaker**

- Never lower a threshold, gate, guard or test tolerance, never skip or delete a test, and never turn a check
  into a warning, unless the owner asked for that exact change. Any such change is listed in the report with its
  old and new value.
- No silent fallbacks. If something fails (a judge, a download, a chunk, a push), the run says so loudly, and the
  report counts how often it happened. A fallback that already exists stays, and must be reported.
- Never change what a measurement means and keep its name. A new measure gets a new name.
- Never disable a feature to make a problem go away. That hides the problem; it does not fix it.

**Show the proof, every time**

- One change per commit, with a message that says the cause, the fix and the evidence.
- For every change: run the full test suite and paste the result; run the CPU rehearsal before anything that
  touches training; give the numbers before and after on the same inputs (the 20 held-out pairs, and the owner's
  song from 4b for conversion changes).
- A claim in the report ("fixed", "faster", "better voice") needs the number that shows it. If it was not
  measured, say "not measured".
- If a step you ran printed nothing, check that it really ran (section 2: a secret scan once did nothing
  because an earlier command stopped the chain).

**Before handing back**

- Re-read the whole diff as a reviewer looking for: anything disabled, a threshold changed, a rule added, a
  fallback added, a test changed, a value hard-coded to pass a test, two fixes for one problem, a leftover
  failed attempt. Fix what you find.
- Have a second, separate review of the diff against this list, and include its findings and your answer to
  each.
- End with a report: what was asked; what was done, commit by commit; what was not done and why; every
  threshold, default or test that changed; the before and after numbers; what is still open.

## 2. Problems met, and what fixed them

Grouped by kind. Each line: the problem, then the fix (and the version).

### Data

- Almost no real recording passed the dryness check (3 of 48 VocalSet takes, 0 of 240 Emilia): a held note read as
  room. Fixed by measuring the level lost after the voice really stops (2.6.1).
- Dagstuhl ChoirSet and ESMUC are non-commercial; only trained with `--train-on-noncommercial`. Licences are read
  at download time (2.6.1).
- A Zenodo outage trained a speech-only model; one speech archive of five counted as all. Now a run with no
  singing stops before training (2.9.2).
- Non-commercial folders left on disk by an earlier run were trained on. Never now (2.9.2).
- Content units were not tied to the model: a refit gave the numbers other meanings silently. Units carry a
  fingerprint in the codec, the model and best.pt (2.9.2).
- **Open:** only a small number of distinct target voices. This is the main reason the voice stalls at 0.75 to
  0.79. See the plan in section 4.

### Training

- Training never taught conversion (masked 10 to 50%, voice taken from the clip itself). Now 60% conversion
  lessons with the voice from another clip and the input's timbre shifted (2.6.1).
- bf16 broke the quantizer (dead-code restart, nearest-code search); both now in full precision (2.6.2).
- The trunk's first attention block had every key masked: NaN on the GPU at step one (2.9.2).
- A loss that blew up restarted the same way; now half the rate, then from the backup (2.9.2).
- Out-of-memory from cuFFT/cuBLAS/cuDNN was not caught; now handled, 5% of the card kept free (2.9.2).
- **The singer adversary ran away** (first B300 run): gradient reversal on a cross-entropy has no top; its loss
  went past 400 and the flow score rose from 0.105 to 0.226. Replaced by a bounded confusion loss (2.9.3).
- The end of the flow path was never learned (logit-normal times put 1.4% of lessons past 0.9): breathy,
  wavering frames. Uniform flow times now (2.9.4).
- Content codes carry the singer; the model took the voice from them. More teacher lessons (0.6), the reverse
  direction (0.7), and words-in-another-voice lessons (0.5) from the start (2.9.4, `VOICE_LESSONS`).
- Low voices: the harmonic comb below 1 kHz was shallow (0.37 to 0.46 of a real singer's depth). Low bands
  count twice in the loss (`--low-band-weight 2`, 2.9.4). Male clarity is still about 9 dB against 15 to 17 for
  real male singing.
- Scores on two scales after a loss change kept an unbeatable old best. The scoring recipe is compared and
  best.pt re-scored when it differs (2.9.5).

### Sampling and conversion

- Flat, lifeless top band from the colder sampler; vowels that warble at 2 to 13 Hz. Split temperature (0.5 in
  the notes, 0.9 in the top band) and `calm_warble` (2.9.4). The warble is still in the model's frames.
- The tracker's jitter was sung; `steady_melody` takes it off held notes (2.9.4).
- Voice hiding (playing the input at the speed that moves its formants) can blur consonants and words. Guarded
  in 2.9.6; at the end of the second run the pick switched hiding **off** (words 0.685 to 0.711), which by WavLM
  cost some male voice match (0.70 to 0.64). Worth re-deciding with the WavLM judge in the pick.
- The song swap fell back to the unconverted take on soft consonants alone (a female voice sung as male has
  softer onsets by nature). Fixed (2.9.4).
- Best-of-3 takes chosen by the model's own encoder made voice match worse (0.67 against 0.71). Do not choose
  takes with the model's own encoder; use WavLM.

### Evaluation

- Four or five pairs cannot rank a model. The end of training now hears all held-out pairs (20 to 30), male and
  female apart, and compares with SoulX on the same pairs (2.9.6).
- The WavLM judge did not load on the B300, and the head-to-head fell back to the model's own encoder, so its
  voice numbers are on another scale. The judge resampled with torchaudio, which the venv lacked. Fixed in 2.9.7:
  it needs `transformers` and its weights alone, the check before a run loads it and stops the run if it cannot,
  and where it is missing nothing takes its place (`JudgeUnavailable`, TRISTREAM.md 23.2).
- **Open:** the built-in suite reports 3 glitches a minute on resynthesis. Small, but look at it.
- The flicker gate is about three times too lenient at 93.75 frames a second; it reports and does not gate yet.

### Machine, Hub and the cell

- No preflight: training ran on the CPU without a word. `--stage check` now runs first (2.6.1).
- A failed Hub listing read as an empty repo; a new machine would have overwritten the checkpoints. Only a
  missing repo is empty now, pushes never overwrite a further-on checkpoint (2.9.2).
- **The Hub's storage filled** (98 GB with old versions) and pushes stopped silently after step 7,600. Old
  versions are deleted at each push (2.9.3).
- GPU context faults: exit code 75 and a fresh process, three times at most (2.9.2).
- Rented containers see the host's boot time; machine hours were counted from it (2.9.2).
- A new machine redoes the prepare stage: about 3 h 10 min on the B300. Budget for it.
- On the Spheron B300, at start-up:
  - `/workspace/cell.py` was missing because Spheron's own start script was still running. Wait for it.
  - pip failed with "Cannot uninstall typing_extensions (debian)". Fix:
    `python3 -m venv --system-site-packages /workspace/venv` and run the cell with that venv's python.
  - The cell was started twice; two copies trained at once. Check `pgrep -af cell.py` before starting.
- The cell pins a release commit as a fallback when PyPI cannot be reached; bump it with each release.

### Benchmarking other models (on a CPU box)

torch.hub's proxy refused downloads (clone with git, fetch weights with curl); Amphion needs transformers 4.46.3
in its own venv; HQ-SVC wants a 4.8 GB environment (only its weights were used); fairseq does not build on
Python 3.13; several models load to CUDA only; NeuCoSVC needs REAPER built. Small local patches were needed
(soundfile in place of torchaudio save/load, `np.product`, `map_location="cpu"`).

## 3. Rules that hold for any overhaul

- Never commit a token or put one in a published file. The cells keep `PASTE_YOUR_ORG_TOKEN_HERE`.
- The project is published open source by CorxLabs. Weights trained on non-commercial sets (GTSinger,
  SoulX-Singer-Eval, ChoirSet, ESMUC) must be released CC BY-NC-SA 4.0; the model card switches automatically.
  SoulX-Singer-Eval is evaluation only: never trained on, its audio never pushed.
- No copyrighted songs and no real artists' voices in training data. CrawlSinger-OS is labelled MIT but
  repackages non-commercial sets and commercial-song vocals: do not use it. OpenSinger and M4Singer are taken
  from their authors' own links (2.9.9), never from a repackaging.
- In modular models, never edit a generated file (see the repo's `CLAUDE.md`).
- Run the CPU rehearsal (`--stage all` with the tiny settings) and the full test suite before any paid run.

## 3b. Do not do these: each one has broken this model or a paid run before, or would

**The trained model and its checkpoints**

- Do not rename, remove or reshape a weight of the model. best.pt (step 44,313) is the starting point of the next
  run (`--from-best`) and must load. A new part is added beside the old ones and starts at zero, so the model
  converts exactly as before until it learns to use it.
- Do not refit or swap the content units, the codec or the vocoder under a trained model. The units carry a
  fingerprint; a model used with other units sings nonsense without an error. If the units must change, it is a
  new model trained from the start.
- Do not drop or rename the keys best.pt carries (`sampler`, `hide_voice`, the units fingerprint, the scoring
  recipe, the batch size, the patience). The converter and a resume read them.
- Do not change how the held-out score is computed without letting the scoring-recipe check re-score best.pt. A
  score on a new scale against the old best either never beats it or always does (22.7).
- Do not delete best.pt, latest.pt or the backup on the Hub, or turn off `free_old_versions` with history
  squashing on: the Hub's storage fills and pushes stop silently (21.2).

**Training**

- Do not bring back gradient reversal on a cross-entropy (the singer or accent adversary). It ran away in the
  first paid run and wrecked the flow score (21.1). Use the bounded confusion loss.
- Do not go back to logit-normal flow times: the end of the path goes unlearned and the sound turns breathy (22.1).
- Do not run the quantizer, the nearest-code search or the content reading in bf16 (16.7).
- Do not train on SoulX-Singer-Eval (evaluation only), CrawlSinger-OS, copyrighted songs or real artists' voices.
  Non-commercial sets go only behind `--train-on-noncommercial`, and the model card's licence follows.
- Do not change the pitch tracker in the middle of a run: two kinds of pitch in one model (20.4).
- Do not set patience or the stop rule so a paid run ends on the old best.pt before the new lessons had hours.
- Do not train against the judge. A loss heard by `microsoft/wavlm-base-plus-sv`, the model the voice is
  scored by, would raise the score without the voice being nearer: on real frames such a gradient took the
  model it was heard by from 0.5 to 0.99 while a second model heard a fifth of the change (24.5). A voice loss
  by any speaker-verification model needs a run with it and one without, read by a model it was not trained
  against.
- Do not hold out a voice of the ACE sets, and do not let them past `--ace-share`. They are a synthesizer's
  renditions: the score and the listenings are people, and the same people from one release to the next.

**Conversion and quality**

- Do not paint a fix on after the model (a notch for the beeps, a comb for low notes, an EQ for the voice). It was
  tried for the low voice and the vocoder did not hear it (22.5); find the cause.
- Do not remove the words and consonants guards or the liveliness guards from the pick (`kept_the_song`,
  `keeps_more_of_the_song`). They are why the words are the best of eight models.
- Do not pick takes or settings with the model's own speaker encoder: it made voice match worse (0.67 against
  0.71). Use WavLM, and make the run fail loudly if WavLM cannot load.
- Do not make the sampler colder or push `strength` past 2 to buy voice match: colder is flat and lifeless
  (22.4), past 2 is harsh.
- Do not remove the fail-safe fallback (a chunk that fails is handed back as the original voice). Retry it
  harder first and report where it happened, but a song must never come back with a hole in it.
- Do not move a melody by an octave by default from a 10 s reference (4b: the whole real song went up into
  falsetto).

**The paid machine and the release**

- Do not start the cell twice on one machine (`pgrep -af cell.py` first), and wait for Spheron's own start
  script to finish before it.
- Do not start a paid run without the full test suite and the CPU rehearsal (`--stage all` tiny) passing on the
  exact commit the cell installs. Bump the cell's pinned `SOURCE` commit and `HELIX` with every release.
- Do not skip, disable or loosen a test to get green, and do not lower a gate (dryness, glitch, pitch) without
  measuring it on real takes again (15.1, 18.3).
- Do not put a token in a cell, a file, a commit or a package; the cells keep `PASTE_YOUR_ORG_TOKEN_HERE`.
- Do not push test output to `CorxLabs/Tristream-V2-SVS`.
- Do not release before voice match reaches 0.90 (WavLM, the 20-pair head-to-head), and do not claim a rank
  against other models from two pairs.

## 4. The next run: what to build first, and how to spend about $290

The run is on a Spheron B300 **spot** machine. On 3 December 2026 Spheron listed B300 spot at $5.84 an hour per
GPU (on-demand $11.40), billed per minute with a 20-minute minimum; the spot rate moves with the market and has
been anywhere from about $3.30 to $12.85 this year. At $5.84, $290 buys about 49 hours. A spot machine can be
taken back when demand rises: the program pushes its checkpoints to the Hub and a new machine goes on from them,
but it prepares the data again first (about 3 h), so keep a few hours spare for one preemption. Training the
same setup longer will add a few points of voice match, not fifteen. Build and test these first, at no cost,
as 2.9.7, then rent the machine.

1. **More teacher pairs** (`TEACHER_PAIRS`; the teacher makes about 29,000 an hour, so this is under 2 h of the
   machine, not 5). Corrected in 2.9.7 after reading the pairs on the Hub: this does not give the model
   thousands of voices to become. 71% of the 9,806 kept pairs go into 15 sung voices and 29% into 1,212 spoken
   voices, a few each, and a pair into a voice shown by speech teaches one way only: the rendition is heard and
   the real take is asked for. Pairs into speakers vary what the model hears. The voices it is asked to produce
   are the singers with recordings, so those come from item 2.
2. **GTSinger as a training source** (80.6 h, 20 singers, 9 languages, CC BY-NC-SA, `AaronZ345/GTSinger`, about
   35 to 42 GB of wav). Design notes: add `gtsinger` to the non-commercial sources; `source_on_disk` with a
   `.fetched` marker; `snapshot_download` of `*.wav` in `stage_data`; a prepare entry
   (`raw/gtsinger`, singing, singer and technique from the path); voice groups alto and soprano to female,
   tenor, baritone and bass to male; a fingerprint of the scored clips so a changed set re-scores best.pt.
   OpenSinger and M4Singer too if their sign-up access comes through. (2.9.9: there is no sign-up; their
   authors' pages link the archives, and the run fetches them. See 4f.)
3. **The WavLM judge everywhere it matters**: fix its load on the B300 (no torchaudio dependency), use it in the
   end pick, the hiding decision and the head-to-head, and stop the silent fallback.
4. **Best of N takes chosen by WavLM**, not by the model's own encoder.
5. **The end pick tries VoiceStyle strength 1.5 and 2.0** and saves the winner with best.pt, under the
   words/consonants guards.
6. **Look at male voices on their own**: report male and female voice match at every score, and weigh the
   held-out score towards male conversions if they keep lagging.

Suggested split of about 49 machine hours (spot at $5.84):

| step | hours |
|---|---|
| check, downloads, prepare (new machine) | 4 |
| teacher pairs (28,000 planned, about 29,000 an hour) | 1 to 2 |
| training (from best.pt, with the new data; the listenings every 2 h are paid for out of these hours) | 33 |
| (2.9.8) the ACE sets: about a quarter of an hour of the first row, 13 GB of the disk | |
| end pick, head-to-head, blind pack, pushes | 3 |
| spare for a spot preemption (a new machine prepares again) or slow downloads | 5 |

Stop rule: if the 20-pair WavLM voice match has not moved past about 0.82 by the middle of training, stop and
look rather than spend the rest; more of the same will not reach 0.90. (Since 2.9.7: two real takes of one singer
score about 0.81 on this judge, so 0.82 is already the level of real takes. Read each listening in
`eval/listen.json` against the real-take score the log prints at the first one, and stop when the voice has not
risen by the middle.)

## 4b. A real song, heard by the owner (5 December 2026)

The owner's own 2:49 dancehall song (male lead, heavy compression, some reverb, dense beat) was swapped into a
held-out male voice (VocalSet m3, a 10 s sung clip) with the final best.pt on a CPU, default settings, one try per
stretch (`--stage swap --key octave --fx keep --backing keep --tries 1`). It took 57 minutes on 4 cores.

What the program reported: HT-Demucs separation, bleed -32.5 dB; heavy compression and reverb 0.23 captured, no
pitch correction; **the melody moved +12 semitones** because the 10 s reference read as a 179 to 536 Hz voice, with
19% of the melody still above that range (up to 25 semitones) and the top line flagged as falsetto; reference
contamination 0.15; 19 chunks, **1 failed the gates and was handed back unconverted, 1 was the source-filter sketch**.

What the owner heard:

| heard | likely causes to check first |
|---|---|
| Words and pronunciation perfect, no smearing | (keep it: the guards in `listen.py` hold this) |
| Tone wobbly, the voice "broken" | the 2 to 13 Hz warble that is in the model's frames (22.4); the +12 move into falsetto, far outside what training saw; male-to-male is the weakest case |
| The original singer leaking through in places | the unconverted chunk; content units carrying the singer (22.1); male-to-male voice match 0.71 vs 0.77 to the singer heard |
| High-pitched beeping in the first part | notes pushed up to 25 semitones above the voice's range (vocoder whistles); the sketch chunk; Demucs leftovers (hi-hats) turned into tones; find the time and the chunk before guessing |
| Raspiness mixed in | `BREATH = 1.0` takes the new voice's breath and grit from a short, contaminated reference; breathy low notes (22.5) |
| Echoes come back wrong, with beeps in them | the captured reverb put back on a broken or unconverted note repeats the fault |
| It does not follow when the singer gets louder or livelier: those parts are toned down or smeared | the colder sampler (0.5 in the notes) and `calm_warble` flatten movement; the input's heavy compression is lowered before reading; nothing makes the output follow the take's loudness and intensity contour |

What to build and test against this song:

1. **Dynamics that follow the singer.** Measure the take's loudness and intensity (energy, spectral tilt, top-band
   level) per frame and make the conversion follow it: as a model input it already gets energy, so check it is
   honoured; then, if needed, a per-frame gain and tilt match after the model, within limits. A test: the
   correlation of the output's loudness contour with the take's, and the louder passages staying louder.
2. **No octave move by default when the reference is short or sung high.** Read the voice's range from more than 10
   s, or keep the song's key (`--key none`) unless the move clearly helps; never move a line where most of it ends
   above the voice's range.
3. **Find the beeping** in the first part: a narrow-band detector over 3 to 12 kHz on the result against the take,
   mapped to its chunk; fix the cause (range, sketch, separation leftovers) rather than notch it out.
4. **A chunk that fails the gates** should be retried with more tries and a lower strength before it falls back to
   the original voice, and the report should give the times of any fallback.
5. **Breath and grit** from the reference only when the reference is long and clean; otherwise keep the singer's.
6. **Wobble**: measure warble on this song; if `calm_warble` does not bring it near the take's, it is the model's,
   and the next run's lessons are where it is fixed.

Measured afterwards (both songs separated again with HT-Demucs, 5 s windows, WavLM judge, 32 windows of singing):

| measure | result |
|---|---|
| voice: result against the m3 sample / against the original singer | **0.50 / 0.79**; closer to the original singer in 31 of 32 windows |
| pitch | +12.0 semitones in every window; the converted lead sings at a median 356 Hz (277 to 553) |
| level wobble at 4 to 12 Hz (tremolo) | **1.41 times the original's** (median per window): the "wobbly" sound |
| narrow steady tones (beeps) at 2.5 to 8 kHz not in the original | 2.5 s in all; most at 0:35 to 0:45, 1:35, 1:55, some at 0:05 to 0:15 |
| level | the whole mix came back 5.3 dB quieter than the original; the lead against the band is within about 0.6 dB of the original's balance (corrected: an earlier reading of "the lead 6.8 dB low" compared the two leads without the mixes' own levels) |
| loudness contour | follows the original (correlation 0.85; loudest tenth +9.0 dB against +7.7 dB) |
| harmonics-to-noise | 7.0 dB against the original's 4.8 dB: by this measure not noisier; the rasp heard is more likely the octave move and the tremolo than breath noise |

So the voice barely changed (the original singer leaks through nearly everywhere, not only in the failed chunk),
the octave move put a male lead in a high tenor/falsetto range, and the tremolo is added by the model. The lead
sits where the original lead sat against the band; it is the whole result that is quieter.

The test to repeat after each change: the same song into the same voice, with `--key none` and `TRIES = 3`, heard
by the owner, plus the numbers (voice match, warble, loudness-contour correlation, beeps found).

## 4d. What 2.9.7 built from this plan (TRISTREAM.md section 23)

| asked for | in 2.9.7 | measured |
|---|---|---|
| no octave move from a short reference sung high (4b, 2) | `key.long_runs`, `key.plan_key`; `VOICE_KIND` in the convert cell | the song: +12 semitones before, 0 now; beeps 0.98 s to 0.10 s in 50 s; loudness contour 0.81 to 0.948 |
| the WavLM judge everywhere, no silent fallback (4, 3) | loads without torchaudio; `JudgeUnavailable`; checked before the run | unit tests; not yet run on a B300 |
| best of N by WavLM, not the model's encoder (4, 4) | the encoder no longer picks tries | 4 conversions: first take 0.736, average take 0.743, the 2.9.7 pick 0.726, the encoder's pick 0.744, best take 0.765. No gain from three tries either way |
| the end pick tries strength 1.5 and 2.0 (4, 5) | saved with the weights (`use_settings`) when better and no high falls | tests; not yet on real weights |
| male and female at every score (4, 6) | every listening, the pick, the head-to-head; a locked high for each | |
| GTSinger (4, 2) | fetched from the Hub, names of its own for each take, non-commercial gating, CC BY-NC-SA on the card | a real sample of the set through fetch and prepare; the whole 36 GB not yet |
| each high score stays (the owner, 5 December) | the lock: `voice.pt`, `--listen-hours`, `eval/listen.json`; the suite's `bench/records.json` | a scripted stage end: 2.9.6 hands on weights with the voice up and the clarity down 1 dB, 2.9.7 hands on the weights that hold every high |
| the next model of the family | `--release 2.1`: back to best.pt once more, the teacher plans again | tests |
| where a chunk fell back (4b, 4) | the report gives its time and the gates it failed | the retry with more tries and a lower strength is not built |

Still open after 2.9.7, each with its reason in TRISTREAM.md 23.6: the retry of a failed chunk, the rule for breath
and grit from a short reference, dynamics that follow the take, stereo output, a stop rule that reads the
listenings, a loss that asks for the judge's voice, and `register.tract_scale`, which reads the woman of the
listening pairs as a longer vocal tract than the man (1.239 against 0.784) and is used by voice hiding and by the
register plan.

The song after the octave fix (50 s, the same weights and reference): voice against the voice asked for 0.548,
against the singer of the take 0.883. With the melody where the singer sang it, the result is heard as the
singer. No setting at conversion changes that; it is what the 2.1 run is for.

## 4e. What 2.9.8 built after the owner's review of 2.9.7 (TRISTREAM.md section 24)

| the review said | checked against the code | in 2.9.8 |
|---|---|---|
| (not in the review) | the 2.9.7 check asked Zenodo for GTSinger and ended every run with `NONCOMMERCIAL = True` at its check | fixed, with two tests that run the check with the licensed sets on |
| 1. the lock is zero-tolerance and can lose the best weights | it has a slack for each measure, so the examples given would not be falls; but weights it turned away were lost | `contender.pt`: the best weights turned away that are clearly better in voice, kept with their scores, never handed on by themselves |
| 2. pairs are not voices | right | ACE-Opencpop and ACE-KiSing: 64 voices of a singing synthesizer, `--ace-hours` 30, held to a quarter of the sung clips, never held out |
| 3. the content model keeps the singer heard | right, and it is the model's main fault (0.75 from the old singer against 0.50 from the new one, into a man's voice) | a tenth of the conversion lessons hear a phrase in one ACE voice and are asked for another's take of it |
| 4. no loss asks for the voice; add Flow-GRPO | there is one, by the model's own encoder; Flow-GRPO did not raise similarity in its own paper; a direct gradient was measured and is four fifths a way to fool the model it is heard by | not built; "do not train against the judge" is a rule now (3b) |
| 5. `SOULX_EVAL = False` | right | True in the cell; `voice_shown` (the result against the clip shown, what 0.92 measures); each measure held to 1.01 times the published converter |

The first listening of the 2.1 run, the one on best.pt before any step, now also says what the published
protocol gives for it. Read 0.92 against that and against what two real takes score on SoulX-Singer-Eval, which
the head-to-head prints at the end.

What to try first with a GPU and no paid run riding on it, in this order: a pretrained voice vector beside the
model's own (Seed-VC's recipe; a new part that starts at zero, 3b), two short runs side by side; then a voice
loss by a model other than the judge, the same way. Neither is in 2.9.8, and 24.5 says why.

## 4f. What 2.9.9 added for the run after 2.1 (TRISTREAM.md section 25)

Asked by the owner on 7 December 2026: the code that fetches the extra sets by itself, for a run on a 500 GB disk
once the 2.1 run's results are in.

- M4Singer (20 singers, 30 h) and OpenSinger (50 h) are training sets with `NONCOMMERCIAL = True` and
  `MORE_SINGERS = True`. Each is one archive on its authors' Google Drive, linked from their own pages; no form.
- **Google Drive refuses for up to a day once many have fetched a file, and did while this was built.** The run
  asks `SETS_REPO` (a private dataset repo of the account) first and puts an archive it got from Drive there.
  Make that copy before a paid run depends on it: run the data stage once on any machine with 60 GB free.
- The check stops the run before any hour is spent when neither place has an archive, and says what to do.
- None of their singers is held out; the scores stay of the singers they were of.
- Checked against the whole archives: M4Singer fetched whole from Drive by the program's downloader and every
  member checked (20 singers, 20,896 takes); OpenSinger listed whole (76 singers, 43,075 takes); both sha256
  pinned. Not done: an archive unpacked whole on a real disk; the run's hours, pairs and release name.

## 4c. Later features (not in the voice-match run): better effects, detection

Do these only after voice match reaches 0.90, each as its own piece of work with its own tests and numbers. Do not
mix them into the run of section 4.

Changing lyrics (editing what is sung) is for a separate, later TriStream update. Do not build or train it in this
overhaul.

**Better effects**

- What the owner's song showed (4b): the echo came back repeating the faults, the lead went back 7 dB low, and
  pitch correction was not detected on a dancehall lead. Measure the captured effects against the take's own
  (delay time and feedback, reverb decay, pitch-correction strength, compression) on produced vocals, fix the
  capture, and put the effects back only on the converted lead, never on a fallback chunk with a fault in it.
- New effects are added the same way as section 19 of TRISTREAM.md: each measured against a reference, with a
  test, and off unless asked.

**Detection: marking what TriStream made**

- Every file TriStream converts carries an inaudible watermark, and a detector says whether a file has it
  and which seconds were changed. Use an openly licensed watermark (check the licence of the code and the weights
  before adding it) and test that it survives MP3 at 128 kb/s, a level change, and a cut.
- The watermark is on by default and cannot be switched off from the cell. The model card says so.

## 5. Where things are

- Program: `src/helix_lm/scripts/tristream_molab.py` (stages, pick by listening, head-to-head).
- Listening judges and guards: `src/helix_lm/music/listen.py`. Converter: `src/helix_lm/music/conversion.py`.
  Voice controls: `src/helix_lm/music/style.py`.
- Cells: `notebooks/tristream_molab_cell.py` (training), `notebooks/tristream_convert_cell.py` (converting).
- Tests for each review: `tests/test_review_29*.py`.
- On the Hub, after a run: `eval/pick.json`, `eval/head_to_head.json`, `eval/summary.json`, `eval/blind/`
  (20 blind A/B pairs with `key.json`), and `logs/` for stopped runs.
