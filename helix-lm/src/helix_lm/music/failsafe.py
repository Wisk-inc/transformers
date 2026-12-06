# Copyright 2026 Nathan. Licensed under the Apache License, Version 2.0.
"""
The fail-safe loop: generate, listen, and act on what is heard, instead of hoping.

A one-shot generator ships whatever it produced. This loop ships only what passed its gates, and when a
take fails it does the next cheapest thing that fixes that specific failure:

1. **generate** with the current settings (steps, guidance, seed);
2. **listen**: the artifact report (:mod:`artifacts`), the pitch error against the control curve, the voice
   similarity against the reference, the stream-sync lag;
3. on failure, **escalate** where it matters: more flow steps, more guidance, a new seed; when the failure
   is local (clicks, dropouts, a smeared onset), **repair the span** only, through the model's own editing
   path, so the good parts are never regenerated;
4. when the output still smears consonants or air, **transplant** the source vocal's own unvoiced high band
   (:func:`refiner.transient_transplant`);
5. when harmonics still phase or buzz, render the failing span from the **source-filter sketch**
   (:func:`refiner.render_sketch`), which cannot phase because its harmonics are arithmetic;
6. always finish with glitch repair and a limiter, and return a report that says what was done and why.

Nothing here needs a trained model to run (the tests use the tiny one); everything here is what makes a
trained one safe to put in front of a listener.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from ..audio.refiner import render_sketch, transient_transplant
from ..audio.singing import estimate_f0
from .artifacts import artifact_report, own_report, summarize_report
from .effects import detect_glitches, limit, repair_glitches
from .humanize import fine_from_frames
from .tristream import SAMPLE_FINISH_AT, SAMPLE_TEMPERATURE


@dataclass
class Gates:
    max_rounds: int = 3
    steps: int = 16
    max_steps: int = 64
    guidance: float = 1.5
    guidance_step: float = 0.5
    max_f0_rmse_cents: float = 60.0  # over the frames within 300 cents of the pitch asked for
    max_f0_gross: float = 0.1  # the share of voiced frames that may be further off than that
    max_f0_missing: float = 0.3  # the share of the frames asked to have a pitch that may have none
    min_similarity: float | None = 0.6  # cosine to the reference voice; None skips the check
    min_similarity_gain: float = 0.0  # how much closer to the reference than to the source the output must be
    use_transplant: bool = True
    use_sketch_fallback: bool = True
    frame_rate: float = 25.0
    fine_rate: float = 100.0
    temperature: float = SAMPLE_TEMPERATURE  # the flow's starting noise (TriStream.sample)
    finish_at: float = SAMPLE_FINISH_AT      # the end of the path in one step from here


@dataclass
class FailsafeReport:
    rounds: list[dict] = field(default_factory=list)
    applied: list[str] = field(default_factory=list)
    final: dict = field(default_factory=dict)
    ok: bool = False

    def summary(self) -> str:
        lines = [f"{len(self.rounds)} round(s); applied: {', '.join(self.applied) or 'nothing extra'}"]
        for r in self.rounds:
            keys = ("f0_rmse_cents", "similarity", "similarity_source")
            extra = {k: round(v, 3) for k, v in r.items() if k in keys and isinstance(v, (int, float))}
            lines.append(f"  round {r['round']}: steps {r['steps']} guidance {r['guidance']} -> "
                         f"{'ok' if r['ok'] else 'failed ' + ', '.join(r['failed'])} {extra}")  # fmt: skip
        if self.final:
            lines.append(summarize_report(self.final))
        return "\n".join(lines)


def pitch_errors(
    wave: torch.Tensor, f0_hz: torch.Tensor, sample_rate: int, frame_rate: float, gross_cents: float = 300.0
) -> dict:
    """How far the pitch of ``wave`` is from the curve it was asked to follow: ``rmse_cents`` over the frames
    within ``gross_cents`` of it, and ``gross``, the share of frames further off (both over the frames voiced in
    both; ``frames`` is their count); and ``missing``, the share of the frames that were asked to have a pitch in
    which the sound has none. Without the last one a sound that has lost its pitch altogether had no frame to be
    wrong in, and passed (found in 2.8, when a model trained for 35 steps was scored: pitch 0 cents).

    One number for both was the gate until 2.7, and it could not pass real singing. A pitch tracker slips an
    octave on a frame or two of a breathy or creaky note, and one frame 1,200 cents off among 500 is an RMSE of
    54 cents by itself. On 24 real VocalSet takes sent through the vocoder and back (what a perfect model would
    produce), the plain RMSE was over the 60-cent gate on 12, with a median error of 2 to 7 cents on every one
    of them; counted apart, the fine error was 5 to 22 cents and the slips 0 to 3 % of the frames."""
    return pitch_apart(estimate_f0(wave[None], sample_rate, frame_rate=frame_rate)[0], f0_hz, gross_cents)


def pitch_apart(est: torch.Tensor, f0_hz: torch.Tensor, gross_cents: float = 300.0) -> dict:
    """:func:`pitch_errors` of a pitch track already read (``est``, at the frame rate of ``f0_hz``)."""
    n = min(est.numel(), f0_hz.numel())
    est, ref = est[:n], f0_hz[:n]
    both = (est > 0) & (ref > 0)
    asked = ref > 0
    missing = float(((est <= 0) & asked).sum() / asked.sum()) if bool(asked.any()) else 0.0
    if both.sum() < 3:
        return {"rmse_cents": 0.0, "gross": 0.0, "frames": int(both.sum()), "missing": missing}
    cents = 1200 * torch.log2(est[both] / ref[both])
    far = cents.abs() > gross_cents
    near = cents[~far]
    rmse = float(near.pow(2).mean().sqrt()) if near.numel() else 0.0
    return {"rmse_cents": rmse, "gross": float(far.float().mean()), "frames": int(both.sum()), "missing": missing}


def f0_error_cents(wave: torch.Tensor, f0_hz: torch.Tensor, sample_rate: int, frame_rate: float) -> float:
    """The fine pitch error of :func:`pitch_errors` (the frames within 300 cents)."""
    return pitch_errors(wave, f0_hz, sample_rate, frame_rate)["rmse_cents"]


def voice_similarity(codec, speaker_encoder, wave: torch.Tensor, reference: torch.Tensor) -> float:
    with torch.no_grad():
        a = speaker_encoder(codec.listen(wave[None]))
        b = speaker_encoder(codec.listen(reference[None]))
    return float(F.cosine_similarity(a, b, dim=-1).mean())


def frames_from_samples(positions: torch.Tensor, sample_rate: int, frame_rate: float, frames: int, pad: int = 2):
    """A frame mask around sample positions (clicks, dropouts): the span to repair."""
    mask = torch.zeros(frames, dtype=torch.bool)
    for pos in positions.tolist():
        f = int(pos / sample_rate * frame_rate)
        mask[max(0, f - pad) : min(frames, f + pad + 1)] = True
    return mask


def crossfade_in(base: torch.Tensor, patch: torch.Tensor, span: torch.Tensor, sample_rate: int, frame_rate: float,
                 edge_ms: float = 25.0) -> torch.Tensor:  # fmt: skip
    """Replace ``base`` by ``patch`` where the frame mask ``span`` is set, with ``edge_ms`` edges by the law of
    how alike the two are (:func:`helix_lm.music.seams.fade_gains`): a re-render and the take it replaces are
    unrelated in phase, and an equal-gain switch between them lost level in the middle of every edge."""
    from .seams import correlation, smooth_gate

    n = min(base.numel(), patch.numel())
    gate = F.interpolate(span.float().flatten()[None, None], size=n, mode="nearest")[0, 0]
    gate = smooth_gate(gate, sample_rate, edge_ms)
    rho = min(1.0, max(0.0, correlation(base[:n], patch[:n])))
    norm = (gate.pow(2) + (1 - gate).pow(2) + 2 * rho * gate * (1 - gate)).sqrt()
    out = base.clone()
    out[:n] = (base[:n] * (1 - gate) + patch[:n] * gate) / norm
    return out


@torch.no_grad()
def synthesize_with_gates(
    model,
    codec,
    batch: dict,
    sample_rate: int,
    f0_hz: torch.Tensor,
    *,
    refiner=None,
    f0_fine: torch.Tensor | None = None,
    speaker_encoder=None,
    reference_wave: torch.Tensor | None = None,
    source_wave: torch.Tensor | None = None,
    gates: Gates | None = None,
    mask: torch.Tensor | None = None,
    seed: int = 0,
    log=None,
    shape_frames=None,
    tries: int = 1,
    judge=None,
) -> tuple[torch.Tensor, FailsafeReport]:
    """
    ``batch``: one TriStream record (batch size 1); ``f0_hz (T,)`` the control curve at the frame rate;
    ``f0_fine (T * subframes,)`` optional; ``reference_wave`` the voice to match; ``source_wave`` the original
    vocal (conversion) for the consonant and air checks and the transplant. Returns ``(wave (N,), report)``.

    2.9.4: ``shape_frames(frames) -> frames`` is done to every sampled set of frames before it is heard (the
    converter's :func:`helix_lm.music.postfilter.calm_warble`). ``tries`` draws are made in the first round and
    the one heard nearest the voice asked for by ``judge`` (a :class:`helix_lm.music.listen.Judge`), with the
    fewest pitch errors, goes on through the gates. Without a judge the fewest pitch errors pick alone: until
    2.9.7 the model's speaker encoder heard the voice then, and its pick was heard worse by WavLM than one take.
    """
    gates = gates or Gates()
    report = FailsafeReport()
    device = batch["source"].device
    t = batch["source"].shape[1]
    f0_hz = f0_hz.to(device).float()
    fine = (
        f0_fine.to(device).float()
        if f0_fine is not None
        else fine_from_frames(f0_hz, gates.fine_rate, gates.frame_rate)
    )
    steps, guidance = gates.steps, gates.guidance
    full = torch.ones(1, t, dtype=torch.bool, device=device) if mask is None else mask.to(device)
    repair = None
    frames = None
    wave = None
    # what the vocal being converted shows by the detectors that judge a sound on its own, measured once: an
    # output is not held to more than the real take it comes from (artifacts.as_bad)
    source_report = None
    if source_wave is not None:  # along the source's own pitch: the curve asked for may be moved by octaves
        heard = source_wave.to(device).float()
        sung = estimate_f0(heard[None], sample_rate, frame_rate=gates.frame_rate)[0][: f0_hz.numel()]
        source_report = own_report(heard, sample_rate, sung, gates.frame_rate,
                                   fine_from_frames(sung, gates.fine_rate, gates.frame_rate), gates.fine_rate)

    def render(frames_now: torch.Tensor) -> torch.Tensor:
        w = codec.decode_frames(frames_now)[0, 0]
        if refiner is not None:
            n_fine = fine.numel()
            w = refiner(w[None, None], frames_now, fine[None, :n_fine])["wave"][0, 0]
        # a non-finite sample is the worst failure there is; it is zeroed here and named by the gates below
        return torch.nan_to_num(w, nan=0.0, posinf=1.0, neginf=-1.0).clamp(-4.0, 4.0)

    def listen(w: torch.Tensor) -> dict:
        rep = artifact_report(
            w,
            sample_rate,
            ref=source_wave,
            f0_hz=f0_hz,
            frame_rate=gates.frame_rate,
            f0_fine=fine,
            fine_rate=gates.fine_rate,
            ref_report=source_report,
        )
        pitch = pitch_errors(w, f0_hz, sample_rate, gates.frame_rate)
        rep["f0_rmse_cents"], rep["f0_gross"] = pitch["rmse_cents"], pitch["gross"]
        rep["f0_missing"] = pitch["missing"]
        if (pitch["rmse_cents"] > gates.max_f0_rmse_cents or pitch["gross"] > gates.max_f0_gross
                or pitch["missing"] > gates.max_f0_missing):  # fmt: skip
            rep["failed"].append("pitch")
        if (not bool(torch.isfinite(w).all()) or float(w.abs().max()) >= 4.0
                or float(w.pow(2).mean()) < 1e-10):  # fmt: skip
            rep["failed"].append("level")  # not a number, blown up or silent
        if gates.min_similarity is not None and speaker_encoder is not None and reference_wave is not None:
            rep["similarity"] = voice_similarity(codec, speaker_encoder, w, reference_wave.to(device))
            if source_wave is not None:
                rep["similarity_source"] = voice_similarity(codec, speaker_encoder, w, source_wave.to(device))
            if rep["similarity"] < gates.min_similarity or (
                source_wave is not None and rep["similarity"] - rep["similarity_source"] < gates.min_similarity_gain
            ):
                rep["failed"].append("voice")
        rep["ok"] = not rep["failed"]
        return rep

    def heard_score(w: torch.Tensor) -> float:
        """How a try sounds for the pick among the first round's draws: its voice, less its pitch errors."""
        score = 0.0
        if reference_wave is not None and judge is not None:
            with contextlib.suppress(Exception):  # a judge that cannot be run picks nothing
                score += judge.similarity(w.detach().float().cpu(), reference_wave.float().cpu(), sample_rate)
        pitch = pitch_errors(w, f0_hz, sample_rate, gates.frame_rate)
        return score - 2.0 * pitch["gross"] - pitch["missing"]

    for round_index in range(gates.max_rounds):
        this_batch = batch if frames is None else dict(batch, frames=frames)
        this_mask = full if repair is None else repair
        best = None
        for k in range(max(1, tries) if round_index == 0 and repair is None else 1):
            g = torch.Generator(device="cpu").manual_seed(seed + round_index + 1000 * k)
            drawn = model.sample(this_batch, steps=steps, mask=this_mask, guidance=guidance, generator=g,
                                 temperature=gates.temperature, finish_at=gates.finish_at)  # fmt: skip
            heard_frames = shape_frames(drawn) if shape_frames is not None else drawn
            heard_wave = render(heard_frames)
            score = heard_score(heard_wave) if tries > 1 and round_index == 0 else 0.0
            if best is None or score > best[0]:
                best = (score, drawn, heard_wave)
        _, frames, wave = best
        if tries > 1 and round_index == 0 and repair is None:
            report.applied.append(f"the best of {tries} tries")
        rep = listen(wave)
        entry = {
            "round": round_index,
            "steps": steps,
            "guidance": guidance,
            "ok": rep["ok"],
            "failed": list(rep["failed"]),
            "f0_rmse_cents": rep["f0_rmse_cents"],
            "f0_gross": rep["f0_gross"],
            "f0_missing": rep["f0_missing"],
            "onsets": (rep.get("consonants") or {}).get("ratio"),
            "similarity": rep.get("similarity"),
            "similarity_source": rep.get("similarity_source"),
            "span": "all" if repair is None else int(repair.sum()),
        }
        report.rounds.append(entry)
        if log:
            log(f"[failsafe] round {round_index}: {'ok' if rep['ok'] else 'failed ' + ', '.join(rep['failed'])}")
        if rep["ok"]:
            break
        # escalate, and narrow the next pass to the failing span when the failure is local
        steps = min(gates.max_steps, steps * 2)
        guidance = guidance + gates.guidance_step
        glitches = rep["glitches"]
        local = torch.cat([glitches["clicks"], glitches["dropouts"]])
        if local.numel() > 0 and set(rep["failed"]) <= {"glitches", "consonants"}:
            repair = frames_from_samples(local, sample_rate, gates.frame_rate, t)[None].to(device) & full
            report.applied.append(f"span repair ({int(repair.sum())} frames)")
        else:
            repair = None
    final = listen(wave)
    if (
        not final["ok"]
        and gates.use_transplant
        and source_wave is not None
        and ({"consonants", "hf"} & set(final["failed"]))
    ):
        wave = transient_transplant(wave, source_wave.to(device), f0_hz, sample_rate, gates.frame_rate)
        report.applied.append("transient transplant from the source vocal")
        final = listen(wave)
    glitches = detect_glitches(wave, sample_rate)
    if not glitches["ok"]:
        try:  # a repair is a help: one that fails leaves the take as it is, never ends the conversion
            repaired = repair_glitches(wave, sample_rate, glitches)
        except Exception as error:
            report.applied.append(f"glitch repair skipped ({type(error).__name__})")
        else:
            if repaired.shape == wave.shape and bool(torch.isfinite(repaired).all()):
                wave = repaired
                report.applied.append("glitch repair")
                final = listen(wave)
    # the last rungs: nothing that fails its gates is shipped as it is. The sketch cannot phase, buzz or glitch
    # (its harmonics are arithmetic); and in a conversion the source vocal, unchanged, is a real voice, which
    # beats any synthetic noise. The report says which rung was reached.
    # Soft consonants are not on the list (2.9.4): onsets softer than the take's, after the transient transplant,
    # are a conversion that sounds a little soft, not a broken one. A singer converted into a lower voice keeps less
    # of the onsets' flux by nature, and until 2.9.4 a female voice sung as a male one failed this check in all
    # three rounds and came back as the female voice, unconverted
    sound_failures = {"coherence", "buzz", "hf", "glitches", "level", "robotic", "pitch", "pre_echo"}
    if not final["ok"] and gates.use_sketch_fallback and (sound_failures & set(final["failed"])):
        envelope, noise_bands = model.sketch_bands(batch)
        sketch_wave = render_sketch(fine[None], envelope, noise_bands, sample_rate, gates.fine_rate)[0]
        level = wave.pow(2).mean().sqrt().clamp(min=1e-3) / (sketch_wave.pow(2).mean().sqrt() + 1e-9)
        wave = crossfade_in(wave, sketch_wave * level, full[0], sample_rate, gates.frame_rate)
        report.applied.append("source-filter sketch rendered for the failing span")
        final = listen(wave)
    if not final["ok"] and source_wave is not None and (sound_failures & set(final["failed"])):
        n = min(wave.numel(), source_wave.numel())
        wave = torch.nn.functional.pad(source_wave.to(device).float()[:n], (0, wave.numel() - n))
        report.applied.append("fell back to the source vocal unchanged: the model's output failed its gates")
        final = listen(wave)
        final["fallback"] = "source"
    wave = limit(wave)
    report.final = final
    report.ok = final["ok"]
    return wave, report
