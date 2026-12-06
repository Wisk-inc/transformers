# Copyright 2026 Nathan. Licensed under the Apache License, Version 2.0.
"""
A new checkpoint against the last one on the same suite: every main metric that got worse by more than its
tolerance, with the paired test that says whether the change is more than noise. The molab program runs this after
each evaluation, so a training run that starts to break something is seen at the next checkpoint, not at the end.
"""

from __future__ import annotations

import math

from .leaderboard import per_item
from .metrics import better
from .report import MAIN
from .stats import paired, wilcoxon

TOLERANCE = {"f0_rmse_cents": 5.0, "mcd_db": 0.1, "speaker_similarity": 0.01, "note_accuracy": 0.01,
             "glitches_per_minute": 0.5, "quality_proxy": 0.02, "ffe": 0.005, "vuv_error": 0.005}


def compare(new: dict, old: dict, system: str = "tristream", alpha: float = 0.05) -> list[dict]:
    """``[{task, metric, old, new, worse_by, p, significant}]`` for the metrics that got worse."""
    found = []
    for task, metrics in MAIN.items():
        a = new["summary"].get(system, {}).get(task, {})
        b = old["summary"].get(system, {}).get(task, {})
        for m in metrics:
            if m not in a or m not in b or any(math.isnan(x) for x in (a[m][0], b[m][0])):
                continue
            delta = a[m][0] - b[m][0]
            worse = delta if better(m) == "lower" else -delta
            if worse <= TOLERANCE.get(m, 0.0):
                continue
            p = wilcoxon(paired(per_item(new["rows"], system, task, m), per_item(old["rows"], system, task, m)))
            found.append({"task": task, "metric": m, "old": b[m][0], "new": a[m][0], "worse_by": worse, "p": p,
                          "significant": p < alpha})
    return found


def hold(result: dict, records: dict | None, system: str = "tristream") -> tuple[dict, list[dict], list[dict]]:
    """Every main metric of ``result`` against its high: the best value a benchmarked checkpoint ever reached on
    this suite (``records``: ``{suite: {"task/metric": value}}``). Returns the records with this run taken in, the
    metrics under their high by more than the tolerance (``[{task, metric, high, new, under_by}]``) and the ones
    that set a new high. A first run sets every high.

    :func:`compare` holds a run against the one before it only: a metric that slid a little at each of three runs
    was never said to have fallen (2.9.7). The highs are each metric's own, so two of them may come from two
    checkpoints; the lock that decides which weights are handed on is :func:`helix_lm.music.listen.ratchet`."""
    records = {name: dict(highs) for name, highs in (records or {}).items()}
    highs = records.setdefault(str(result.get("suite", "")), {})
    under, raised = [], []
    for task, metrics in MAIN.items():
        cells = result["summary"].get(system, {}).get(task, {})
        for m in metrics:
            if m not in cells or math.isnan(cells[m][0]):
                continue
            key, new = f"{task}/{m}", float(cells[m][0])
            if key not in highs:
                highs[key] = new
                continue
            high = float(highs[key])
            gain = new - high if better(m) == "higher" else high - new
            if gain > 0:
                highs[key] = new
                raised.append({"task": task, "metric": m, "high": high, "new": new})
            elif -gain > TOLERANCE.get(m, 0.0):
                under.append({"task": task, "metric": m, "high": high, "new": new, "under_by": -gain})
    return records, under, raised


def describe_hold(under: list[dict], raised: list[dict], held: int) -> str:
    """``hold``'s findings in a line; ``held`` is how many metrics have a high."""
    parts = [f"{held - len(under)} of {held} main metrics are at their highs or over them"]
    if raised:
        parts.append("new highs: " + ", ".join(f"{f['task']}/{f['metric']} {f['high']:.3g} -> {f['new']:.3g}"
                                               for f in raised))  # fmt: skip
    if under:
        parts.append("under their highs: " + ", ".join(f"{f['task']}/{f['metric']} {f['new']:.3g} (high "
                                                       f"{f['high']:.3g})" for f in under))  # fmt: skip
    return "; ".join(parts)


def describe(found: list[dict]) -> str:
    if not found:
        return "no metric got worse beyond its tolerance"
    return "; ".join(f"{f['task']}/{f['metric']} {f['old']:.3g} -> {f['new']:.3g}"
                     f"{' (significant)' if f['significant'] else ' (within noise)'}" for f in found)


__all__ = ["TOLERANCE", "compare", "describe", "describe_hold", "hold"]
