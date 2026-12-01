# Copyright 2026 Nathan. Licensed under the Apache License, Version 2.0.
"""
Per-clip records of the prepare stage, kept beside each clip's outputs.

Until 2.4 a source's clips were all measured again whenever its ``manifest.json`` was missing, and that file is
written only after the last clip. On molab, where a session ends after 12 hours, a large source (300 hours of
Emilia speech) could then never be finished: every session started it again from its first file. Each clip now
leaves ``<stem>.record.json`` when it is done, and a clip whose record and outputs are on disk is read back
instead of being measured again.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

RECORD = ".record.json"
#: the rules a record was made under; a record of an older rule is measured again. Rule 2 (helix-lm 2.6.1): the
#: dryness check measures how fast the level falls when the voice stops. Rule 1 measured the fall after each
#: onset, which a held note never shows, and turned away nearly every real recording as "not dry".
RULE = 2
FIELDS = ("path", "seconds", "tags", "analysis", "f0_path", "accepted", "reason")


def record_path(out_dir: Path, stem: str) -> Path:
    return Path(out_dir) / f"{stem}{RECORD}"


def outputs_present(out_dir: Path, stem: str) -> bool:
    """The clip's vocal and pitch files are there and hold something: a file cut short to nothing by a kill or a
    full disk is not an output (a vocal of a bare 44-byte header read as a clip of no length)."""
    out_dir = Path(out_dir)
    try:
        return (out_dir / f"{stem}.vocal.wav").stat().st_size > 44 and (out_dir / f"{stem}.f0.pt").stat().st_size > 0
    except OSError:
        return False


def _read(out_dir: Path, source: Path) -> dict | None:
    path = record_path(out_dir, Path(source).stem)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def load_record(out_dir: Path, source: Path, sample_rate: int | None = None, pitch: bool = True) -> dict | None:
    """The finished record of ``source``, or None when it has to be prepared: no record, a record of another file
    with the same name, a torn record, an accepted clip whose audio or pitch file is gone, a clip that was
    brought to ``sample_rate`` from another rate by the resampler of 2.8.0 and before (it folded the top octave
    back), or, with ``pitch``, an accepted clip whose pitch an older tracker measured. With ``pitch=False`` such
    a clip is kept, and :func:`pitch_of` says so: its pitch alone is measured again later, which is much cheaper
    than measuring the whole clip."""
    from ..audio.data import RESAMPLER, native_rate
    from .data import PITCH_TRACKER

    source = Path(source)
    data = _read(out_dir, source)
    if data is None:
        return None
    if data.get("path") != str(source) or not all(k in data for k in FIELDS) or data.get("rule") != RULE:
        return None
    if data.get("accepted") and pitch and data.get("pitch_tracker") != PITCH_TRACKER:  # an older tracker's pitch
        return None
    if (data.get("accepted") and sample_rate is not None and data.get("resampler") != RESAMPLER
            and native_rate(source) != sample_rate):  # fmt: skip
        return None
    if data.get("accepted") and not outputs_present(out_dir, source.stem):
        return None
    return {k: data[k] for k in FIELDS}


def pitch_of(out_dir: Path, source: Path) -> str | None:
    """The pitch tracker that measured a clip's record, None when there is no record (or one from before 2.8.1,
    when records did not say)."""
    data = _read(out_dir, source)
    return None if data is None else data.get("pitch_tracker")


def save_record(out_dir: Path, record: dict) -> Path:
    """Write the record through a temporary file, so a stop in the middle never leaves a torn one."""
    path = record_path(out_dir, Path(record["path"]).stem)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    from ..audio.data import RESAMPLER
    from .data import PITCH_TRACKER

    made = {**{k: record[k] for k in FIELDS}, "rule": RULE, "resampler": RESAMPLER,
            "pitch_tracker": record.get("pitch_tracker", PITCH_TRACKER)}  # fmt: skip
    tmp.write_text(json.dumps(made, default=str))
    os.replace(tmp, path)
    return path


def duplicate_stems(files: list) -> dict:
    """``{file: first file with the same name}`` for every file whose stem was already taken. Two files with one
    name would write over each other's audio and pitch."""
    seen, dup = {}, {}
    for f in files:
        stem = Path(f).stem
        if stem in seen:
            dup[f] = seen[stem]
        else:
            seen[stem] = f
    return dup


def progress(out_dir: Path, files: list) -> tuple[int, int]:
    """``(clips with a finished record, clips)`` for a source: how far an interrupted prepare got."""
    done = sum(load_record(out_dir, Path(f), pitch=False) is not None for f in files)
    return done, len(files)


__all__ = ["FIELDS", "RECORD", "RULE", "duplicate_stems", "load_record", "outputs_present", "progress", "record_path",
           "save_record"]
