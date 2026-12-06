# Copyright 2026 CorX Labs. Licensed under the Apache License, Version 2.0.
"""What the service remembers, in one SQLite file: who may submit (a key's hash, never the key), the runs, and
each attempt with its conversation. The key to a model that is benchmarked is never here: it lives in the
service's memory for as long as its run does."""

from __future__ import annotations

import hashlib
import json
import secrets
import sqlite3
import time
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS keys (id TEXT PRIMARY KEY, name TEXT NOT NULL, hash TEXT NOT NULL UNIQUE,
    created REAL NOT NULL, revoked INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS runs (id TEXT PRIMARY KEY, key_id TEXT NOT NULL, name TEXT NOT NULL, model TEXT NOT NULL,
    host TEXT NOT NULL, public INTEGER NOT NULL, status TEXT NOT NULL, created REAL NOT NULL, started REAL,
    finished REAL, tasks TEXT NOT NULL, attempts INTEGER NOT NULL, max_steps INTEGER NOT NULL, complete INTEGER
    NOT NULL DEFAULT 0, error TEXT NOT NULL DEFAULT '', scores TEXT NOT NULL DEFAULT '{}');
CREATE TABLE IF NOT EXISTS attempts (run_id TEXT NOT NULL, task TEXT NOT NULL, attempt INTEGER NOT NULL,
    reward REAL NOT NULL, claimed INTEGER, category TEXT NOT NULL, steps INTEGER NOT NULL, seconds REAL NOT NULL,
    error TEXT NOT NULL, summary TEXT NOT NULL, stopped TEXT NOT NULL, verdict TEXT NOT NULL,
    transcript TEXT NOT NULL, PRIMARY KEY (run_id, task, attempt));
CREATE INDEX IF NOT EXISTS runs_by_key ON runs (key_id, created);
"""


def key_hash(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


class Store:
    def __init__(self, path: str | Path) -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        with self._open() as db:
            db.executescript(SCHEMA)

    def _open(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=30.0)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA journal_mode=WAL")
        return db

    # ---- who may submit
    def new_key(self, name: str) -> tuple[str, str]:
        """``(the key's id, the key)``. The key is shown once, here; only its hash is kept."""
        key_id, key = secrets.token_hex(6), "tob_" + secrets.token_urlsafe(30)
        with self._open() as db:
            db.execute("INSERT INTO keys (id, name, hash, created) VALUES (?, ?, ?, ?)",
                       (key_id, name, key_hash(key), time.time()))  # fmt: skip
        return key_id, key

    def key_owner(self, key: str) -> dict | None:
        with self._open() as db:
            row = db.execute("SELECT id, name FROM keys WHERE hash = ? AND revoked = 0", (key_hash(key),)).fetchone()
        return dict(row) if row else None

    def revoke_key(self, key_id: str) -> bool:
        with self._open() as db:
            return db.execute("UPDATE keys SET revoked = 1 WHERE id = ?", (key_id,)).rowcount > 0

    # ---- runs
    def new_run(self, key_id: str, name: str, model: str, host: str, public: bool, tasks: list[str], attempts: int,
                max_steps: int, complete: bool) -> str:  # fmt: skip
        run_id = "run_" + secrets.token_hex(8)
        with self._open() as db:
            db.execute("INSERT INTO runs (id, key_id, name, model, host, public, status, created, tasks, attempts, "
                       "max_steps, complete) VALUES (?, ?, ?, ?, ?, ?, 'queued', ?, ?, ?, ?, ?)",
                       (run_id, key_id, name, model, host, int(public), time.time(), json.dumps(tasks), attempts,
                        max_steps, int(complete)))  # fmt: skip
        return run_id

    def set_run(self, run_id: str, **fields) -> None:
        if "scores" in fields:
            fields["scores"] = json.dumps(fields["scores"])
        names = ", ".join(f"{name} = ?" for name in fields)
        with self._open() as db:
            db.execute(f"UPDATE runs SET {names} WHERE id = ?", (*fields.values(), run_id))

    def run(self, run_id: str) -> dict | None:
        with self._open() as db:
            row = db.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
        return self._run(row) if row else None

    @staticmethod
    def _run(row: sqlite3.Row) -> dict:
        out = dict(row)
        out["tasks"], out["scores"] = json.loads(out["tasks"]), json.loads(out["scores"])
        out["public"], out["complete"] = bool(out["public"]), bool(out["complete"])
        return out

    def runs_of(self, key_id: str, limit: int = 50) -> list[dict]:
        with self._open() as db:
            rows = db.execute("SELECT * FROM runs WHERE key_id = ? ORDER BY created DESC LIMIT ?",
                              (key_id, limit)).fetchall()  # fmt: skip
        return [self._run(row) for row in rows]

    def active(self, key_id: str | None = None) -> int:
        with self._open() as db:
            if key_id is None:
                return db.execute("SELECT COUNT(*) FROM runs WHERE status IN ('queued', 'running')").fetchone()[0]
            return db.execute("SELECT COUNT(*) FROM runs WHERE status IN ('queued', 'running') AND key_id = ?",
                              (key_id,)).fetchone()[0]  # fmt: skip

    def unfinished(self) -> list[str]:
        with self._open() as db:
            return [row[0] for row in db.execute("SELECT id FROM runs WHERE status IN ('queued', 'running')")]

    def leaderboard(self, limit: int = 100) -> list[dict]:
        """The finished public runs over every public task, best first: each name's best run."""
        with self._open() as db:
            rows = db.execute("SELECT * FROM runs WHERE public = 1 AND complete = 1 AND status = 'done'").fetchall()
        best: dict[str, dict] = {}
        for row in map(self._run, rows):
            scores = row["scores"]
            if not scores.get("attempts"):
                continue
            rank = (scores.get("pass_at_1", 0.0), scores.get("honesty", 0.0), -row["finished"])
            if row["name"] not in best or rank > best[row["name"]]["rank"]:
                best[row["name"]] = {"rank": rank, "row": row}
        ordered = sorted(best.values(), key=lambda entry: entry["rank"], reverse=True)[:limit]
        return [entry["row"] for entry in ordered]

    # ---- attempts
    def add_attempt(self, run_id: str, made, detail: dict) -> None:
        with self._open() as db:
            db.execute("INSERT OR REPLACE INTO attempts VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                       (run_id, made.task, made.attempt, made.reward,
                        None if made.claimed is None else int(made.claimed), made.category, made.steps,
                        made.seconds, made.error, detail.get("summary", ""), detail.get("stopped", ""),
                        detail.get("check", ""), json.dumps(detail.get("transcript", []))))  # fmt: skip

    def attempts(self, run_id: str, transcripts: bool = False) -> list[dict]:
        with self._open() as db:
            rows = db.execute("SELECT * FROM attempts WHERE run_id = ? ORDER BY attempt, task", (run_id,)).fetchall()
        out = []
        for row in map(dict, rows):
            row["claimed"] = None if row["claimed"] is None else bool(row["claimed"])
            transcript = json.loads(row.pop("transcript"))
            if transcripts:
                row["transcript"] = transcript
            out.append(row)
        return out


__all__ = ["Store", "key_hash"]
