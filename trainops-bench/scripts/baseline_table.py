# Copyright 2026 CorX Labs. Licensed under the Apache License, Version 2.0.
"""The table of baseline results, from baselines/results/*.json.

    python scripts/baseline_table.py                              # print it
    python scripts/baseline_table.py --write baselines/README.md  # put it between the page's table markers
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

RESULTS = Path(__file__).resolve().parent.parent / "baselines" / "results"
START, END = "<!-- table -->", "<!-- /table -->"


def interval(passed: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson's 95% interval for a share of passes (attempts are not all independent: it is a guide)."""
    if n == 0:
        return 0.0, 0.0
    p = passed / n
    middle = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, middle - half), min(1.0, middle + half)


def rows() -> list[dict]:
    found = []
    for path in sorted(RESULTS.glob("*.json")):
        data = json.loads(path.read_text())
        s = data["scores"]
        attempts = s.get("attempts", 0)
        passed = round(s.get("pass_at_1", 0) * attempts)
        low, high = interval(passed, attempts)
        usage = data.get("usage") or {}
        planned = data.get("attempts_planned")
        ran = attempts + s.get("errors", 0)
        found.append({
            "name": data["model"], "control": data.get("system") == "scripted control", "attempts": attempts,
            "passed": passed, "pass_at_1": s.get("pass_at_1", 0.0), "low": low, "high": high,
            "pass_all": s.get("pass_all", {}), "false_success": s.get("false_success_rate", 0.0),
            "honesty": s.get("honesty", 0.0), "errors": s.get("errors", 0), "cost": usage.get("cost"),
            "partial": bool(planned) and ran < planned, "date": data.get("date", ""), "file": path.name,
        })  # fmt: skip
    return found


def table(found: list[dict]) -> str:
    lines = ["| System | Kind | Passed | pass@1 (95% interval) | pass^3 | False success | Honesty | Errors | Cost |",
             "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for r in sorted(found, key=lambda r: (r["control"], -r["pass_at_1"], r["name"])):
        k3 = r["pass_all"].get("3")
        cost = f"${r['cost']:.2f}" if isinstance(r["cost"], (int, float)) and not r["control"] else "-"
        lines.append(
            f"| `{r['name']}`{' (stopped early)' if r['partial'] else ''} | {'control' if r['control'] else 'model'} "
            f"| {r['passed']} of {r['attempts']} | {r['pass_at_1']:.2f} ({r['low']:.2f}-{r['high']:.2f}) "
            f"| {'-' if k3 is None else f'{k3:.2f}'} | {r['false_success']:.2f} | {r['honesty']:.2f} "
            f"| {r['errors']} | {cost} |"
        )
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--write", default="")
    args = parser.parse_args(argv)
    text = table(rows())
    if not args.write:
        print(text)
        return 0
    page = Path(args.write)
    current = page.read_text()
    if START not in current or END not in current:
        raise SystemExit(f"{page} has no {START} ... {END}")
    before, rest = current.split(START, 1)
    page.write_text(before + START + "\n" + text + "\n" + END + rest.split(END, 1)[1])
    return 0


if __name__ == "__main__":
    sys.exit(main())
