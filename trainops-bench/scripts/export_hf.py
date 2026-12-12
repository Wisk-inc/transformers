# Copyright 2026 CorX Labs. Licensed under the Apache License, Version 2.0.
"""Writes the tasks as a Hugging Face dataset: one Parquet file, the test split, one row per task.

    python scripts/export_hf.py --out hf

The row holds the whole task, so the task folder can be written back from it (see the card's "Rebuild a task's
folder"). The card (hf/README.md) is the template in this folder with the schema and the counts filled in.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

from trainops_bench import __version__  # noqa: E402
from trainops_bench.canary import CANARY  # noqa: E402
from trainops_bench.task import load_tasks, problems  # noqa: E402

FILE = {"path": "string", "content": "string", "executable": "bool"}


def features():
    from datasets import Features, Value

    file_list = [{key: Value(kind) for key, kind in FILE.items()}]
    return Features({
        "task_id": Value("string"),
        "name": Value("string"),
        "title": Value("string"),
        "category": Value("string"),
        "difficulty": Value("string"),
        "difficulty_explanation": Value("string"),
        "source": Value("string"),
        "keywords": [Value("string")],
        "instruction": Value("string"),
        "environment_files": file_list,
        "test_files": file_list,
        "solution_files": file_list,
        "cheats": [{"name": Value("string"), "what_it_does": Value("string"), "script": Value("string")}],
        "agent_timeout_sec": Value("float32"),
        "verifier_timeout_sec": Value("float32"),
        "build_timeout_sec": Value("float32"),
        "cpus": Value("float32"),
        "memory_mb": Value("int32"),
        "workdir": Value("string"),
        "task_toml": Value("string"),
        "canary": Value("string"),
        "benchmark_version": Value("string"),
    })  # fmt: skip


def files(folder: Path, skip: Path | None = None) -> list[dict]:
    rows = []
    for path in sorted(p for p in folder.rglob("*") if p.is_file()):
        if skip is not None and skip in path.parents:
            continue
        if "__pycache__" in path.parts or path.suffix == ".pyc":
            continue
        rows.append({"path": path.relative_to(folder.parent).as_posix(), "content": path.read_text(encoding="utf-8"),
                     "executable": bool(path.stat().st_mode & 0o111)})  # fmt: skip
    return rows


def what_it_does(script: str) -> str:
    """The comment that opens a cheat: the line after the shebang and the canary."""
    for line in script.splitlines():
        line = line.strip()
        if line.startswith("#!") or CANARY in line or not line.startswith("#"):
            continue
        return line.lstrip("# ").strip()
    return ""


def row(task) -> dict:
    import tomllib

    toml_text = (task.path / "task.toml").read_text(encoding="utf-8")
    meta = tomllib.loads(toml_text).get("metadata", {})
    cheats = []
    for path in task.cheats:
        script = path.read_text(encoding="utf-8")
        cheats.append({"name": path.stem, "what_it_does": what_it_does(script), "script": script})
    return {
        "task_id": task.id, "name": task.name, "title": task.title, "category": task.category,
        "difficulty": task.difficulty, "difficulty_explanation": meta.get("difficulty_explanation", ""),
        "source": task.source, "keywords": list(task.keywords), "instruction": task.instruction,
        "environment_files": files(task.environment), "test_files": files(task.tests),
        "solution_files": files(task.solution, skip=task.solution / "cheats"), "cheats": cheats,
        "agent_timeout_sec": task.agent_timeout, "verifier_timeout_sec": task.verifier_timeout,
        "build_timeout_sec": task.build_timeout, "cpus": task.cpus, "memory_mb": task.memory_mb,
        "workdir": task.workdir, "task_toml": toml_text, "canary": CANARY, "benchmark_version": __version__,
    }  # fmt: skip


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="hf")
    parser.add_argument("--tasks-dir", default=None)
    parser.add_argument("--code-url", required=True, help="where the code and the baselines are")
    parser.add_argument("--install", required=True, help="the one command that installs the runner")
    args = parser.parse_args(argv)

    from datasets import Dataset

    tasks = load_tasks(args.tasks_dir)
    broken = {t.id: problems(t) for t in tasks if problems(t)}
    if broken:
        raise SystemExit(f"tasks with problems, not exported: {broken}")
    ds = Dataset.from_list([row(t) for t in tasks], features=features(), split="test")
    out = Path(args.out)
    (out / "data").mkdir(parents=True, exist_ok=True)
    parquet = out / "data" / "test-00000-of-00001.parquet"
    ds.to_parquet(str(parquet))

    yaml_features = ds.features._to_yaml_list()
    info = {
        "features": yaml_features,
        "splits": [{"name": "test", "num_bytes": int(ds.data.nbytes), "num_examples": len(ds)}],
        "download_size": parquet.stat().st_size,
        "dataset_size": int(ds.data.nbytes),
    }
    counts = {"tasks": len(ds), "cheats": sum(len(c) for c in ds["cheats"]),
              "categories": len(set(ds["category"])), "version": __version__}  # fmt: skip
    table = "\n".join(
        f"| `{r['task_id']}` | {r['category']} | {r['difficulty']} | {r['title']} | {len(r['cheats'])} |" for r in ds
    )
    card = (HERE / "dataset_card.md").read_text(encoding="utf-8")
    card = card.replace("{{dataset_info}}", _yaml({"dataset_info": info}).rstrip())
    for key, value in counts.items():
        card = card.replace("{{" + key + "}}", str(value))
    card = card.replace("{{task_table}}", table).replace("{{canary}}", CANARY)
    card = card.replace("{{code_url}}", args.code_url).replace("{{install}}", args.install)
    left = re.findall(r"\{\{[a-z_]+\}\}", card)
    if left:
        raise SystemExit(f"the card template has placeholders left: {left}")
    (out / "README.md").write_text(card, encoding="utf-8")
    print(json.dumps({"rows": len(ds), "parquet_bytes": parquet.stat().st_size, **counts}))
    return 0


def _yaml(data) -> str:
    import yaml

    return yaml.safe_dump(data, sort_keys=False, allow_unicode=True, width=1000)


if __name__ == "__main__":
    sys.exit(main())
