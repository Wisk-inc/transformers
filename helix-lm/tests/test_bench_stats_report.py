# Copyright 2026 Nathan. Licensed under the Apache License, Version 2.0.
"""Confidence intervals, paired tests, the regression check, the leaderboard and the Hub upload."""

import math
from types import SimpleNamespace

import pytest

from helix_lm.bench.hub import push_results
from helix_lm.bench.leaderboard import rank
from helix_lm.bench.regression import compare, describe
from helix_lm.bench.stats import effect_size, mean_ci, paired, sign_test, wilcoxon


def test_the_interval_holds_the_mean_and_narrows_with_more_items():
    few = mean_ci([1.0, 2.0, 3.0, 4.0])
    many = mean_ci([1.0, 2.0, 3.0, 4.0] * 25)
    assert few[1] <= few[0] <= few[2] and (many[2] - many[1]) < (few[2] - few[1])
    assert all(math.isnan(x) for x in mean_ci([]))


def test_paired_tests_see_a_steady_gain_and_not_noise():
    gain = [0.5 + 0.01 * k for k in range(20)]
    assert sign_test(gain) < 0.01 and wilcoxon(gain) < 0.01 and effect_size(gain) > 1
    noise = [(-1) ** k * 0.1 for k in range(20)]
    assert wilcoxon(noise) > 0.2
    assert paired({"a": 1.0, "b": 2.0}, {"a": 0.5, "c": 9.0}) == [0.5]


def _result(mcd_values):
    rows = [{"system": "tristream", "task": "resynthesis", "item": f"i{k}", "mcd_db": v}
            for k, v in enumerate(mcd_values)]
    mean = sum(mcd_values) / len(mcd_values)
    return {"suite": "quick", "rows": rows,
            "summary": {"tristream": {"resynthesis": {"mcd_db": [mean, mean, mean, len(rows)]}}}}


def test_a_worse_checkpoint_is_reported_and_a_better_one_is_not():
    old = _result([5.0 + 0.01 * k for k in range(12)])
    worse = _result([6.0 + 0.01 * k for k in range(12)])
    better = _result([4.0 + 0.01 * k for k in range(12)])
    found = compare(worse, old)
    assert found and found[0]["metric"] == "mcd_db" and found[0]["significant"]
    assert compare(better, old) == [] and "no metric got worse" in describe([])


def test_a_metric_that_slid_a_little_at_each_run_is_held_against_its_high():
    """2.9.7: a run was held against the one before it only. Three runs that each lose 0.08 dB (the tolerance
    is 0.1) were each "no metric got worse", and the model was 0.24 dB worse than its best."""
    from helix_lm.bench.regression import describe_hold, hold

    runs = [_result([5.0 + slide + 0.01 * k for k in range(12)]) for slide in (0.0, 0.08, 0.16, 0.24)]
    assert all(compare(new, old) == [] for old, new in zip(runs, runs[1:], strict=False))
    records, under, raised = hold(runs[0], None)
    assert not under and not raised and records == {"quick": {"resynthesis/mcd_db": pytest.approx(5.055)}}
    records, under, raised = hold(runs[1], records)
    assert not under and not raised  # within the tolerance of the high
    for later in runs[2:]:
        records, under, raised = hold(later, records)
        assert [f["metric"] for f in under] == ["mcd_db"] and not raised
    assert records["quick"]["resynthesis/mcd_db"] == pytest.approx(5.055)  # a high is never lowered
    assert "0 of 1 main metrics are at their highs" in describe_hold(under, raised, 1)
    assert "under their highs: resynthesis/mcd_db 5.29 (high 5.05)" in describe_hold(under, raised, 1)
    # a better run raises it, and says so; another suite has highs of its own
    records, under, raised = hold(_result([4.0 + 0.01 * k for k in range(12)]), records)
    assert not under and raised[0]["high"] == pytest.approx(5.055) and raised[0]["new"] == pytest.approx(4.055)
    assert "new highs: resynthesis/mcd_db 5.05 -> 4.05" in describe_hold(under, raised, 1)
    other = dict(_result([9.0] * 12), suite="standard")
    records, under, raised = hold(other, records)
    assert not under and records["standard"]["resynthesis/mcd_db"] == 9.0 and len(records) == 2


def test_ranking_puts_the_lower_mcd_first():
    rows = [{"system": s, "task": "resynthesis", "item": f"i{k}", "mcd_db": base + 0.01 * k}
            for s, base in (("a", 3.0), ("b", 5.0)) for k in range(10)]
    result = {"rows": rows, "summary": {s: {"resynthesis": {"mcd_db": [m, m, m, 10]}} for s, m in
                                        (("a", 3.05), ("b", 5.05))}}
    order = rank(result, "resynthesis", "mcd_db")
    assert order[0][0] == "a"


def test_results_go_to_the_hub_in_one_commit_and_a_failure_does_not_raise(tmp_path):
    (tmp_path / "results.json").write_text('{"suite": "quick"}')
    (tmp_path / "report.md").write_text("# report")
    commits = []
    api = SimpleNamespace(create_commit=lambda **kw: commits.append(kw))
    assert push_results(tmp_path, "org/repo", None, api=api, log=lambda *_: None)
    paths = [op.path_in_repo for op in commits[0]["operations"]]
    assert "bench/latest.json" in paths and "bench/LATEST.md" in paths

    def broken(**kw):
        raise OSError("no network")

    said = []
    assert not push_results(tmp_path, "org/repo", None, api=SimpleNamespace(create_commit=broken), log=said.append)
    assert "not uploaded" in said[0]
