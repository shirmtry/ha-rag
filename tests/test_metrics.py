"""Test reporting requirements before prediction-based metrics become available."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
PLAN = yaml.safe_load((ROOT / "configs/default.yaml").read_text(encoding="utf-8"))


def test_metrics_cover_all_outcomes():
    spec = PLAN["metrics"]
    assert set(spec["retrieval"]) == {
        "recall_at_5",
        "recall_at_10",
        "recall_at_20",
        "ndcg_at_10",
        "mrr",
    }
    assert set(spec["qa"]) == {"em", "f1", "answer_containment"}
    assert set(spec["efficiency"]) == {
        "latency_p50_ms",
        "latency_p95_ms",
        "peak_gpu_mb",
        "cross_encoder_calls",
    }
    assert spec["calibration"] == ["ece"]
    assert spec["ece_bins"] > 1
    assert spec["primary"] in spec["qa"]
    assert PLAN["reranker"]["constraint_metric"] in spec["retrieval"]


def test_paired_bootstrap_and_repeats():
    seeds = PLAN["seeds"]
    assert len(seeds) == len(set(seeds)) >= 3
    assert all(type(seed) is int and 0 <= seed < 2**32 for seed in seeds)
    bootstrap = PLAN["metrics"]["bootstrap"]
    assert bootstrap["paired"] is True
    assert bootstrap["resamples"] == 1000
    assert bootstrap["confidence"] == 0.95
    assert isinstance(bootstrap["seed"], int)
    assert PLAN["runtime"]["record_failures"] is True


def test_analysis_is_within_dev_budget():
    spec = PLAN["analysis"]
    assert spec["dataset"] == PLAN["data"]["primary"] == "nq"
    assert spec["split"] == "dev"
    size = PLAN["data"]["datasets"][spec["dataset"]][spec["split"]]
    assert 0 < spec["case_studies"] <= spec["error_sample_size"] <= size
    assert spec["figure_dpi"] >= 300
