"""Validate controlled comparisons in the planned system matrix, without training."""

from pathlib import Path

import pytest
import yaml

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
DEFAULT = CONFIGS / "default.yaml"


@pytest.fixture(scope="module")
def matrix():
    systems = {}
    for path in sorted(CONFIGS.rglob("*.yaml")):
        if path == DEFAULT:
            continue
        spec = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert (path.parent / spec["extends"]).resolve() == DEFAULT
        for name, options in spec["systems"].items():
            assert name not in systems, f"Duplicate system {name} in {path}"
            systems[name] = options, spec.get("datasets")
    return systems


def test_every_listed_system_has_one_scope(matrix):
    assert {name for name, (_, scope) in matrix.items() if scope is None} == {
        "bm25",
        "dense",
        "hybrid_rrf",
        "hybrid_weighted",
        "ha_rag",
        "wo_adaptive_reranking",
        "wo_calibrated_fusion",
        "wo_both",
        "random",
    }
    limited = {name: scope for name, (_, scope) in matrix.items() if scope is not None}
    assert limited == {"wo_mlp": ["nq"], "wo_per_query_calibration": ["nq"]}


def test_four_reference_systems_bypass_cross_encoder(matrix):
    for name in ("bm25", "dense", "hybrid_rrf", "hybrid_weighted"):
        assert matrix[name][0]["depth"] == "none"
    assert matrix["hybrid_rrf"][0]["fusion"] == "rrf"
    assert matrix["hybrid_weighted"][0]["alpha"] == "fixed"


def test_joint_heads_and_controlled_ablations(matrix):
    full = matrix["ha_rag"][0]
    assert full == {
        "retrieval": "hybrid",
        "fusion": "calibrated",
        "depth": "adaptive",
        "alpha": "adaptive",
    }
    fixed_fusion = {"fusion": "zscore", "alpha": "fixed"}
    differences = {
        "wo_adaptive_reranking": {"depth": "fixed"},
        "wo_calibrated_fusion": fixed_fusion,
        "wo_both": {**fixed_fusion, "depth": "fixed"},
        "wo_mlp": {"depth": "dev_constant", "alpha": "fixed"},
        "wo_per_query_calibration": {"retriever_scope": "pooled_dev"},
        "random": {"depth": "random", "alpha": "random"},
    }
    for name, changes in differences.items():
        assert matrix[name][0] == full | changes, name


def test_calibration_uses_only_dev_partitions():
    plan = yaml.safe_load(DEFAULT.read_text(encoding="utf-8"))
    calibration = plan["calibration"]
    partitions = {calibration["fit_split"], calibration["reader_fit_split"]}
    assert partitions == {"fit", "calibrate"}
    assert partitions <= set(plan["data"]["dev_partitions"])
    low, high = calibration["temperature_bounds"]
    assert 0 < low < 1 < high
    grid = plan["retrieval"]["weight_grid"]
    assert grid == sorted(set(grid))
    assert (grid[0], grid[-1]) == (0, 1)
