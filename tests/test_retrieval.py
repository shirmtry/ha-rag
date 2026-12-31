"""Check the retrieval plan offline. Ranking behaviour belongs to the Phase 2 tests."""

import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
PLAN = yaml.safe_load((ROOT / "configs/default.yaml").read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    ("dataset", "test_size"),
    [("nq", 2000), ("triviaqa", 2000), ("hotpotqa", 1000), ("squad_v2", 2000)],
)
def test_split_contract(dataset, test_size):
    data = PLAN["data"]
    assert data["sample_seed"] == 42
    assert data["datasets"][dataset] == {"dev": 500, "test": test_size}
    sizes = data["dev_partitions"]
    assert set(sizes) == {"fit", "select", "calibrate"}
    assert min(sizes.values()) > 0
    assert sum(sizes.values()) == data["datasets"][dataset]["dev"]


def test_search_depth_supports_reranking_and_reader():
    retrieval = PLAN["retrieval"]
    reranker = PLAN["reranker"]
    assert retrieval["bm25"]["backend"] == "rank_bm25"
    assert retrieval["dense"]["index"] == "IndexFlatIP"
    assert retrieval["dense"]["l2_normalize"] is True
    assert retrieval["rrf_k"] == 60
    assert reranker["depths"] == [5, 10, 20]
    assert reranker["fixed_depth"] in reranker["depths"]
    assert retrieval["candidate_depth_per_retriever"] >= max(reranker["depths"])
    assert PLAN["reader"]["passages"] == 3 <= min(reranker["depths"])


def test_frozen_models_are_revision_pinned():
    reader = PLAN["reader"]
    dense = PLAN["retrieval"]["dense"]
    assert dense["model"] == "intfloat/e5-small-v2"
    assert (dense["query_prefix"], dense["passage_prefix"]) == ("query: ", "passage: ")
    assert PLAN["reranker"]["model"] == "cross-encoder/ms-marco-MiniLM-L-6-v2"
    assert reader["model"] == "google/flan-t5-base"
    assert reader["cpu_fallback"]["model"] == "google/flan-t5-small"
    for model in (reader, reader["cpu_fallback"], dense, PLAN["reranker"]):
        assert re.fullmatch(r"[a-f0-9]{40}", model["revision"])
    assert re.fullmatch(r"[a-f0-9]{40}", PLAN["adaptive"]["ner_revision"])
