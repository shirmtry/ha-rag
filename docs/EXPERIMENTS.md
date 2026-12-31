# Experiment plan and log

## Status

Phase 0 establishes the protocol. There are no QA experiments, failed model runs, fitted values or empirical scores yet. The installation and scaffold checks are engineering checks. They do not enter the research results. Advance only after approval of each phase.

## Planned matrix

The written list names nine systems even though the requested total is eight. This plan includes every named system. The first four establish the Phase 2 comparison set. The next five join them for the main comparison. Two additional controls are limited to Natural Questions in Phase 5. Reuse an NQ run in both tables only if its configuration, split, model profile, code and input fingerprints agree. Log a new attempt for any rerun.

| ID | Retrieval and fusion | Dense weight | Reranking depth | Scope |
|---|---|---|---|---|
| `bm25` | BM25 | — | None | All |
| `dense` | E5 | — | None | All |
| `hybrid_rrf` | RRF | — | None | All |
| `hybrid_weighted` | Standardized scores | Fixed | None | All |
| `ha_rag` | Temperature-scaled distributions | Predicted | Predicted | All |
| `wo_adaptive_reranking` | Temperature-scaled distributions | Predicted | 20 | All |
| `wo_calibrated_fusion` | Standardized scores | Fixed | Predicted | All |
| `wo_both` | Standardized scores | Fixed | 20 | All |
| `random` | Temperature-scaled distributions | Random | Random | All |
| `wo_mlp` | Temperature-scaled distributions | Fixed | Dev constant | NQ |
| `wo_per_query_calibration` | Pooled development normalization | Predicted | Predicted | NQ |

The planned main matrix has nine systems, four datasets and three seeds, for 108 system–dataset–seed combinations. The two NQ-only controls add six. These are design counts. Development diagnostics, repeated attempts, failures and fresh reproduction runs are logged separately.

### What each control isolates

- **Without adaptive reranking** uses the maximum fixed depth, retaining the cross-encoder. This directly compares the depth policy with a full-budget reference. Disable the depth loss and train the weight head with the same development partition.
- **Without calibrated fusion** reuses the static weighted score rule. Train the depth head with the observed costs and recall for that ranking. Disable the weight head and its likelihood loss.
- **Without both** tests the static mixture followed by a fixed cross-encoder against the static baseline with no cross-encoder. This avoids duplicate baselines.
- **Random** samples the weight uniformly on $[0,1]$ and depth uniformly from $\{5,10,20\}$ independently for each query. Use a stable seed derived from the run seed, dataset and query ID. Keep the trained temperatures. Record the sampled choices.
- **Without the MLP** chooses one weight on the configured grid and one depth on the allowed set using only development data. Use calibrated distributions. Prefer feasible settings with lower measured latency, then higher recall and NDCG. Record infeasibility as in the full protocol.
- **Without per-query calibration** replaces the question-specific score means and scales with one pooled mean and scale per retriever estimated on fit candidates. Refit scalar temperatures under that transformation. Preserve the softmax over the current candidate union, the two heads, the reader and answer calibration. This tests local standardization. The full system has no question-specific learned temperature.

## Before running a system

1. Resolve the system YAML against the relative `extends` path and save all effective values, including device, seed, model revisions, dataset fingerprints, split, precision, runtime overrides and any fallback choice.
2. Compute the SHA-256 of canonical UTF-8 JSON with sorted keys, finite numbers only and compact separators. Do this before adding the timestamp, output path for this attempt or hash itself. Record the hash and resolved `config.yaml` together.
3. Start a new interpreter with `PYTHONHASHSEED` set to the run seed before interpreter startup. Seed `random`, NumPy, PyTorch on all used devices and `transformers`. Record deterministic flags, thread settings, DataLoader worker seeds and any nondeterministic operation. Data sampling and bootstrapping use independent named seeds.
4. Record UTC launch time, Git commit, working-tree status, execution arguments, host/device details and `pip freeze` before attempting expensive work. Keep an immutable identifier even if initialization fails. Avoid private paths and credentials in published logs.

## Run ledger contract

Every attempt will use a new directory under `results/all_runs/<system>/<dataset>/seed<seed>/<UTC>_<config-hash>_<attempt>/`. Refuse collisions. Include a split field to distinguish development diagnostics from held-out evaluation. Initialize artifacts before inference so partial failures are auditable.

| File | Required contents |
|---|---|
| `config.yaml` | Complete configuration, seed, input fingerprints and model revisions |
| `git_commit.txt` | Full commit ID and working-tree provenance |
| `environment.txt` | Output of `python -m pip freeze` |
| `run.json` | Seed, UTC timestamps, config hash, runtime metadata, status and failure details |
| `predictions.jsonl` | Ordered records with IDs, seed, run metadata, rankings, visible passage IDs, answers, confidence and timing |
| `metrics.json` | Values recomputed from saved predictions, denominators, seed, timestamps, config and prediction hashes, or explicit unavailable status |

Training also saves predictor state, fitted temperatures, feature transformations and the training curve. Store per-file metadata or link immutable text snapshots through the run manifest. Never turn a failed run into a zero score. Preserve partial outputs and errors. A summary must enumerate failed and missing combinations, distinguish reruns and reject unmatched paired comparisons. Use the first complete attempt of a prespecified configuration for a given experiment batch. Show subsequent repeats in the ledger. A changed configuration or batch gets its own analysis.

## Planned analyses

- Select the QA reference by development F1 and enforce the independent Recall@10 constraint as defined in [METHOD.md](METHOD.md). The primary contrast is NQ token F1. Group secondary F1 contrasts across datasets and other baselines in one Holm family. Group each other metric's contrasts across datasets and baselines in its own family. Keep the paired ablation contrasts in a separate family per metric.
- Recompute metrics and paired uncertainty from the saved predictions. Generate the main, ablation and efficiency CSV and TeX tables, an attempt inventory, denominators, a paired test table and identifiers of source runs. The paper will input the TeX files directly.
- Uniformly sample 200 unique NQ development IDs with seed 42 before inspecting errors. Include correct predictions. Label retrieval misses, evidence outside the reader context, unsupported generations, supported answer errors and abstention errors using explicit criteria. Flag high-confidence errors separately. Reserve semantic judgments for manual verification. Lexical mismatch alone is insufficient evidence of hallucination.
- Select ten paired cases from the same development population using seeded random order within wins, losses and ties. Aim for equal wins and losses. If a stratum is sparse, disclose counts and fill from remaining strata in that order. Report paired per-seed outcomes and the partition used. Do not present selected cases as a prevalence estimate.
- Produce the method diagram, main results, latency versus F1, NQ ablations, reliability diagram and depth distribution in PDF and 300 dpi PNG. Retain the underlying source tables and figure settings.

## Phase gates

| Phase | Evidence needed for approval |
|---|---|
| 0 | Committed scaffold, protocol, dependency pins and passing configuration tests |
| 1 | Four validated subsets, reproducible hashes, distribution statistics and overlap checks |
| 2 | NQ development diagnostics and four complete retrieval baselines on every dataset and seed |
| 3 | Adaptive and calibration tests, training artifacts, NQ development deltas and failure analysis if needed |
| 4 | Main matrix, failure ledger, means, standard deviations, intervals, paired tests and efficiency |
| 5 | Five NQ ablations, error sample, paired cases and six figures for review |
| 6 | Verified references, results tied to logs and a manuscript that compiles cleanly |
| 7 | Fresh-checkout reproduction, tests, lint, hashes, citation metadata and release tag |
