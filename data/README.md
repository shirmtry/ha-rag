# Data acquisition protocol

**Phase 0 status** · No data has been downloaded. `scripts/download_data.py` is reserved for the Phase 1 downloader. It currently exits before accessing the network or writing output. Run future Make commands from the repository root.

## Planned subsets

| Dataset | Development | Held-out evaluation | Special handling |
|---|---:|---:|---|
| Natural Questions (NQ) | 500 | 2,000 | Primary dataset. Retain passage provenance and answer aliases. |
| TriviaQA | 500 | 2,000 | Keep canonical and alternate answer forms together. |
| HotpotQA | 500 | 1,000 | Preserve every annotated supporting document and its sentence references. |
| SQuAD v2 | 500 | 2,000 | Retain answerable and unanswerable questions and any empty answer sets. |

These are requested sizes, not measured statistics. The local labels `dev` and `test` describe experimental roles. Name the actual upstream split and configuration for each sample. Never describe a resampled validation split as an official hidden test set.

## Acquisition and validation contract

1. The downloader will use Hugging Face `datasets` with explicit source configurations and pinned revisions. Record source identifiers, licenses, label availability, fingerprints and cache locations. Script all conversions. Do not require manual edits or a private answer file.
2. Place source caches under `data/raw/` and generated JSONL, split manifests and corpus indexes under `data/processed/`. Only empty directory markers are tracked. Derive stable IDs before sampling. Keep the full record of exclusions, duplicates and source-to-local split mappings.
3. Use stable source ordering and sample without replacement at seed 42. Preserve disjoint normalized questions across development and held-out evaluation. Report passage overlap for shared evidence and cross-dataset question overlap separately. Restrict development fitting to the partitions in [the protocol](../docs/METHOD.md).
4. Freeze one corpus per dataset and query-independent passage IDs. Store text and provenance separately from question labels. Every retriever must search this same corpus. Keep gold links out of the candidate builder and answers out of the index metadata.
5. Validate counts, nonempty questions and passage texts, ID uniqueness, answerability, support coverage, split isolation, JSONL schema and rerun checksums. Record coverage gaps instead of inventing positives. If source access or evidence support fails, retain the error and report the blocking source before considering changes.
6. Generate `results/data_stats.json` from validated files with the seed, timestamp, config hash, source fingerprints, subset sizes, lengths, vocabulary statistics and inclusion rules. All summaries will distinguish empty references and aliases. There is no statistics file at this stage.

See [the reproduction guide](../docs/REPRODUCE.md) for the planned command sequence and [the experiment ledger](../docs/EXPERIMENTS.md) for artifact requirements.
