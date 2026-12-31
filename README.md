# HA-RAG: Hybrid Dense–Sparse Retrieval with Query-Adaptive Reranking and Calibrated Fusion for Retrieval-Augmented Generation

**Phase 0 · Research protocol and repository scaffold.** Setup, configuration checks and lint are available. No datasets, predictions, measured results or manuscript have been produced. Later-stage commands stop with an explanation until their implementations land.

[Project website](https://shirmtry.github.io/ha-rag/) · [Tiếng Việt](https://shirmtry.github.io/ha-rag/?lang=vi) · [Method and equations](docs/METHOD.md) · [Experiment plan](docs/EXPERIMENTS.md) · [Reproduction guide](docs/REPRODUCE.md) · [Data protocol](data/README.md)

## Abstract

A question about a rare name may benefit from exact word matches, while a paraphrased question may need semantic retrieval. How should a system combine these signals, and how many passages should it rerank? We propose HA-RAG, a retrieval-augmented generation pipeline that learns both decisions from query features. A shared network predicts the weight assigned to dense retrieval and the number of passages scored by a cross-encoder. Each retriever’s scores are standardized within the query and temperature scaled using development data. The training objective targets lower reranking latency subject to a recall constraint. A FLAN-T5 reader answers from the three highest-ranked passages, and a separate temperature calibrates answer confidence. We plan paired comparisons against lexical, dense, and hybrid baselines on Natural Questions, TriviaQA, HotpotQA, and SQuAD v2. The evaluation will measure answer quality, retrieval effectiveness, calibration, and inference cost across seeds. Ablations will test which decisions account for observed differences.

## Results

The table reserves space for the primary endpoint, token F1. Each cell will report the mean and sample standard deviation over the configured seeds. Dashes indicate that the experiment has not run.

<!-- BEGIN GENERATED RESULTS -->
| System | Natural Questions | TriviaQA | HotpotQA | SQuAD v2 |
|---|---:|---:|---:|---:|
| BM25 | — | — | — | — |
| E5 | — | — | — | — |
| Hybrid RRF | — | — | — | — |
| Hybrid weighted | — | — | — | — |
| HA-RAG | — | — | — | — |
| Without adaptive reranking | — | — | — | — |
| Without calibrated fusion | — | — | — | — |
| Without both | — | — | — | — |
| Random depth and weight | — | — | — | — |
<!-- END GENERATED RESULTS -->

The [experiment matrix](docs/EXPERIMENTS.md) includes every named system. NQ also has two extra diagnostic ablations. Future tables will derive from saved predictions and include retrieval, QA, efficiency, calibration and paired uncertainty estimates.

## Quickstart

Use CPython 3.11, Git and GNU Make from the root of this checkout. The Makefile automatically selects a local `.venv`. Setup installs the scientific stack without fetching datasets or pretrained model weights.

On Linux, run the following commands in a shell.

```sh
python3.11 -m venv .venv
make setup
make test
make lint
```

On Windows with MinGW GNU Make, use PowerShell.

```powershell
py -3.11 -m venv .venv
mingw32-make setup
mingw32-make test
mingw32-make lint
```

For Conda and interpreter overrides, see [the setup guide](docs/REPRODUCE.md). The tests currently validate the planned experiment configuration. Model behavior requires later stages.

## Reproduction

Use `make -n reproduce` to inspect the full build order without fetching data. The release target `make reproduce` will install dependencies, verify the environment, prepare the QA subsets, measure the baselines, train on development data, run the remaining systems, evaluate predictions, generate figures and compile the paper. This complete workflow is pending. Full reproduction also requires a TeX installation with `latexmk` and pdfLaTeX.

The default plan uses `google/flan-t5-base`. A compute-limited run can explicitly select `google/flan-t5-small` for every compared system. The [configuration](configs/default.yaml) pins the model revisions, target dataset sizes and seeds. Keep distinct profiles in separate summaries.

## License

[MIT](LICENSE) covers the repository code. Third-party data and model weights retain their upstream terms. The repository excludes raw and processed datasets.
