# Reproduction guide

## Current scope

This checkout supports installation, offline protocol tests, lint and inspection of the planned pipeline. Data acquisition, model runs, aggregation, charts and manuscript compilation are reserved for the subsequent approved phases. No full reproduction or runtime claim is made. Expected data, prediction and table hashes will be added after an independent clean-checkout rerun. Timing and UTC timestamps must be audited separately from deterministic artifacts.

## 1. Create an isolated environment

Start at the repository root. Use 64-bit CPython 3.11 and GNU Make. Record the exact Python patch level. The direct and transitive distributions in `requirements.txt` have exact versions. Platform markers select the applicable wheels. Setup pins the pip version and calls `pip check`. A package index is needed on the first installation.

On Linux, create a local virtual environment.

```sh
python3.11 -m venv .venv
make setup
make test lint
make -n reproduce
```

On Windows, use PowerShell with a registered Python 3.11 interpreter and GNU Make. Substitute `make` if that is the name of your GNU Make executable.

```powershell
py -3.11 -m venv .venv
mingw32-make setup
mingw32-make test lint
mingw32-make -n reproduce
```

The Makefile detects `.venv/Scripts/python.exe` or `.venv/bin/python` before falling back to `python`. If the checkout is on a slow disk, use a local SSD for the virtual environment. The following example overrides interpreter discovery for the current PowerShell session. Use it in place of the preceding environment creation steps.

```powershell
$envDir = Join-Path $env:LOCALAPPDATA 'ha-rag\venvs\py311'
py -3.11 -m venv $envDir
$pythonPath = Join-Path $envDir 'Scripts\python.exe'
mingw32-make "PYTHON=$pythonPath" setup test lint
```

Alternatively, use Conda from a checkout without a local `.venv`. This environment definition delegates the scientific dependencies to the same requirements file.

```sh
conda env create --file environment.yml
conda activate ha-rag
make PYTHON=python test lint
```

For direct script calls, place `src` on `PYTHONPATH`. Make sets this automatically. The configured seed for setup and test commands is 42. Individual experiments must relaunch their workers with the corresponding experiment seed set **before** Python starts. See [the run contract](EXPERIMENTS.md).

## 2. Verify the installation

The tests cover split sizes, score and cost metrics, model revision pins, control definitions, seed counts and disjoint development roles. They require no model or data download. Ruff checks code and formatting. To check the ML stack from an activated environment, use this command.

```sh
python -c "import datasets, faiss, rank_bm25, torch, transformers; print(torch.__version__, torch.cuda.is_available())"
```

Use a single device for each comparison group. Verify the installed PyTorch build and driver before a GPU run. A CPU-only environment cannot validate CUDA memory or GPU runtime. The default model is FLAN-T5 Base. If the available compute requires a smaller model or dataset, record the reason and a separate resolved profile before running any comparisons. Keep every method component and every named control. Do not combine profiles within a result row.

## 3. Inspect the release workflow

`make -n reproduce` prints the command order without acquiring data or running inference. The future `make reproduce` entry point chains these targets sequentially. Standalone targets assume that the artifacts of earlier steps exist.

| Target | Contract | Phase 0 status |
|---|---|---|
| `setup` | Install the locked environment and check consistency | Available |
| `test`, `lint` | Check protocol and source quality | Available |
| `data` | Fetch, validate and cache reproducible QA splits | Pending Phase 1 |
| `baselines` | Evaluate the four fixed systems and save the development reference scores | Pending Phase 2 |
| `train` | Fit development-only temperatures and predictor, after baseline validation | Pending Phase 3 |
| `run-all` | Run `baselines` and `train` in sequence before the adaptive systems and controls | Pending Phases 2–5 |
| `evaluate`, `eval` | Recompute metrics, paired tests and tables | Pending Phase 4 |
| `figures` | Generate PDF and PNG figures | Pending Phase 5 |
| `paper` | Compile `paper/main.tex` with `latexmk` and pdfLaTeX | Pending Phase 6 |
| `reproduce` | Run the complete chain in a fresh checkout | Pending Phase 7 verification |

The staged research process validates the baselines before developing the adaptive method. The release pipeline must retain the prerequisite baseline measurements used to train the constrained policy. A bootstrap checkout cannot produce valid later-stage outputs. Missing implementations deliberately exit with an error.

## 4. Audit the eventual run

- Match the source revision, resolved configuration hash, split IDs, data hashes and model revisions to the run manifest. Check for a dirty working tree and confirm the recorded execution profile.
- Match seed and query IDs pairwise before comparing predictions. Keep failed attempts and ensure incomplete cells remain marked. Regenerate all table values from predictions and compare the accompanying manifests.
- Check the generated table and figure inputs, compile from the paper directory with `latexmk -pdf main.tex` and inspect the log for undefined references or citations. Verify each numerical statement against a recorded run or generated macro.
- Preserve existing results when repeating the pipeline. Compare stable artifacts by hash. Timing, peak allocation, environment snapshots and run identifiers are machine- or execution-specific.
