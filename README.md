# Witness-Error-Guided Prototype Selection under a Limited Replacement Budget

This repository contains the reference implementation, frozen split indices, study results, statistical scripts and figure sources for the manuscript prepared for *Pattern Analysis and Applications*.

## Manuscript artwork

Regenerate the three monochrome figures used in the manuscript from the released summaries. The script writes EPS, PDF and SVG vector files and 1200 dpi PNGs. Figure 1 is an illustrative workflow. Figures 2 and 3 use the released experiment summaries and can be regenerated without running any experiment.

```powershell
./.venv/Scripts/python.exe figures/plot_manuscript_figures.py --out ./runs/manuscript-figures
```

Use the setup commands below to install the pinned dependencies. The artwork uses Arial when available and falls back to DejaVu Sans.

## Robustness Revision

The manuscript’s Section 5.5 and Table 5 use the fixed-512 comparison in `C1_PAA_Final_Robustness/results/paired.csv`. Appendix D uses `C1_PAA_Final_Validation/results/mechanism_per_seed.csv`, `C1_PAA_Final_Robustness/results/by_dataset.csv` and `similarity_by_dataset.csv`. Appendix E uses `archive_reverification.json`, `archive_uncertainty.csv` and `har_leave_one_block.csv` in the robustness results directory. The blocks in the latter file are in ascending order of the original public HAR volunteer codes. All paths in this paragraph other than the file names in the last two lists are relative to the repository root. See [the fixed-512 protocol](C1_PAA_Final_Robustness/PROTOCOL.md).

Rebuild the reported fixed-512 tables from the released case records and traces without fitting or selection:

```powershell
./.venv/Scripts/python.exe C1_PAA_Final_Robustness/summarize_margin.py --out ./runs/margin-archive-tables
```

To reproduce the selector outputs and collect local timing, fetch the four public datasets and run all six frozen priorities:

```powershell
./.venv/Scripts/python.exe fetch_data.py har htru2 optdigits spambase
./.venv/Scripts/python.exe C1_PAA_Final_Robustness/run_margin.py --out ./runs/margin
./.venv/Scripts/python.exe C1_PAA_Final_Robustness/summarize_margin.py --source ./runs/margin --out ./runs/margin-tables
```

For the test-group bootstrap, generate the primary matched-budget predictions using the `orders` command described below and pass its output directory to the script. This is a reproduction of the existing protocol. The public release contains the resulting aggregate statistics and selector traces. Row-level predictions, labels and participant files are generated or obtained locally from the public sources.

```powershell
./.venv/Scripts/python.exe C1_PAA_Final_Robustness/recheck_test_uncertainty.py --orders ./runs/orders
```

## Environment

Use 64-bit Python 3.12 on Windows for the full benchmarks. The working-set sampler uses the Windows process API. The source figures can be regenerated on other platforms with the pinned dependencies.

```powershell
py -3.12 -m venv .venv
./.venv/Scripts/python.exe -m pip install -r requirements.txt
./.venv/Scripts/python.exe reproduce.py verify
```

## Data and first run

The download script uses the original repositories and checks each archive against the byte fingerprint in `data_sources.json`. See [dataset attribution](DATA_SOURCES.md). If the upstream archive changes, the download check stops before benchmark execution.

```powershell
./.venv/Scripts/python.exe fetch_data.py optdigits htru2
./.venv/Scripts/python.exe reproduce.py smoke --out ./runs/smoke
```

The smoke command checks the two PSC rules on a synthetic fixture, reproduces 14 archived selector results on Optdigits and HTRU2 at seed 372, and compares ten HTRU2 fixed-budget results from the same seed. Each run needs a new output folder. Published archives are never overwritten by the commands below.

## Full experiments and figures

```powershell
./.venv/Scripts/python.exe fetch_data.py
./.venv/Scripts/python.exe reproduce.py orders --out ./runs/orders
./.venv/Scripts/python.exe reproduce.py fixed --out ./runs/fixed
./.venv/Scripts/python.exe reproduce.py mechanism --out ./runs/mechanism
./.venv/Scripts/python.exe reproduce.py historical --out ./runs/historical
./.venv/Scripts/python.exe C1_Formal/summarize.py ./runs/historical
./.venv/Scripts/python.exe reproduce.py long --out ./runs/long
./.venv/Scripts/python.exe C1_Formal/SpFixedIS_Long/summarize.py ./runs/long
./.venv/Scripts/python.exe figures/plot_figures.py
```

| Command | Reference results |
| --- | --- |
| `orders` | `C1_Decisive_Validation/results/` contains the five priority rules on the seven exploratory datasets and the nine methods on HAR and HTRU2. |
| `fixed` | `C1_PAA_Final_Validation/results/fixed_per_seed.csv` contains 200 method runs at 256 or 512 candidate evaluations. `fixed_paired.csv` contains paired effect estimates and intervals. |
| `mechanism` | `C1_PAA_Final_Validation/results/archived_visits.csv` records effective slot visits and reconstructed witness-error reductions. |
| `historical`, `long` | `C1_Formal/results/` and `C1_Formal/SpFixedIS_Long/results/` contain the reference capacity, timing and author-default SpFixedIS results. Timing depends on hardware and software. |
| `plot_figures.py` | Reads `Fig2_source.csv` and `Fig3_source.csv` and draws the method diagram. Outputs EPS and 600-dpi PNG. |

The frozen seeds are 372, 811, 1093, 1729 and 2617. The released `c1` identifier denotes Witness Error Count. The split indices and selected-slot traces are plain JSON arrays with explicit shape and data type. A benchmark command automatically reconstructs local NumPy inputs. The exploratory test files or grouped splits are identified by source and test checksums. The HAR split uses its original volunteer partition and HTRU2 uses the archived exact-feature grouping. The scaler is fitted only on the candidate pool. The witness partition guides updates and the outer test is reserved for evaluation. Candidate-pool retention and retention relative to all outer training rows use different denominators.

Figure regeneration uses the reference measurements from the manuscript, including the reference timing values. Reproduced timing and working-set measurements describe the local machine. See [third-party notices](THIRD_PARTY.md) for source rights and attribution.
