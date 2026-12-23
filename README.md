# Witness-Error-Guided Prototype Selection under a Limited Replacement Budget

This repository provides the implementation, data splits, reference results, and scripts for the figures and statistical analyses.

## Set up and check the installation

The full benchmark uses 64-bit Python 3.12 on Windows because the memory sampler calls the Windows process API. Figure generation also works on other platforms with the Python dependencies installed.

```powershell
py -3.12 -m venv .venv
./.venv/Scripts/python.exe -m pip install -r requirements.txt
./.venv/Scripts/python.exe reproduce.py verify
./.venv/Scripts/python.exe fetch_data.py optdigits htru2
./.venv/Scripts/python.exe reproduce.py smoke --out ./runs/smoke
```

`verify` checks the release files against their recorded hashes. The smoke test checks both PSC rules on a synthetic fixture, 14 selector results on Optdigits and HTRU2, and ten fixed-budget results on HTRU2. Use a new output directory for each run.

The download script checks source files against the hashes in [`data_sources.json`](data_sources.json) before they are used. See [dataset sources](DATA_SOURCES.md) and [third-party notices](THIRD_PARTY.md) for attribution and terms.

## Recreate the manuscript figures

```powershell
./.venv/Scripts/python.exe figures/plot_manuscript_figures.py --out ./runs/manuscript-figures
```

The script draws the method schematic and plots the released results, including the reference selection times. It writes EPS, PDF and SVG vector files and 1200 dpi PNGs. It uses Arial when available and DejaVu Sans otherwise.

## Run the benchmarks

```powershell
./.venv/Scripts/python.exe fetch_data.py
./.venv/Scripts/python.exe reproduce.py orders --out ./runs/orders
./.venv/Scripts/python.exe reproduce.py fixed --out ./runs/fixed
./.venv/Scripts/python.exe reproduce.py mechanism --out ./runs/mechanism
./.venv/Scripts/python.exe reproduce.py historical --out ./runs/historical
./.venv/Scripts/python.exe C1_Formal/summarize.py ./runs/historical
./.venv/Scripts/python.exe reproduce.py long --out ./runs/long
./.venv/Scripts/python.exe C1_Formal/SpFixedIS_Long/summarize.py ./runs/long
```

| Command | Reference results |
| --- | --- |
| `orders` | [Matched-budget results](C1_Decisive_Validation/results/) for the five priorities on the seven exploratory datasets and nine methods on HAR and HTRU2. |
| `fixed` | [200 method runs](C1_PAA_Final_Validation/results/fixed_per_seed.csv) at 256 or 512 evaluations, with [paired estimates and intervals](C1_PAA_Final_Validation/results/fixed_paired.csv). |
| `mechanism` | [Slot visits and witness-error reductions](C1_PAA_Final_Validation/results/archived_visits.csv) and [summaries by dataset and seed](C1_PAA_Final_Validation/results/mechanism_per_seed.csv). |
| `historical`, `long` | [Capacity and timing results](C1_Formal/results/) and [author-default SpFixedIS results](C1_Formal/SpFixedIS_Long/results/). |

The experiments use seeds 372, 811, 1093, 1729 and 2617. The identifier `c1` denotes Witness Error Count. The JSON split indices and traces include their array shapes and data types, and the benchmark runner restores the local NumPy inputs. HAR uses the original volunteer partition. HTRU2 groups rows with identical features. The scaler is fitted on the candidate pool, witness data guide selection, and outer test data are used for evaluation. Retention is reported relative to the candidate pool and, where shown, to the full outer training partition. Timings and memory measurements from new runs describe the local system.

## Reproduce the geometric comparison and uncertainty analysis

The [512-evaluation protocol](C1_PAA_Final_Robustness/PROTOCOL.md) describes the geometric priority and the resampling units. To reconstruct the tables in Section 5.5 and Appendix D from the released records, run:

```powershell
./.venv/Scripts/python.exe C1_PAA_Final_Robustness/summarize_margin.py --out ./runs/margin-tables
```

To run all six priorities and record local selection times:

```powershell
./.venv/Scripts/python.exe fetch_data.py har htru2 optdigits spambase
./.venv/Scripts/python.exe C1_PAA_Final_Robustness/run_margin.py --out ./runs/margin
./.venv/Scripts/python.exe C1_PAA_Final_Robustness/summarize_margin.py --source ./runs/margin --out ./runs/margin-local-tables
```

For the joint bootstrap in Appendix E, first run `reproduce.py orders` as shown above. Pass its output directory to the uncertainty script:

```powershell
./.venv/Scripts/python.exe C1_PAA_Final_Robustness/recheck_test_uncertainty.py --orders ./runs/orders
```

| Manuscript location | Reference files |
| --- | --- |
| Section 5.5 and Table 5 | [Paired contrasts at 512 evaluations](C1_PAA_Final_Robustness/results/paired.csv). |
| Appendix D | [Matched-budget mechanism summaries](C1_PAA_Final_Validation/results/mechanism_per_seed.csv), [results by dataset](C1_PAA_Final_Robustness/results/by_dataset.csv), and [ordering and subset overlaps](C1_PAA_Final_Robustness/results/similarity_by_dataset.csv). |
| Appendix E | [Sensitivity checks](C1_PAA_Final_Robustness/results/archive_reverification.json), [bootstrap intervals](C1_PAA_Final_Robustness/results/archive_uncertainty.csv), and [HAR leave-one-volunteer results](C1_PAA_Final_Robustness/results/har_leave_one_block.csv). HAR blocks follow the ascending volunteer codes in the public data. |

## Appendix F. Fixed budgets, priority ties and initialization

Use the pinned environment and run commands from the extracted project root.
Run `python summarize_extension.py` to reproduce Table 18 and paired differences from the supplied 45 CSVs without downloading datasets. The script checks the 200 overlapping cells against the original four-task scores, accepted moves, visits and final witness losses. Each difference is Error Count minus the comparator in macro F1 percentage points. The low and high columns are percentile limits over all 3,125 ordered resamples of five paired seeds with fixed tests. They do not account for test sampling.

For a full rerun, use a fresh working copy because the scripts replace derived CSVs and timing records. Fetch the data as described above and rename the supplied extension directory to extension_archive. Run the following commands in order.

    python extension.py
    python summarize_extension.py
    python restart.py

The first command restores split arrays, checks the historical subsets and writes one CSV per dataset and seed. It resumes by skipping existing files. The B and options columns give the historical cap and the available candidate count. Tie 0 uses index order. Ties 1–3 use shared random permutations within each seed. Random Order is reused across tie conditions. The paired file reports each contrast and the summary averages tie permutations within seeds. The margin rules run only at 512. The restart file repeats each selection time and macro F1 across class rows. Average by dataset, seed and method before pooling. Timings are descriptive.

For the separate default SpFixedIS comparison, set the C1_FORMAL_RESULTS environment variable to a same-machine historical results directory containing all_cells.csv and splits before running the long comparison. The default is the archived C1_Formal/results directory. Appendix F does not update the archived timing study.


| Analysis | Inputs | Script | Outputs |
| --- | --- | --- | --- |
| Table 18 and tie sensitivity | Nine source archives, archived splits and rankings | extension.py | extension/*.csv (45 files, 1,890 rows) |
| Paired effects and seed intervals | extension/*.csv and C1_PAA_Final_Validation/results/fixed_per_seed.csv | summarize_extension.py | paired_extension.csv and summary_extension.csv |
| Five initializations | HAR and HTRU2 data, splits and fixed-budget scores | restart.py | restart.csv with selection times and class recalls |

## Appendix G. External selectors at matched capacity

The [external comparison](external_baselines/README.md) covers HAR and HTRU2. It reports the graph-based, genetic and author-default SpFixedIS results alongside Error Count at 512 evaluations. The README gives the commands for rebuilding Table 19 from the per-seed results and rerunning the selectors.
