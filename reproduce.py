"""Run the published experiment configurations against verified public data."""

import argparse
import json
import os
from pathlib import Path
from shutil import copytree
import subprocess
import sys

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"

import pandas as pd
from threadpoolctl import threadpool_limits

from fetch_data import ROOT, sha
from restore_arrays import restore_arrays


def verify_release():
    checked = json.loads((ROOT / "release_files.sha256.json").read_text(encoding="utf-8"))
    for path, expected in checked.items():
        if sha(ROOT / path) != expected:
            raise ValueError(f"Released file differs: {path}")
    print(f"Verified {len(checked)} release files", flush=True)


def verify_data(names):
    manifest = json.loads((ROOT / "data_sources.json").read_text(encoding="utf-8"))
    for entry in manifest:
        if entry["name"] in names and sha(ROOT / entry["path"]) != entry["sha256"]:
            raise ValueError(f"Dataset differs: {entry['name']}")


def main():
    arg = argparse.ArgumentParser()
    arg.add_argument("experiment", choices=("verify", "smoke", "orders", "fixed", "mechanism", "historical", "long"))
    arg.add_argument("--out", type=Path)
    args = arg.parse_args()
    verify_release()
    if args.experiment == "verify":
        return
    if not args.out:
        arg.error("--out is required for experiment commands")
    out = args.out.resolve()
    if out.exists():
        raise FileExistsError("Choose a new output directory.")
    out.mkdir(parents=True)
    restore_arrays(ROOT)
    root = ROOT / "C1_Decisive_Validation"
    sys.path.insert(0, str(root))
    from benchmark import controls_check, main_case
    from inputs import E1, E2, SEEDS
    from runner import DATASETS, benchmarks
    from summaries import main as summarize_orders

    fixed_root = ROOT / "C1_PAA_Final_Validation"
    sys.path.insert(0, str(fixed_root))
    from budget_and_mechanism import DATASETS as FIXED_DATASETS
    from budget_and_mechanism import fixed_case, mechanism_case, mechanism_summary, paired

    with threadpool_limits(limits=1):
        if args.experiment in ("smoke", "orders"):
            blocks = (("optdigits", 372), ("htru2", 372)) if args.experiment == "smoke" else (
                (name, seed) for name in (*E1, *E2) for seed in SEEDS
            )
            blocks = tuple(blocks)
            verify_data({name for name, _ in blocks})
            controls_check()
            copytree(root / "results/splits", out / "splits")
            expected = pd.read_csv(root / "results/per_seed.csv").set_index(["dataset", "seed", "method"])
            for name, seed in blocks:
                main_case(name, seed, out, None)
                panel = "e1" if name in E1 else "e2"
                result = json.loads((out / panel / f"{name}_{seed}.json").read_text(encoding="utf-8"))
                for method, performance in result["methods"].items():
                    for metric in ("macro_f1", "accuracy"):
                        observed = performance[metric]
                        assert abs(observed - expected.loc[(name, seed, method), metric]) < 1e-11
            if args.experiment == "orders":
                summarize_orders(out, ("e1", "e2"))
            else:
                raw = pd.DataFrame(fixed_case("htru2", 372))
                ref = pd.read_csv(fixed_root / "results/fixed_per_seed.csv").query("dataset == 'htru2' and seed == 372")
                check = raw.merge(ref, on=["dataset", "seed", "budget", "method"], validate="one_to_one")
                assert len(check) == 10 and (check.macro_f1_x - check.macro_f1_y).abs().max() < 1e-11
                check.to_csv(out / "fixed_smoke.csv", index=False)
                print("Smoke passed: 14 archived selector scores and 10 fixed-budget scores reproduced.", flush=True)
        elif args.experiment == "fixed":
            verify_data(FIXED_DATASETS)
            data = pd.DataFrame(row for name in FIXED_DATASETS for seed in SEEDS for row in fixed_case(name, seed))
            data.to_csv(out / "fixed_per_seed.csv", index=False)
            pd.DataFrame(paired(data)).to_csv(out / "fixed_paired.csv", index=False)
        elif args.experiment == "mechanism":
            verify_data((*E1, *E2))
            data = pd.DataFrame(row for name in (*E1, *E2) for seed in SEEDS for row in mechanism_case(name, seed))
            data.to_csv(out / "archived_visits.csv", index=False)
            pd.DataFrame(mechanism_summary(data)).to_csv(out / "mechanism_per_seed.csv", index=False)
        else:
            verify_data(DATASETS)
            formal = ROOT / "C1_Formal"
            if args.experiment == "historical":
                copytree(formal / "results/splits", out / "splits")
                benchmarks(out / "runs", out / "splits", None, None)
            else:
                for name in DATASETS:
                    for seed in SEEDS:
                        subprocess.run([sys.executable, str(formal / "SpFixedIS_Long/run.py"),
                                        str(out), name, str(seed)], check=True)


if __name__ == "__main__":
    main()
