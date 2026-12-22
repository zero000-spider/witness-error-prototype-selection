"""Paired summaries of the completed C1 benchmark and failure diagnostics."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.preprocessing import StandardScaler

from runner import DATASETS, DEVELOPMENT, METHODS, RATIOS, SEEDS, prepared, medoids, quotas

BOOTSTRAPS = 3000
CONTROLS = [method for method in METHODS if method != "c1"]
KEY = ["dataset", "seed", "ratio", "regime"]


def paired(raw):
    metrics = ["macro_f1", "selection_s", "rss_peak_mb", "rss_increase_mb"]
    candidate = raw[raw.method.eq("c1")][KEY + metrics]
    comparisons = raw[raw.method.ne("c1")][KEY + ["method"] + metrics].merge(
        candidate, on=KEY, suffixes=("_control", "_c1"), validate="many_to_one",
    )
    comparisons["f1_delta"] = comparisons.macro_f1_c1 - comparisons.macro_f1_control
    comparisons["speedup"] = comparisons.selection_s_control / comparisons.selection_s_c1
    comparisons["rss_delta"] = comparisons.rss_increase_mb_c1 - comparisons.rss_increase_mb_control
    return comparisons


def split_bootstrap(frame, rng):
    table = frame.pivot(index="dataset", columns="seed", values="f1_delta")
    a = table.to_numpy()
    assert np.isfinite(a).all()
    n, seeds = a.shape
    pick_data = rng.integers(n, size=(BOOTSTRAPS, n, 1))
    pick_seed = rng.integers(seeds, size=(BOOTSTRAPS, n, seeds))
    replicate = a[pick_data, pick_seed].mean(axis=(1, 2))
    low, high = np.quantile(replicate, [.025, .975])
    return a.mean(), low, high


def aggregate(compare, rng):
    rows = []
    masks = {
        "benchmarks": ~compare.dataset.isin(DEVELOPMENT),
        "without_rebuilt": ~compare.dataset.isin(DEVELOPMENT | {"letter", "segment"}),
        "all_existing": np.ones(len(compare), dtype=bool),
    }
    for view, mask in masks.items():
        for (ratio, regime, baseline), g in compare[mask].groupby(["ratio", "regime", "method"]):
            delta, lo, hi = split_bootstrap(g, rng)
            avg = g.groupby("dataset").f1_delta.mean()
            rows.append({
                "panel": view, "ratio": ratio, "regime": regime, "baseline": baseline,
                "datasets": len(avg), "paired_cases": len(g), "f1_delta": delta, "ci_low": lo, "ci_high": hi,
                "datasets_mean_positive": int((avg > 1e-8).sum()),
                "case_win": int((g.f1_delta > .005).sum()),
                "case_near_tie": int((g.f1_delta.abs() <= .005).sum()),
                "case_loss": int((g.f1_delta < -.005).sum()),
                "median_selection_speedup_control_over_c1": g.speedup.median(),
                "median_rss_increase_delta_mb": g.rss_delta.median(),
            })
    return pd.DataFrame(rows)


def feasibility(raw):
    table = raw.copy()
    table["random_fallback"] = table.origin.eq("stratified_fallback")
    table["medoid_only"] = table.origin.eq("medoid")
    table["primary_method_output"] = (~table["random_fallback"]) & (
        ~table["medoid_only"] | table.method.eq("medoid")
    )
    rows = table.groupby(["role", "ratio", "regime", "method"]).agg(
        cases=("macro_f1", "size"), f1=("macro_f1", "mean"),
        fallback_rate=("random_fallback", "mean"), medoid_only_rate=("medoid_only", "mean"),
        method_output_rate=("primary_method_output", "mean"), capped_rate=("time_limited", "mean"),
        median_evals=("spsa_evaluations", "median"), selection_median_s=("selection_s", "median"),
        return_median_s=("actual_return_s", "median"), peak_median_mb=("rss_peak_mb", "median"),
        increase_median_mb=("rss_increase_mb", "median"), increase_max_mb=("rss_increase_mb", "max"),
    )
    return rows.reset_index()


def frontiers(raw):
    rows = []
    for (name, seed, ratio, regime), g in raw.groupby(KEY):
        methods = g.set_index("method")
        c1 = methods.loc["c1"]
        others = methods.drop("c1")
        # This retrospective diagnostic does not choose an operational model.
        best = others.macro_f1.idxmax()
        dominates = (
            (others.macro_f1 >= c1.macro_f1)
            & (others.selection_s <= c1.selection_s)
            & ((others.macro_f1 > c1.macro_f1 + 1e-8) | (others.selection_s < c1.selection_s - .001))
        )
        rows.append({
            "dataset": name, "seed": seed, "ratio": ratio, "regime": regime,
            "best_other_on_test": best,
            "gap_to_retrospective_best": c1.macro_f1 - others.loc[best].macro_f1,
            "c1_on_observed_frontier": not dominates.any(),
            "observed_dominators": ",".join(others.index[dominates]),
        })
    return pd.DataFrame(rows)


def failure_diagnostics(raw, output):
    records = []
    cases = raw[raw.regime.eq("capacity")]
    for name in DATASETS:
        x, y, _, truth, _ = prepared(name)
        for seed in SEEDS:
            with np.load(output / "splits" / f"{name}_{seed}.npz") as lock:
                a, w = lock["pool_ids"], lock["witness_ids"]
            scaler = StandardScaler().fit(x[a])
            tx, wx = scaler.transform(x[a]), scaler.transform(x[w])
            for ratio in RATIOS:
                with np.load(output / "runs" / f"{name}_{seed}_{int(ratio * 100)}.npz") as snapshot:
                    anchors = snapshot["medoid_capacity_subset"]
                    outputs = {method: snapshot[f"{method}_capacity_pred"] for method in METHODS}
                dist = cdist(wx, tx[anchors], metric="sqeuclidean").astype("float32")
                closest = dist.argmin(axis=1)
                errors = y[a][anchors[closest]] != y[w]
                bins = np.bincount(closest, weights=errors, minlength=len(anchors))
                dense = np.sort(bins)[-min(80, len(anchors)):]
                selected = cases[cases.dataset.eq(name) & cases.seed.eq(seed) & cases.ratio.eq(ratio)]
                performance = selected.set_index("method").macro_f1
                labels, counts = np.unique(y[a], return_counts=True)
                rare = labels[np.argsort(counts, kind="stable")[:max(1, len(labels) // 3)]]
                fixed, candidates = medoids(tx, y[a], quotas(y[a], len(anchors)), seed)
                assert np.array_equal(fixed, anchors)
                cap = min(80, len(anchors))
                c1_cells = np.argsort(-bins, kind="stable")[:cap]
                random = np.random.default_rng(seed).permutation(len(anchors))[:cap]
                rare_recall = {}
                for method, prediction in outputs.items():
                    values = [np.mean(prediction[truth == label] == label) for label in rare if (truth == label).any()]
                    rare_recall[f"rare_recall_{method}"] = np.mean(values) if values else np.nan
                records.append({
                    "dataset": name, "seed": seed, "ratio": ratio, "capacity": len(anchors),
                    "witness_errors": int(errors.sum()), "witness_error_rate": errors.mean(),
                    "initial_error_clusters": int(np.sum(bins > 0)), "reached_fraction_of_initial_errors":
                    float(dense.sum() / errors.sum()) if errors.any() else 0.,
                    "fraction_of_anchors_visited_at_most": min(80, len(anchors)) / len(anchors),
                    "c1_candidate_alternatives": sum(len(candidates[i]) - 1 for i in c1_cells),
                    "random_candidate_alternatives": sum(len(candidates[i]) - 1 for i in random),
                    "minimum_pool_class": min(counts), "imbalance": max(counts) / min(counts),
                    "delta_c1_random_cells": performance.c1 - performance.random_cells,
                    "delta_c1_medoid": performance.c1 - performance.medoid,
                    "delta_c1_spfixedis_native": performance.c1 - performance.spfixedis_native,
                    "delta_c1_spfixedis_witness": performance.c1 - performance.spfixedis_witness,
                    **rare_recall,
                })
    return pd.DataFrame(records)


def main(output):
    records = [row for path in sorted((output / "runs").glob("*.json"))
               for row in json.loads(path.read_text(encoding="utf-8"))]
    raw = pd.DataFrame(records)
    expected = len(DATASETS) * len(SEEDS) * len(RATIOS) * len(METHODS) * 4
    if len(raw) != expected:
        raise ValueError(f"Not complete: {len(raw)}/{expected}")
    assert not raw.duplicated(KEY + ["method"]).any()
    assert (raw.groupby(KEY).capacity.nunique() == 1).all()
    assert (raw.ready_s <= raw.selection_s + 1e-8).all()
    assert (raw.rss_peak_mb >= raw.rss_start_mb).all()
    raw.sort_values(KEY + ["method"]).to_csv(output / "all_cells.csv", index=False)
    rng = np.random.default_rng(60623)
    compare = paired(raw)
    compare.to_csv(output / "paired_cases.csv", index=False)
    agg = aggregate(compare, rng)
    agg.to_csv(output / "paired_summary.csv", index=False)
    feasibility(raw).to_csv(output / "cost_and_feasibility.csv", index=False)
    frontiers(raw).to_csv(output / "frontier_diagnostics.csv", index=False)
    raw.groupby(["dataset", "ratio", "regime", "method"]).agg(
        seeds=("seed", "size"), mean_f1=("macro_f1", "mean"), sd_f1=("macro_f1", "std"),
        min_f1=("macro_f1", "min"), max_f1=("macro_f1", "max"),
        selection_s=("selection_s", "median"), rss_peak_mb=("rss_peak_mb", "median"),
        rss_increase_mb=("rss_increase_mb", "median"),
    ).reset_index().to_csv(output / "per_dataset.csv", index=False)
    diagnostic = failure_diagnostics(raw, output)
    diagnostic.to_csv(output / "failure_conditions.csv", index=False)
    print(f"Verified {expected} outcomes across {len(raw.groupby(KEY))} paired cells.", flush=True)
    print(agg[(agg.panel == "benchmarks") & (agg.regime.isin(["capacity", "1.0", "3.0"]))]
          .round(5).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    main(parser.parse_args().output)
