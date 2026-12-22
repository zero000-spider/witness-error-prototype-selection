"""Paired summaries using the frozen C1 and short-budget references."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def interval(frame, column, rng):
    values = frame.pivot(index="dataset", columns="seed", values=column).to_numpy()
    if not np.isfinite(values).all():
        raise ValueError(f"Incomplete paired values for {column}")
    n_data, n_seed = values.shape
    data_draw = rng.integers(n_data, size=(3000, n_data, 1))
    seed_draw = rng.integers(n_seed, size=(3000, n_data, n_seed))
    means = values[data_draw, seed_draw].mean(axis=(1, 2))
    low, high = np.quantile(means, [.025, .975])
    return values.mean(), float(low), float(high)


def summarize(output):
    files = sorted(output.glob("*_*.json"))
    records = [json.loads(p.read_text(encoding="utf-8")) for p in files if p.with_suffix(".npz").is_file()]
    raw = pd.DataFrame(records).sort_values(["dataset", "seed"])
    if len(raw) != 45 or raw.duplicated(["dataset", "seed"]).any():
        raise ValueError("All 45 distinct long-budget outcomes are required")
    if not raw.loops.eq(101).all() or len(raw.dataset.unique()) != 9 or len(raw.seed.unique()) != 5:
        raise ValueError("Unexpected optimizer completion or experiment matrix")
    raw["c1_minus_long_f1"] = raw.c1_macro_f1 - raw.long_macro_f1
    raw["long_minus_short_f1"] = raw.long_macro_f1 - raw.short_macro_f1
    raw["speedup_long_over_c1"] = raw.long_selection_s / raw.c1_selection_s
    raw["c1_minus_long_increment_mib"] = raw.c1_sampled_increment_mib - raw.long_sampled_increment_mib
    raw["long_os_growth_mib"] = raw.long_os_peak_after_mib - raw.long_os_peak_before_mib
    raw.to_csv(output / "paired_cases.csv", index=False)
    per_dataset = raw.groupby(["role", "dataset"], as_index=False).agg(
        seeds=("seed", "size"), c1_f1=("c1_macro_f1", "mean"), long_f1=("long_macro_f1", "mean"),
        short_f1=("short_macro_f1", "mean"), c1_minus_long=("c1_minus_long_f1", "mean"),
        delta_min=("c1_minus_long_f1", "min"), delta_max=("c1_minus_long_f1", "max"),
        long_minus_short=("long_minus_short_f1", "mean"),
        c1_median_s=("c1_selection_s", "median"), long_median_s=("long_selection_s", "median"),
        long_min_s=("long_selection_s", "min"), long_max_s=("long_selection_s", "max"),
        median_speedup=("speedup_long_over_c1", "median"),
        c1_peak_mib=("c1_sampled_peak_rss_mib", "median"), long_peak_mib=("long_sampled_peak_rss_mib", "median"),
        c1_increment_mib=("c1_sampled_increment_mib", "median"),
        long_increment_mib=("long_sampled_increment_mib", "median"),
        c1_max_increment_mib=("c1_sampled_increment_mib", "max"),
        long_max_increment_mib=("long_sampled_increment_mib", "max"),
        long_os_peak_mib=("long_os_peak_after_mib", "max"),
        long_median_knn_predictions=("optimizer_knn_predictions", "median"),
    )
    per_dataset.to_csv(output / "per_dataset.csv", index=False)
    rng = np.random.default_rng(60623)
    panels = {
        "benchmark": raw[raw.role == "benchmark"],
        "benchmark_without_rebuilt": raw[(raw.role == "benchmark") & ~raw.dataset.isin(["letter", "segment"])],
        "development": raw[raw.role == "development"],
        "all_existing": raw,
    }
    summary = []
    for name, part in panels.items():
        first, lo, hi = interval(part, "c1_minus_long_f1", rng)
        second, lo2, hi2 = interval(part, "long_minus_short_f1", rng)
        pm = part.groupby("dataset").c1_minus_long_f1.mean()
        summary.append({
            "panel": name, "datasets": len(pm), "cases": len(part),
            "c1_f1": part.c1_macro_f1.mean(), "long_f1": part.long_macro_f1.mean(),
            "short_f1": part.short_macro_f1.mean(), "c1_minus_long": first, "ci_low": lo, "ci_high": hi,
            "long_minus_short": second, "long_minus_short_ci_low": lo2, "long_minus_short_ci_high": hi2,
            "c1_clear_wins": int((part.c1_minus_long_f1 > .005).sum()),
            "near_ties": int((part.c1_minus_long_f1.abs() <= .005).sum()),
            "c1_clear_losses": int((part.c1_minus_long_f1 < -.005).sum()),
            "long_wins_at_least_one_point": int((part.c1_minus_long_f1 <= -.01).sum()),
            "c1_no_slower_and_no_less_accurate": int(
                ((part.c1_selection_s <= part.long_selection_s) & (part.c1_minus_long_f1 >= 0)).sum()
            ),
            "datasets_positive": int((pm > 1e-8).sum()),
            "c1_median_s": part.c1_selection_s.median(), "long_median_s": part.long_selection_s.median(),
            "median_speedup": part.speedup_long_over_c1.median(),
            "min_speedup": part.speedup_long_over_c1.min(), "max_speedup": part.speedup_long_over_c1.max(),
            "c1_sampled_peak_median_mib": part.c1_sampled_peak_rss_mib.median(),
            "long_sampled_peak_median_mib": part.long_sampled_peak_rss_mib.median(),
            "c1_increment_median_mib": part.c1_sampled_increment_mib.median(),
            "long_increment_median_mib": part.long_sampled_increment_mib.median(),
            "c1_increment_max_mib": part.c1_sampled_increment_mib.max(),
            "long_increment_max_mib": part.long_sampled_increment_mib.max(),
            "long_os_peak_max_mib": part.long_os_peak_after_mib.max(),
            "short_cases_time_limited": int(part.short_time_limited.sum()),
        })
    table = pd.DataFrame(summary)
    table.to_csv(output / "summary.csv", index=False)
    print(table.round(5).to_string(index=False))
    print(per_dataset.round(5).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    summarize(parser.parse_args().output)
