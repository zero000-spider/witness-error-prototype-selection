"""Summarize paired results without pooling the independent panel into E1."""

import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd

from inputs import E1, E2, ROOT, SEEDS
from selection_methods import RANK_METHODS

REPLICATES = 20000
BAND = .005


def jaccard(left, right):
    union = np.union1d(left, right)
    return len(np.intersect1d(left, right)) / len(union) if len(union) else 1.


def summary_ci(delta, rng):
    if delta.ndim != 2 or not np.isfinite(delta).all():
        raise ValueError("Need complete paired data-set by seed scores")
    n, m = delta.shape
    data = rng.integers(n, size=(REPLICATES, n, 1))
    seeds = rng.integers(m, size=(REPLICATES, n, m))
    return np.quantile(delta[data, seeds].mean(axis=(1, 2)), [.025, .975])


def pair_frame(frame):
    c1 = frame[frame.method == "c1"]
    comparators = frame[frame.method != "c1"]
    paired = c1.merge(comparators, on=["experiment", "dataset", "seed"],
                      suffixes=("_c1", "_other"), validate="one_to_many")
    paired["comparison"] = paired.method_other
    paired["delta_macro_f1"] = paired.macro_f1_c1 - paired.macro_f1_other
    paired["delta_accuracy"] = paired.accuracy_c1 - paired.accuracy_other
    paired["control_time_over_c1"] = paired.select_s_other / paired.select_s_c1
    paired["delta_sampled_growth_mib"] = paired.rss_observed_growth_mib_c1 - paired.rss_observed_growth_mib_other
    return paired


def comparisons(paired):
    rng = np.random.default_rng(76217)
    parts = [(e, d, m, g) for (e, d, m), g in paired.groupby(["experiment", "dataset", "comparison"])]
    parts += [(e, "equal_dataset_mean", m, g) for (e, m), g in
              paired[paired.experiment == "e1"].groupby(["experiment", "comparison"])]
    rows = []
    for exp, dataset, method, r in parts:
        item = {"experiment": exp, "dataset": dataset, "comparison": method, "datasets": r.dataset.nunique(),
                "units": len(r), "same_capacity": bool((r.selected_c1 == r.selected_other).all()),
                "paired_time_ratio_median": r.control_time_over_c1.median(),
                "paired_time_ratio_min": r.control_time_over_c1.min(),
                "paired_time_ratio_max": r.control_time_over_c1.max()}
        for metric in ("macro_f1", "accuracy"):
            field = "delta_" + metric
            values = r.pivot(index="dataset", columns="seed", values=field).to_numpy()
            low, high = summary_ci(values, rng)
            item.update({
                metric + "_delta_pp": values.mean() * 100,
                metric + "_median_delta_pp": np.median(values) * 100,
                metric + "_min_delta_pp": values.min() * 100,
                metric + "_max_delta_pp": values.max() * 100,
                metric + "_low_pp": low * 100, metric + "_high_pp": high * 100,
            })
            if metric == "macro_f1":
                item.update({
                    "practical_wins": int((values > BAND).sum()), "within_band": int((abs(values) <= BAND).sum()),
                    "practical_losses": int((values < -BAND).sum()),
                    "positive_datasets": int((values.mean(axis=1) > 1e-12).sum()),
                    "interval_inside_band": bool(low >= -BAND and high <= BAND),
                })
        rows.append(item)
    return pd.DataFrame(rows)


def read_results(output, experiments):
    methods_rows, repetitions, similarities, correlations = [], [], [], []
    for panel in experiments:
        expected = {(name, seed) for name in (E1 if panel == "e1" else E2) for seed in SEEDS}
        observed = set()
        for file in sorted((output / panel).glob("*.json")):
            data = json.loads(file.read_text(encoding="utf-8"))
            name, seed = data["data"], data["seed"]
            observed.add((name, seed))
            common = {k: data[k] for k in ("pool", "witness", "outer_test", "capacity", "budget", "preprocess_s")}
            common.update(experiment=panel, dataset=name, seed=seed)
            for method, record in data["methods"].items():
                data_row = {**common, "method": method, **{k: v for k, v in record.items() if k not in ("repeats", "recall")}}
                data_row["class_recall_json"] = json.dumps(record["recall"], sort_keys=True)
                for field in record["repeats"][0]:
                    values = [rep[field] for rep in record["repeats"]]
                    data_row[field] = np.median(values)
                    if field in ("select_s", "rss_observed_growth_mib"):
                        data_row[field + "_max"] = max(values)
                        data_row[field + "_min"] = min(values)
                methods_rows.append(data_row)
                repetitions.extend({**common, "method": method, "repeat": i,
                                    "run_position": data["order"][i].index(method), **row}
                                   for i, row in enumerate(record["repeats"]))
            with np.load(file.with_suffix(".npz")) as archive:
                for left, right in combinations(RANK_METHODS, 2):
                    a, b = archive[left + "_rank"], archive[right + "_rank"]
                    av, bv = archive[left + "_visited"], archive[right + "_visited"]
                    subset_left, subset_right = archive[left + "_indices"], archive[right + "_indices"]
                    similarities.append({
                        **common, "left": left, "right": right,
                        "rank_spearman_with_tiebreak": np.corrcoef(np.argsort(a), np.argsort(b))[0, 1],
                        "order_identical": bool(np.array_equal(a, b)),
                        "active_visit_jaccard": jaccard(av, bv), "active_sequence_identical": bool(np.array_equal(av, bv)),
                        "prototype_jaccard": jaccard(subset_left, subset_right),
                        "prototype_intersection_size": len(np.intersect1d(subset_left, subset_right)),
                    })
                from scipy.stats import spearmanr
                measures = {k: archive[k] for k in ("initial_witness_count", "initial_witness_errors", "cluster_sizes")}
                measures["error_rate"] = np.divide(
                    measures["initial_witness_errors"], measures["initial_witness_count"],
                    out=np.zeros(data["capacity"]), where=measures["initial_witness_count"] != 0)
                for left, right in combinations(measures, 2):
                    a, b = measures[left], measures[right]
                    rho = spearmanr(a, b).statistic if np.ptp(a) and np.ptp(b) else np.nan
                    correlations.append({**common, "left": left, "right": right, "score_spearman": rho})
        if observed != expected:
            raise ValueError(f"Incomplete {panel}: missing {sorted(expected - observed)}")
    return tuple(pd.DataFrame(rows) for rows in (methods_rows, repetitions, similarities, correlations))


def main(output, experiments):
    scores, timing, similarity, correlation = read_results(output, experiments)
    paired = pair_frame(scores)
    comparison = comparisons(paired)
    by_dataset = scores.groupby(["experiment", "dataset", "method"], as_index=False).agg(
        seeds=("macro_f1", "size"), macro_f1=("macro_f1", "mean"), accuracy=("accuracy", "mean"),
        min_f1=("macro_f1", "min"), max_f1=("macro_f1", "max"), selected_min=("selected", "min"),
        selected_max=("selected", "max"), retention_mean=("retained_fraction", "mean"),
        mean_alternatives=("alternatives", "mean"), mean_swaps=("swaps", "mean"),
        mean_cluster_visits=("cluster_visits", "mean"), median_initialize_s=("initialize_s", "median"),
        median_order_s=("order_s", "median"), median_select_s=("select_s", "median"),
        median_peak_mib=("rss_observed_peak_mib", "median"), median_growth_mib=("rss_observed_growth_mib", "median"),
        max_growth_mib=("rss_observed_growth_mib_max", "max"), mean_psc_fill=("psc_filled", "mean"),
        mean_psc_proposals=("psc_proposals", "mean"),
    )
    columns = ("rank_spearman_with_tiebreak", "active_visit_jaccard", "prototype_jaccard",
               "order_identical", "active_sequence_identical")
    similar_summary = similarity.groupby(["experiment", "dataset", "left", "right"], as_index=False)[list(columns)].mean()
    for name, table in {
        "per_seed": scores, "timing_repetitions": timing, "paired_cases": paired,
        "per_dataset": by_dataset, "paired_statistics": comparison, "rank_similarity": similarity,
        "rank_similarity_by_dataset": similar_summary, "score_correlations": correlation,
    }.items():
        table.to_csv(output / (name + ".csv"), index=False)
    print(f"Summarized {len(scores)} method/seed outcomes and {len(timing)} selection timings.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path, nargs="?", default=ROOT / "results")
    parser.add_argument("--panels", nargs="+", choices=["e1", "e2"], required=True)
    args = parser.parse_args()
    main(args.output, args.panels)
