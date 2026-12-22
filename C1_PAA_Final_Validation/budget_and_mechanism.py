"""Externally fixed candidate budgets and reconstruction of archived accepted moves."""

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_info, threadpool_limits


ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
ARCHIVE = PROJECT / "C1_Decisive_Validation"
OLD_RESULTS = ARCHIVE / "results"
sys.path.insert(0, str(ARCHIVE))
from inputs import E1, E2, SEEDS, read_case
from prototypes import quotas
from selection_methods import RANK_METHODS, initial_clusters, initial_statistics, stable_descending

BUDGETS = (256, 512)
DATASETS = ("har", "htru2", "optdigits", "spambase")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def prepare(name, seed):
    training, labels, test, test_y, pool, witness = read_case(name, seed, OLD_RESULTS)
    scaler = StandardScaler().fit(training[pool])
    return (scaler.transform(training[pool]), labels[pool], scaler.transform(training[witness]),
            labels[witness], scaler.transform(test), test_y)


def rankings(count, errors, sizes, seed):
    rate = np.divide(errors, count, out=np.zeros(len(count)), where=count > 0)
    return {"c1": stable_descending(errors), "error_rate": stable_descending(rate),
            "witness_count": stable_descending(count), "cluster_size": stable_descending(sizes),
            "random": np.random.default_rng(seed).permutation(len(count))}


def fixed_search(x, y, wx, wy, initial, lists, cache, rank, budget):
    """The frozen candidate rule with a common external cap for every method."""
    anchors, distances = initial.copy(), cache.copy()
    prototype_labels = y[anchors]
    row = np.arange(len(wx))
    spent, swaps, visited = 0, 0, []
    for col in rank:
        choices = np.asarray(lists[col][1:1 + budget - spent], dtype=int)
        if not len(choices):
            continue
        visited.append(col)
        spent += len(choices)
        old = distances[:, col].copy()
        distances[:, col] = np.inf
        other = distances.argmin(axis=1)
        other_min = distances[row, other]
        rival_error = prototype_labels[other] != wy
        own_error = prototype_labels[col] != wy

        def cost(distance):
            wins = (distance < other_min) | ((distance == other_min) & (col < other))
            return np.count_nonzero(np.where(wins, own_error, rival_error))

        new = cdist(wx, x[choices], metric="sqeuclidean").astype("float32")
        costs = [cost(old), *(cost(new[:, j]) for j in range(len(choices)))]
        best = int(np.argmin(costs))
        if best:
            distances[:, col] = new[:, best - 1]
            anchors[col] = choices[best - 1]
            swaps += 1
        else:
            distances[:, col] = old
        if spent == budget:
            break
    if spent != budget:
        raise ValueError(f"Partial budget {spent}/{budget}")
    return anchors, swaps, visited, int(np.count_nonzero(prototype_labels[distances.argmin(1)] != wy))


def fixed_case(name, seed):
    x, y, wx, wy, test, truth = prepare(name, seed)
    start = perf_counter()
    size = max(2 * len(np.unique(y)), round(.10 * len(x)))
    initial, lists, sizes = initial_clusters(x, y, quotas(y, size), seed)
    cache = cdist(wx, x[initial], metric="sqeuclidean").astype("float32")
    initialization_s = perf_counter() - start
    count, errors = initial_statistics(cache, y[initial], wy)
    old_panel = "e1" if name in E1 else "e2"
    with np.load(OLD_RESULTS / old_panel / f"{name}_{seed}.npz") as history:
        assert np.array_equal(history["initial"], initial)
        for method, rank in rankings(count, errors, sizes, seed).items():
            assert np.array_equal(history[f"{method}_rank"], rank)
        historic_b = int(sum(len(lists[j]) - 1 for j in history["c1_rank"][:80]))
        for method in RANK_METHODS:
            r = history[f"{method}_rank"]
            replay = fixed_search(x, y, wx, wy, initial, lists, cache, r, historic_b)
            assert np.array_equal(replay[0], history[f"{method}_indices"]), (name, seed, method)
    options = sum(len(items) - 1 for items in lists)
    rng = np.random.default_rng(np.random.SeedSequence([4062, DATASETS.index(name), seed]))
    for budget in BUDGETS:
        if options < budget:
            yield {"dataset": name, "seed": seed, "budget": budget, "feasible": False,
                   "total_options": options}
            continue
        for method in rng.permutation(RANK_METHODS):
            start = perf_counter()
            # Compute only the active priority inside the auxiliary search timing.
            if method in ("c1", "error_rate"):
                counts, mistakes = initial_statistics(cache, y[initial], wy)
                scores = mistakes if method == "c1" else np.divide(
                    mistakes, counts, out=np.zeros(len(counts)), where=counts > 0
                )
                rank = stable_descending(scores)
            elif method == "witness_count":
                rank = stable_descending(np.bincount(cache.argmin(1), minlength=len(initial)))
            elif method == "cluster_size":
                rank = stable_descending(sizes)
            else:
                rank = np.random.default_rng(seed).permutation(len(initial))
            anchors, swaps, visited, final_error = fixed_search(
                x, y, wx, wy, initial, lists, cache, rank, budget
            )
            seconds = perf_counter() - start
            assert len(np.unique(anchors)) == size and np.array_equal(y[anchors], y[initial])
            assert final_error <= int(errors.sum())
            model = KNeighborsClassifier(n_neighbors=1, algorithm="brute", n_jobs=1)
            pred = model.fit(x[anchors], y[anchors]).predict(test)
            yield {"dataset": name, "seed": seed, "budget": budget, "method": method, "feasible": True,
                   "total_options": options, "matched_archive_budget": historic_b, "selected": size,
                   "macro_f1": f1_score(truth, pred, average="macro", zero_division=0),
                   "accuracy": accuracy_score(truth, pred), "swaps": swaps, "active_slots": len(visited),
                   "initial_witness_errors": int(errors.sum()), "final_witness_errors": final_error,
                   "initialize_s": initialization_s, "ranking_and_search_s": seconds}


def mechanism_case(name, seed):
    x, y, wx, wy, _, _ = prepare(name, seed)
    key = f"{name}_{seed}"
    folder = OLD_RESULTS / ("e1" if name in E1 else "e2")
    metrics = json.loads((folder / f"{key}.json").read_text(encoding="utf-8"))
    with np.load(folder / f"{key}.npz") as record:
        initial, count, errors = (record[k] for k in ("initial", "initial_witness_count", "initial_witness_errors"))
        cache = cdist(wx, x[initial], metric="sqeuclidean").astype("float32")
        assert np.array_equal(count, initial_statistics(cache, y[initial], wy)[0])
        assert np.array_equal(errors, initial_statistics(cache, y[initial], wy)[1])
        total = int(errors.sum())
        prototype_labels = y[initial]
        for method in RANK_METHODS:
            solution = record[f"{method}_indices"]
            visited = record[f"{method}_visited"]
            changed = np.flatnonzero(initial != solution)
            assert np.isin(changed, visited).all() and np.array_equal(y[solution], prototype_labels)
            assert len(changed) == metrics["methods"][method]["swaps"]
            distances, remaining = cache.copy(), total
            for position, col in enumerate(visited):
                reduction = 0
                if solution[col] != initial[col]:
                    distances[:, col] = cdist(wx, x[solution[col:col + 1]], metric="sqeuclidean")[:, 0]
                    after = np.count_nonzero(prototype_labels[distances.argmin(1)] != wy)
                    reduction = remaining - int(after)
                    assert reduction > 0, (name, seed, method, col)
                    remaining = int(after)
                yield {"dataset": name, "seed": seed, "method": method, "visit_index": position,
                       "slot": int(col), "initial_assignment_count": int(count[col]),
                       "initial_errors_here": int(errors[col]), "accepted": int(reduction > 0),
                       "realized_error_reduction": reduction, "initial_total_errors": total,
                       "witness_rows": len(wx), "outer_train_rows": len(wx) + len(x),
                       "candidate_pool_rows": len(x), "prototypes": len(initial),
                       "matched_archive_budget": metrics["budget"]}


def paired(frame):
    rng = np.random.default_rng(7724)
    for (name, budget), group in frame.loc[frame.feasible].groupby(["dataset", "budget"], sort=False):
        f1 = group.pivot(index="seed", columns="method", values="macro_f1")
        acc = group.pivot(index="seed", columns="method", values="accuracy")
        index = rng.integers(len(f1), size=(20_000, len(f1)))
        for comparison in RANK_METHODS[1:]:
            delta = 100 * (f1.c1 - f1[comparison])
            low, high = np.quantile(delta.to_numpy()[index].mean(axis=1), [.025, .975])
            yield {"dataset": name, "budget": budget, "control": comparison, "seeds": len(delta),
                   "macro_f1_delta_pp": delta.mean(), "low_pp": low, "high_pp": high,
                   "accuracy_delta_pp": 100 * (acc.c1 - acc[comparison]).mean(),
                   "wins": int((delta > 1e-10).sum()), "losses": int((delta < -1e-10).sum()),
                   "ties": int((delta.abs() <= 1e-10).sum())}


def mechanism_summary(frame):
    for (name, seed, method), g in frame.groupby(["dataset", "seed", "method"], sort=False):
        first = g.iloc[0]
        linked = g[["initial_errors_here", "realized_error_reduction"]]
        rho = (spearmanr(*linked.to_numpy().T).statistic if linked.nunique().min() > 1 else np.nan)
        yield {"dataset": name, "seed": seed, "method": method, "visited": len(g),
               "accepted_share": g.accepted.mean(), "accepted_per_100_candidates": 100 * g.accepted.sum() / first.matched_archive_budget,
               "initial_rate": first.initial_total_errors / first.witness_rows,
               "mean_initial_errors_visited": g.initial_errors_here.mean(),
               "witness_net_reduction": g.realized_error_reduction.sum(),
               "zero_initial_error_accepts": int(g.loc[g.initial_errors_here == 0, "accepted"].sum()),
               "spearman_initial_errors_vs_realized_reduction": rho,
               "pool_retention": first.prototypes / first.candidate_pool_rows,
               "training_retention": first.prototypes / first.outer_train_rows}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("run", "mechanism"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        if args.action == "run":
            save(output / "environment.json", {"python": sys.version, "numpy": np.__version__,
                 "threads": threadpool_info(), "budgets": BUDGETS})
            rows = []
            for name in DATASETS:
                for seed in SEEDS:
                    rows.extend(fixed_case(name, seed))
                    print(f"{name} {seed} finished", flush=True)
            frame = pd.DataFrame(rows)
            frame.to_csv(output / "fixed_per_seed.csv", index=False)
            pd.DataFrame(paired(frame)).to_csv(output / "fixed_paired.csv", index=False)
        else:
            visits = pd.DataFrame(row for name in (*E1, *E2) for seed in SEEDS for row in mechanism_case(name, seed))
            visits.to_csv(output / "archived_visits.csv", index=False)
            pd.DataFrame(mechanism_summary(visits)).to_csv(output / "mechanism_per_seed.csv", index=False)


if __name__ == "__main__":
    main()
