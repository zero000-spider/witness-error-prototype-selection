"""Capacity-matched comparisons on HAR and HTRU2 with frozen outer tests."""

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "C1_PAA_Final_Validation")]
from budget_and_mechanism import (E2, SEEDS, fixed_search, initial_clusters,
                                 initial_statistics, prepare, quotas, stable_descending)
from restore_arrays import restore_arrays

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from threadpoolctl import threadpool_limits

METHODS = ("error_count", "crs_quota", "ga_witness")


def graph_representatives(pool, groups):
    """Greedy coverage of reverse within-class 10-NN neighborhoods."""
    selected = []
    for group, capacity in groups:
        points = pool[group]
        model = NearestNeighbors(n_neighbors=min(10, len(group) - 1),
                                 algorithm="brute", n_jobs=1).fit(points)
        forward = model.kneighbors(return_distance=False)
        # Include each vertex itself. Use all edges, with no similarity cutoff.
        reverse = [[] for _ in group]
        for row, neighbors in enumerate(forward):
            reverse[row].append(row)
            for col in neighbors:
                reverse[col].append(row)
        covered = np.zeros(len(group), dtype=bool)
        gain = np.array([len(rows) for rows in reverse])
        for _ in range(capacity):
            vertex = int(gain.argmax())
            selected.append(group[vertex])
            gain[vertex] = -1
            for row in reverse[vertex]:
                if covered[row]:
                    continue
                covered[row] = True
                for col in (*forward[row], row):
                    if gain[col] >= 0:
                        gain[col] -= 1
    return np.asarray(selected)


def genetic_selector(pool, labels, witness, witness_labels, groups, seed):
    """Use GA1 operators with class quotas and witness accuracy as fitness."""
    rng = np.random.default_rng(seed)
    # Pool index is the fitness tie-break after sorting the chromosome.
    distances = cdist(witness, pool, "sqeuclidean")
    position_groups = np.repeat(np.arange(len(groups)), [size for _, size in groups])
    size = len(position_groups)
    population = [np.concatenate([rng.choice(rows, capacity, replace=False)
                                  for rows, capacity in groups]) for _ in range(20)]
    evaluations = 0

    def evaluate(chromosome):
        nonlocal evaluations
        evaluations += 1
        bank = np.sort(chromosome)
        prediction = labels[bank[distances[:, bank].argmin(axis=1)]]
        return int(np.count_nonzero(prediction == witness_labels))

    fitness = np.array([evaluate(c) for c in population])
    for _ in range(20):
        elite = int(fitness.argmax())
        children = [population[elite].copy()]
        scores = [fitness[elite]]
        while len(children) < 20:
            contenders = rng.integers(20, size=(2, 3))
            parents = contenders[np.arange(2), fitness[contenders].argmax(axis=1)]
            child = population[parents[0]].copy()
            if rng.random() < .8:
                cut = rng.integers(1, size)
                child[cut:] = population[parents[1]][cut:]
            used = set()
            for pos, gene in enumerate(child):
                if gene in used:
                    rows, _ = groups[position_groups[pos]]
                    replacement = int(rng.choice(rows))
                    while replacement in used:
                        replacement = int(rng.choice(rows))
                    child[pos] = replacement
                used.add(int(child[pos]))
            for pos in np.flatnonzero(rng.random(size) < .1):
                rows, capacity = groups[position_groups[pos]]
                if capacity == len(rows):
                    continue
                replacement = int(rng.choice(rows))
                while replacement in used:
                    replacement = int(rng.choice(rows))
                used.remove(int(child[pos]))
                child[pos] = replacement
                used.add(replacement)
            children.append(child)
            scores.append(evaluate(child))
        population, fitness = children, np.asarray(scores)
    return np.sort(population[int(fitness.argmax())]), evaluations


def run_case(dataset, seed):
    x, y, wx, wy, test, truth = prepare(dataset, seed)
    capacity = max(2 * len(np.unique(y)), round(.1 * len(x)))
    groups = quotas(y, capacity)
    archived = pd.read_csv(ROOT / "extension" / f"{dataset}_{seed}.csv")
    archive_f1 = archived.query("budget == 512 and tie == 0 and method == 'c1'").macro_f1.item()
    order = np.random.default_rng([102564, seed]).permutation(METHODS)
    for method in order:
        start = perf_counter()
        if method == "error_count":
            initial, candidates, _ = initial_clusters(x, y, groups, seed)
            cache = cdist(wx, x[initial], "sqeuclidean").astype("float32")
            _, errors = initial_statistics(cache, y[initial], wy)
            bank = fixed_search(x, y, wx, wy, initial, candidates, cache,
                                stable_descending(errors), 512)[0]
            evaluations = 512
        elif method == "crs_quota":
            bank = graph_representatives(x, groups)
            evaluations = 0
        else:
            bank, evaluations = genetic_selector(x, y, wx, wy, groups, seed)
        seconds = perf_counter() - start
        assert len(bank) == len(np.unique(bank)) == capacity
        assert all(np.count_nonzero(np.isin(bank, rows)) == n for rows, n in groups)
        model = KNeighborsClassifier(n_neighbors=1, algorithm="brute", n_jobs=1)
        pred = model.fit(x[bank], y[bank]).predict(test)
        f1 = f1_score(truth, pred, average="macro")
        if method == "error_count":
            np.testing.assert_allclose(f1, archive_f1, atol=1e-12, rtol=0)
        recalls = recall_score(truth, pred, average=None, zero_division=0)
        yield dict(dataset=dataset, seed=seed, method=method, capacity=capacity,
                   macro_f1=f1, accuracy=accuracy_score(truth, pred),
                   selection_s=seconds, evaluations=evaluations,
                   recalls=json.dumps(dict(zip(map(int, np.unique(truth)), recalls))),
                   indices=json.dumps(bank.tolist()))


def summarize(input_csv, output_dir):
    frame = pd.read_csv(input_csv)
    assert len(frame) in (30, 40) and not frame.duplicated(["dataset", "seed", "method"]).any()
    recalls = []
    paired = []
    bootstrap = np.indices((5,) * 5).reshape(5, -1)
    for dataset, rows in frame.groupby("dataset"):
        wide = rows.pivot(index="seed", columns="method", values="macro_f1")
        for method, group in rows.groupby("method"):
            for label, value in pd.DataFrame(group.recalls.map(json.loads).tolist()).mean().items():
                recalls.append(dict(dataset=dataset, method=method, label=label, recall=value))
            delta = 100 * (wide.error_count - wide[method]).to_numpy()
            lo, hi = np.quantile(delta[bootstrap].mean(axis=0), [.025, .975])
            paired.append(dict(dataset=dataset, method=method, f1=group.macro_f1.mean(),
                               accuracy=group.accuracy.mean(), capacity=group.capacity.mean(),
                               median_s=group.selection_s.median(), difference_pp=delta.mean(),
                               low_pp=lo, high_pp=hi, wins=int((delta > 0).sum()),
                               ties=int((delta == 0).sum()), losses=int((delta < 0).sum())))
    pd.DataFrame(recalls).to_csv(output_dir / "recall.csv", index=False, lineterminator="\n")
    pd.DataFrame(paired).to_csv(output_dir / "summary.csv", index=False, lineterminator="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--summarize", type=Path, help="Recompute tables from a per-seed CSV")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.summarize:
        summarize(args.summarize, args.out)
        return
    restore_arrays(ROOT)
    records = []
    with threadpool_limits(limits=1):
        for dataset in E2:
            for seed in SEEDS:
                records.extend(run_case(dataset, seed))
                print(dataset, seed, flush=True)
    path = args.out / "per_seed.csv"
    pd.DataFrame(records).to_csv(path, index=False, lineterminator="\n")
    summarize(path, args.out)


if __name__ == "__main__":
    main()
