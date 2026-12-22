"""Fixed-budget real prototype selection, evaluated with deterministic 1-NN."""
from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile
from io import BytesIO, StringIO

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.io import arff
from sklearn.cluster import KMeans
from sklearn.datasets import load_wine
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler


def group_partition(x, fraction, seed=372):
    groups = np.unique(x, axis=0, return_inverse=True)[1]
    return next(GroupShuffleSplit(n_splits=1, test_size=fraction, random_state=seed).split(x, groups=groups))


def data(path, name, group_split=False):
    if name == "wine":
        x, y = load_wine(return_X_y=True)
        return train_test_split(x, y, test_size=.30, random_state=372, stratify=y)
    with ZipFile(path / (name + ".zip")) as archive:
        if name == "spambase":
            table = pd.read_csv(archive.open("spambase.data"), header=None)
            x, y = table.iloc[:, :-1].to_numpy(float), table.iloc[:, -1].to_numpy(str)
            if group_split:
                a, b = group_partition(x, .30)
                return x[a], x[b], y[a], y[b]
            return train_test_split(x, y, test_size=.30, random_state=372, stratify=y)
        if name == "drybean":
            record = next(s for s in archive.namelist() if s.lower().endswith(".arff"))
            table, _ = arff.loadarff(StringIO(archive.read(record).decode("utf-8-sig")))
            frame = pd.DataFrame(table)
            x = frame.iloc[:, :-1].to_numpy(float)
            y = frame.iloc[:, -1].str.decode("utf-8").to_numpy(str)
            if group_split:
                a, b = group_partition(x, .30)
                return x[a], x[b], y[a], y[b]
            return train_test_split(x, y, test_size=.30, random_state=372, stratify=y)
        if name == "letter":
            record = next(s for s in archive.namelist() if s.endswith(".data"))
            table = pd.read_csv(archive.open(record), header=None).dropna()
            x, y = table.iloc[:, 1:].to_numpy(float), table[0].to_numpy(str)
            return x[:16000], x[16000:], y[:16000], y[16000:]
        if name == "segment":
            parts = []
            for key in ("segmentation.data", "segmentation.test"):
                lines = archive.read(key).splitlines()
                records = b"\n".join(line for line in lines if line.split(b",")[0] in {
                    b"BRICKFACE", b"SKY", b"FOLIAGE", b"CEMENT", b"WINDOW", b"PATH", b"GRASS",
                })
                parts.append(pd.read_csv(BytesIO(records), header=None))
            return (parts[0].iloc[:, 1:].to_numpy(float), parts[1].iloc[:, 1:].to_numpy(float),
                    parts[0][0].to_numpy(str), parts[1][0].to_numpy(str))
        if name == "avila":
            parts = [pd.read_csv(archive.open(f"avila/avila-{stage}.txt"), header=None)
                     for stage in ("tr", "ts")]
            return (parts[0].iloc[:, :-1].to_numpy(float), parts[1].iloc[:, :-1].to_numpy(float),
                    parts[0].iloc[:, -1].to_numpy(str), parts[1].iloc[:, -1].to_numpy(str))
        sources = ("sat.trn", "sat.tst") if name == "satimage" else (
            (name + ".tra", name + ".tes")
        )
        delimiter = None if name == "satimage" else ","
        parts = [np.loadtxt(archive.open(k), delimiter=delimiter) for k in sources]
    return parts[0][:, :-1], parts[1][:, :-1], parts[0][:, -1], parts[1][:, -1]


def quotas(y, size):
    labels, counts = np.unique(y, return_counts=True)
    ideal = size * counts / counts.sum()
    allocations = np.maximum(1, np.floor(ideal).astype(int))
    while allocations.sum() != size:
        if allocations.sum() < size:
            allocations[np.argmax(np.where(allocations < counts, ideal - allocations, -np.inf))] += 1
        else:
            allocations[np.argmax(np.where(allocations > 1, allocations - ideal, -np.inf))] -= 1
    return [(np.flatnonzero(y == label), qty) for label, qty in zip(labels, allocations, strict=True)]


def medoids(x, y, groups, seed):
    anchors, candidates = [], []
    for group, qty in groups:
        model = KMeans(n_clusters=qty, n_init=3, random_state=seed)
        part = model.fit_predict(x[group])
        for label, center in enumerate(model.cluster_centers_):
            pool = group[part == label]
            if not len(pool):
                continue
            dist = np.square(x[pool] - center).sum(axis=1)
            nearest = pool[np.argsort(dist, kind="stable")[:8]]
            anchors.append(nearest[0])
            candidates.append(nearest)
        assigned = sum(y[k] == y[group[0]] for k in anchors)
        if assigned < qty:
            remaining = np.setdiff1d(group, anchors)[:qty - assigned]
            anchors.extend(remaining)
            candidates.extend([[k] for k in remaining])
    return np.array(anchors), candidates


def farthest(x, groups):
    selected = []
    for group, quota in groups:
        z = x[group]
        nearest = np.square(z - z.mean(axis=0)).sum(axis=1)
        current = int(nearest.argmin())
        spread = np.full(len(z), np.inf)
        for _ in range(quota):
            selected.append(group[current])
            spread = np.minimum(spread, np.square(z - z[current]).sum(axis=1))
            spread[current] = -1
            current = int(spread.argmax())
    return np.array(selected)


def swap_with_witness(x, y, anchors, candidates, wx, wy, class_balanced=True, random_cells=False):
    anchors = anchors.copy()
    distances = cdist(wx, x[anchors], metric="sqeuclidean").astype("float32")
    labels, counts = np.unique(wy, return_counts=True)
    weights = np.ones(len(wy))
    if class_balanced:
        for label, count in zip(labels, counts, strict=True):
            weights[wy == label] = 1 / count
    nearest = distances.argmin(axis=1)
    misclassified = y[anchors[nearest]] != wy
    boundary_mass = np.bincount(
        nearest, weights=weights * misclassified, minlength=len(anchors),
    )
    rank = (np.random.default_rng(372).permutation(len(anchors)) if random_cells
            else np.argsort(-boundary_mass, kind="stable"))
    cells = rank[:min(80, len(anchors))]
    changed = 0
    for col in cells:
        if len(candidates[col]) < 2:
            continue
        old = distances[:, col].copy()
        distances[:, col] = np.inf
        other = distances.argmin(axis=1)
        other_min = distances[np.arange(len(wx)), other]
        rival_error = y[anchors[other]] != wy
        own_error = y[anchors[col]] != wy

        def cost(candidate_distance):
            # Match 1-NN's stable priority for an equal distance.
            wins = (candidate_distance < other_min) | ((candidate_distance == other_min) & (col < other))
            return weights @ np.where(wins, own_error, rival_error)

        costs = np.array([cost(old)])
        alt = np.asarray(candidates[col][1:])
        new = cdist(wx, x[alt], metric="sqeuclidean").astype("float32")
        costs = np.r_[costs, [cost(new[:, j]) for j in range(len(alt))]]
        best = int(costs.argmin())
        if best > 0 and costs[best] < costs[0] - 1e-12:
            distances[:, col] = new[:, best - 1]
            anchors[col] = alt[best - 1]
            changed += 1
        else:
            distances[:, col] = old
    return anchors, changed


def predict(x, y, test):
    clf = KNeighborsClassifier(n_neighbors=1, algorithm="brute", n_jobs=1)
    clf.fit(x, y)
    # Warm a fixed prefix, then take the median of three whole-query runs.
    clf.predict(test[:min(32, len(test))])
    times = []
    for _ in range(3):
        start = perf_counter()
        pred = clf.predict(test)
        times.append(perf_counter() - start)
    return pred, float(np.median(times))


def bounded_hillclimb(x, y, anchors, candidates, wx, wy):
    """Random same-cell mutation and validation acceptance with a matched proposal cap."""
    rng = np.random.default_rng(372)
    anchors = anchors.copy()
    matrix = cdist(wx, x[anchors], metric="sqeuclidean").astype("float32")
    nearest = matrix.argmin(axis=1)
    rows = np.arange(len(wx))
    cells = [i for i, ids in enumerate(candidates) if len(ids) > 1]
    count = min(80, len(anchors)) * 7
    changed = 0
    current = np.count_nonzero(y[anchors[nearest]] != wy)
    for i in rng.choice(cells, size=count, replace=True) if cells else []:
        options = np.asarray(candidates[i])
        candidate = rng.choice(options[options != anchors[i]])
        other = nearest.copy()
        affected = nearest == i
        if affected.any():
            local = matrix[affected].copy()
            local[:, i] = np.inf
            other[affected] = local.argmin(axis=1)
        old_distance = matrix[rows, other]
        new_distance = cdist(wx, x[[candidate]], metric="sqeuclidean")[:, 0].astype("float32")
        wins = (new_distance < old_distance) | ((new_distance == old_distance) & (i < other))
        trial = np.where(wins, i, other)
        error = np.count_nonzero(y[anchors[trial]] != wy)
        if error < current:
            matrix[:, i] = new_distance
            nearest = trial
            anchors[i] = candidate
            changed += 1
            current = error
    return anchors, changed


def fcnn_budget(x, y, size, anchors):
    """FCNN1 nearest-enemy rounds truncated at the shared prototype budget."""
    selected = []
    for label in np.unique(y):
        group = np.flatnonzero(y == label)
        distances = np.square(x[group] - x[group].mean(axis=0)).sum(axis=1)
        selected.append(int(group[distances.argmin()]))
    nearest = np.full(len(y), np.inf)
    owner = np.zeros(len(y), dtype=int)
    new = selected.copy()
    condensed = len(selected)
    while new and len(selected) < size:
        delta = cdist(x, x[new], metric="sqeuclidean")
        local = delta.argmin(axis=1)
        dist = delta[np.arange(len(y)), local]
        update = dist < nearest
        owner[update] = np.asarray(new)[local[update]]
        nearest[update] = dist[update]
        wrong = np.flatnonzero(y[owner] != y)
        wrong = wrong[~np.isin(wrong, selected)]
        if not len(wrong):
            break
        by_distance = wrong[np.argsort(nearest[wrong], kind="stable")]
        first = np.sort(np.unique(owner[by_distance], return_index=True)[1])
        new = by_distance[first][:size - len(selected)].tolist()
        selected.extend(new)
        condensed = len(selected)
    if len(selected) < size:
        used = set(selected)
        unselected = [i for i in anchors if i not in used]
        selected.extend(unselected[:size - len(selected)])
    return np.asarray(selected), condensed


def run(path, out, stage):
    out.mkdir(exist_ok=True, parents=True)
    names = {
        "development": ("wine", "pendigits"), "confirmation": ("optdigits", "satimage", "letter"),
        "supplement": ("segment", "avila"), "mechanism": ("spambase", "drybean"),
        "grouped": ("spambase", "drybean"),
    }[stage]
    details, predictions = [], []
    for name in names:
        start = perf_counter()
        x, test, y, truth = data(path, name, group_split=stage == "grouped")
        a, b = (group_partition(x, .25) if stage == "grouped" else
                train_test_split(np.arange(len(y)), test_size=.25, random_state=372, stratify=y))
        scaler = StandardScaler().fit(x[a])
        x, wx, test = scaler.transform(x[a]), scaler.transform(x[b]), scaler.transform(test)
        y, wy = y[a], y[b]
        truth = truth.astype(str)

        def record(method, ratio, subset, seconds, changes=0, fcnn_core=None):
            pred, query = predict(x[subset], y[subset], test)
            pred = pred.astype(str)
            details.append({
                "dataset": name, "method": method, "budget": ratio, "samples": len(subset),
                "accuracy": np.mean(pred == truth), "macro_f1": f1_score(truth, pred, average="macro"),
                "selection_s": seconds, "query_s": query, "swaps": changes,
                "fcnn_core_selected": fcnn_core,
                "pool_rows": len(a), "witness_rows": len(b), "test_rows": len(truth),
            })
            predictions.extend(zip(
                [name] * len(truth), [method] * len(truth), [ratio] * len(truth),
                range(len(truth)), truth, pred, strict=True,
            ))

        record("full_pool", 1.0, np.arange(len(x)), 0)
        for ratio in (.10, .20):
            size = max(len(np.unique(y)) * 2, round(len(y) * ratio))
            groups = quotas(y, size)
            for seed in (372, 811, 1093):
                timer = perf_counter()
                rng = np.random.default_rng(seed)
                subset = np.concatenate([rng.choice(g, q, replace=False) for g, q in groups])
                record(f"stratified_random_{seed}", ratio, subset, perf_counter() - timer)
            timer = perf_counter()
            record("farthest_first", ratio, farthest(x, groups), perf_counter() - timer)
            timer = perf_counter()
            anchors, candidates = medoids(x, y, groups, 372)
            construction = perf_counter() - timer
            record("cluster_medoid", ratio, anchors, construction)
            for method, balanced in (("witness_unweighted", False), ("witness_balanced", True)):
                timer = perf_counter()
                subset, changed = swap_with_witness(x, y, anchors, candidates, wx, wy, balanced)
                assert len(np.unique(subset)) == size
                record(method, ratio, subset, construction + perf_counter() - timer, changed)
            if stage == "supplement":
                timer = perf_counter()
                subset, changed = bounded_hillclimb(x, y, anchors, candidates, wx, wy)
                assert len(np.unique(subset)) == size
                record("bounded_hillclimb", ratio, subset, construction + perf_counter() - timer, changed)
            if stage in ("mechanism", "grouped"):
                timer = perf_counter()
                subset, changed = swap_with_witness(x, y, anchors, candidates, wx, wy, False, True)
                record("witness_random_cells", ratio, subset, construction + perf_counter() - timer, changed)
                timer = perf_counter()
                subset, condensed = fcnn_budget(x, y, size, anchors)
                assert len(np.unique(subset)) == size
                build = perf_counter() - timer
                if condensed < size:
                    build += construction
                record("fcnn_budget", ratio, subset, build, fcnn_core=condensed)
        print(f"{name} completed in {perf_counter() - start:.2f} s", flush=True)
    result = pd.DataFrame(details)
    result.to_csv(out / f"C_{stage}.csv", index=False)
    pd.DataFrame(predictions, columns=["dataset", "method", "budget", "row", "truth", "prediction"]).to_csv(
        out / f"C_{stage}_predictions.csv.gz", index=False,
    )
    print(result.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("stage", choices=("development", "confirmation", "supplement", "mechanism", "grouped"))
    args = parser.parse_args()
    run(args.data, args.output, args.stage)
