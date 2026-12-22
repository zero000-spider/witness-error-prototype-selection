"""Frozen C1 local search and the independent PSC reference selectors."""

from dataclasses import dataclass
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from prototypes import fcnn_budget, medoids, quotas


RANK_METHODS = ("c1", "random", "witness_count", "error_rate", "cluster_size")
OTHER_METHODS = ("centroid", "fcnn1", "psc_native", "psc_10")
VISIT_LIMIT = 80
KEEP_NEAR_CENTER = 8


@dataclass
class Selection:
    subset: np.ndarray
    initialization_s: float
    ordering_s: float = 0.
    alternatives: int | None = None
    swaps: int | None = None
    cluster_visits: int | None = None
    rank: np.ndarray | None = None
    visited: np.ndarray | None = None
    counts: np.ndarray | None = None
    errors: np.ndarray | None = None
    cluster_sizes: np.ndarray | None = None
    initial_subset: np.ndarray | None = None
    psc_proposals: int | None = None
    psc_filled: int | None = None
    psc_clusters: int | None = None
    psc_border_checks: int | None = None


def initial_clusters(x, y, groups, seed):
    """Mirror frozen medoids(), recording untruncated cluster membership counts."""
    anchors, candidates, sizes = [], [], []
    for group, qty in groups:
        model = KMeans(n_clusters=qty, n_init=3, random_state=seed)
        part = model.fit_predict(x[group])
        for label, center in enumerate(model.cluster_centers_):
            pool = group[part == label]
            if not len(pool):
                continue
            dist = np.square(x[pool] - center).sum(axis=1)
            nearest = pool[np.argsort(dist, kind="stable")[:KEEP_NEAR_CENTER]]
            anchors.append(nearest[0])
            candidates.append(nearest)
            sizes.append(len(pool))
        assigned = sum(y[k] == y[group[0]] for k in anchors)
        if assigned < qty:
            remaining = np.setdiff1d(group, anchors)[:qty - assigned]
            anchors.extend(remaining)
            candidates.extend([[k] for k in remaining])
            sizes.extend([1] * len(remaining))
    return np.asarray(anchors), candidates, np.asarray(sizes)


def initial_statistics(distances, labels, witness_labels):
    closest = distances.argmin(axis=1)
    wrong = labels[closest] != witness_labels
    counts = np.bincount(closest, minlength=len(labels))
    errors = np.bincount(closest[wrong], minlength=len(labels))
    return counts, errors


def stable_descending(scores):
    return np.argsort(-scores, kind="stable")


def planned_alternatives(x, y, wx, wy, size, seed):
    anchors, candidates, _ = initial_clusters(x, y, quotas(y, size), seed)
    d = cdist(wx, x[anchors], metric="sqeuclidean").astype("float32")
    _, errors = initial_statistics(d, y[anchors], wy)
    chosen = stable_descending(errors)[:VISIT_LIMIT]
    return int(sum(len(candidates[j]) - 1 for j in chosen)), anchors


def ranked_select(x, y, wx, wy, size, seed, method, cap):
    begin = perf_counter()
    anchors, candidates, sizes = initial_clusters(x, y, quotas(y, size), seed)
    initial = anchors.copy()
    distances = cdist(wx, x[anchors], metric="sqeuclidean").astype("float32")
    initialized = perf_counter()
    if method in ("c1", "error_rate"):
        counts, errors = initial_statistics(distances, y[anchors], wy)
        scores = errors if method == "c1" else np.divide(
            errors, counts, out=np.zeros(len(counts)), where=counts != 0
        )
        rank = stable_descending(scores)
    elif method == "witness_count":
        counts = np.bincount(distances.argmin(axis=1), minlength=len(anchors))
        errors = None
        rank = stable_descending(counts)
    elif method == "cluster_size":
        counts = errors = None
        rank = stable_descending(sizes)
    else:
        counts = errors = None
        rank = np.random.default_rng(seed).permutation(len(anchors))
    order_end = perf_counter()

    scan = rank[:VISIT_LIMIT] if method == "c1" else rank
    swaps, used, n_visits = 0, 0, 0
    effective = []
    row = np.arange(len(wx))
    for col in scan:
        if method != "c1" and used == cap:
            break
        n_visits += 1
        remaining = candidates[col][1:]
        choice = np.asarray(remaining if method == "c1" else remaining[:cap - used])
        if not len(choice):
            continue
        effective.append(col)
        used += len(choice)
        old = distances[:, col].copy()
        distances[:, col] = np.inf
        other = distances.argmin(axis=1)
        other_min = distances[row, other]
        rival_error = y[anchors[other]] != wy
        own_error = y[anchors[col]] != wy

        def cost(candidate_distance):
            wins = (candidate_distance < other_min) | ((candidate_distance == other_min) & (col < other))
            return np.count_nonzero(np.where(wins, own_error, rival_error))

        new = cdist(wx, x[choice], metric="sqeuclidean").astype("float32")
        costs = [cost(old)] + [cost(new[:, j]) for j in range(len(choice))]
        best = int(np.argmin(costs))
        if best > 0 and costs[best] < costs[0]:
            distances[:, col] = new[:, best - 1]
            anchors[col] = choice[best - 1]
            swaps += 1
        else:
            distances[:, col] = old
    if used != cap:
        raise ValueError(f"Expected {cap} replacement evaluations, got {used}")
    return Selection(
        anchors, initialized - begin, order_end - initialized, used, swaps, n_visits,
        rank, np.asarray(effective, dtype=int), counts, errors, sizes, initial,
    )


def nearest_positions(source, target):
    """Bound temporary distance memory while keeping first-row tie ordering."""
    return np.concatenate([
        cdist(source[i:i + 256], target, metric="sqeuclidean").argmin(axis=1)
        for i in range(0, len(source), 256)
    ])


def psc_marks(x, y, cluster, centers, track_support):
    marks = np.zeros(len(x), dtype=np.int32)
    distances = np.empty(len(x))
    checks = 0
    for cid, center in enumerate(centers):
        members = np.flatnonzero(cluster == cid)
        if not len(members):
            continue
        local = y[members]
        labels, sizes = np.unique(local, return_counts=True)
        if len(labels) == 1 or track_support:
            distances[members] = np.square(x[members] - center).sum(axis=1)
        if len(labels) == 1:
            marks[members[distances[members].argmin()]] = 1
            continue
        main_class = labels[sizes.argmax()]
        majority = members[local == main_class]
        for label in labels[labels != main_class]:
            minority = members[local == label]
            to_major = nearest_positions(x[minority], x[majority])
            used, weights = np.unique(to_major, return_counts=True)
            representatives = majority[used]
            to_minor = nearest_positions(x[representatives], x[minority])
            marks[representatives] += weights
            np.add.at(marks, minority[to_minor], weights)
            checks += len(minority) * (len(majority) + len(used))
    return marks, distances, checks


def psc_select(x, y, size, seed, matched):
    start = perf_counter()
    # The paper takes C as input and used 6 × number of classes for its main tests.
    n_clusters = size if matched else 6 * len(np.unique(y))
    model = KMeans(n_clusters=n_clusters, init="random", n_init=1, random_state=seed)
    cluster = model.fit_predict(x)
    init_time = perf_counter() - start
    support, distances, checks = psc_marks(x, y, cluster, model.cluster_centers_, matched)
    fill_count = 0
    if matched:
        selected = []
        for group, amount in quotas(y, size):
            proposals = group[support[group] > 0]
            prefer = np.lexsort((proposals, distances[proposals], -support[proposals]))
            kept = proposals[prefer[:amount]]
            selected.extend(kept)
            missing = amount - len(kept)
            if missing:
                eligible = group[support[group] == 0]
                local_ranks = np.zeros(len(eligible), dtype=int)
                for cid in np.unique(cluster[eligible]):
                    members = np.flatnonzero(cluster[eligible] == cid)
                    order = np.lexsort((eligible[members], distances[eligible[members]]))
                    local_ranks[members[order]] = np.arange(len(members))
                order = np.lexsort((eligible, distances[eligible], local_ranks))
                selected.extend(eligible[order[:missing]])
                fill_count += missing
        subset = np.sort(np.asarray(selected, dtype=int))
    else:
        subset = np.flatnonzero(support > 0)
    return Selection(subset, init_time, psc_proposals=int(np.count_nonzero(support)),
                     psc_filled=fill_count, psc_clusters=n_clusters, psc_border_checks=checks)


def select(x, y, wx, wy, size, seed, method, cap):
    if method in RANK_METHODS:
        return ranked_select(x, y, wx, wy, size, seed, method, cap)
    if method in ("psc_native", "psc_10"):
        return psc_select(x, y, size, seed, matched=method == "psc_10")
    begin = perf_counter()
    if method == "centroid":
        subset = medoids(x, y, quotas(y, size), seed)[0]
    else:
        class LazyCentroids:
            def __iter__(self):
                return iter(medoids(x, y, quotas(y, size), seed)[0])
        subset, _ = fcnn_budget(x, y, size, LazyCentroids())
    return Selection(subset, perf_counter() - begin)
