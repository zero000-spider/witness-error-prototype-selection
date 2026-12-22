"""Seal inputs and run the prespecified 10%-retention study."""

import argparse
from datetime import datetime
import gc
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter

import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_info, threadpool_limits

from inputs import E1, E2, FORMAL, ROOT, SEEDS, prepare_new, read_case, sha, source_file, write_json
from runner import MemoryTrace, rss_bytes, unweighted_refinement
from selection_methods import OTHER_METHODS, RANK_METHODS, initial_clusters, planned_alternatives, psc_marks, select
from prototypes import medoids, quotas

REPEATS = 3
WORKSPACE = ROOT.parent


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def controls_check():
    rng = np.random.default_rng(51)
    labels = np.repeat(np.array(["a", "b"]), 28)
    x = rng.normal(size=(56, 4)) + (labels == "b")[:, None]
    wx, wy = x[::4] + .04, labels[::4]
    size = 8
    cap, initial = planned_alternatives(x, labels, wx, wy, size, 372)
    ref, lists = medoids(x, labels, quotas(labels, size), 372)
    here, ours, _ = initial_clusters(x, labels, quotas(labels, size), 372)
    assert np.array_equal(ref, initial) and np.array_equal(ref, here)
    assert all(np.array_equal(a, b) for a, b in zip(lists, ours, strict=True))
    for method in (*RANK_METHODS, *OTHER_METHODS):
        result = select(x, labels, wx, wy, size, 372, method, cap)
        if method in ("c1", "random"):
            expected, swaps = unweighted_refinement(
                x, labels, ref, lists, wx, wy, 372, method == "random",
                lambda *args: None, cap if method == "random" else None,
            )
            assert np.array_equal(expected, result.subset) and swaps == result.swaps
        if method != "psc_native":
            assert len(np.unique(result.subset)) == size
    # Mixed cluster: class b points at 3 and 9 first find a at 1 and 10,
    # and those two have nearest class b points at 3 and 9. Pure cluster: one center exemplar.
    concrete = np.array([[0.], [1.], [3.], [9.], [10.], [21.], [22.]])
    marks, _, _ = psc_marks(concrete, np.array(["a", "a", "b", "b", "a", "b", "b"]),
                             np.array([0, 0, 0, 0, 0, 1, 1]), np.array([[5.], [21.5]]), True)
    assert np.array_equal(np.flatnonzero(marks), [1, 2, 3, 4, 5])
    print("Synthetic parity, both PSC modes, and cluster rule checked.", flush=True)


def measure(x, y, wx, wy, size, seed, method, cap):
    gc.collect()
    initial_rss = rss_bytes()
    watcher = MemoryTrace()
    watcher.thread.start()
    begin = perf_counter()
    try:
        result = select(x, y, wx, wy, size, seed, method, cap)
    finally:
        stop = perf_counter()
        watcher.done.set()
        watcher.thread.join()
    peak = max(watcher.peak(initial_rss, stop), rss_bytes())
    return result, {
        "select_s": stop - begin, "initialize_s": result.initialization_s, "order_s": result.ordering_s,
        "rss_start_mib": initial_rss / 2**20, "rss_observed_peak_mib": peak / 2**20,
        "rss_observed_growth_mib": (peak - initial_rss) / 2**20, "rss_poll_samples": len(watcher.samples),
    }


def main_case(name, seed, target, reference):
    training, labels, testing, truth, pool_ids, witness_ids = read_case(name, seed, target)
    prep_start = perf_counter()
    scaler = StandardScaler().fit(training[pool_ids])
    x, wx, test = scaler.transform(training[pool_ids]), scaler.transform(training[witness_ids]), scaler.transform(testing)
    y, wy = labels[pool_ids], labels[witness_ids]
    size = max(2 * len(np.unique(y)), round(.10 * len(x)))
    shared_preprocess_s = perf_counter() - prep_start
    cap, planned = planned_alternatives(x, y, wx, wy, size, seed)
    methods = (*RANK_METHODS, *OTHER_METHODS) if name in E2 else RANK_METHODS
    histories, retained, schedule = {m: [] for m in methods}, {}, []
    number = (*E1, *E2).index(name)
    rng = np.random.default_rng(np.random.SeedSequence([71841, number, seed]))
    for repeat in range(REPEATS):
        order = list(rng.permutation(np.array(methods)))
        schedule.append(order)
        for method in order:
            result, timing = measure(x, y, wx, wy, size, seed, method, cap)
            assert len(np.unique(result.subset)) == len(result.subset)
            assert (result.subset >= 0).all() and (result.subset < len(x)).all()
            if method != "psc_native":
                assert len(result.subset) == size
            if method in RANK_METHODS:
                assert np.array_equal(result.initial_subset, planned) and result.alternatives == cap
            if method in retained:
                assert np.array_equal(retained[method].subset, result.subset)
            else:
                retained[method] = result
            histories[method].append(timing)

    rows = {}
    archive = {"truth": truth, "initial": planned}
    truth_classes = np.unique(truth)
    for method, result in retained.items():
        start = perf_counter()
        clf = KNeighborsClassifier(n_neighbors=1, algorithm="brute", n_jobs=1)
        pred = clf.fit(x[result.subset], y[result.subset]).predict(test)
        evaluate_s = perf_counter() - start
        macro = f1_score(truth, pred, labels=truth_classes, average="macro", zero_division=0)
        accuracy = accuracy_score(truth, pred)
        recalls = recall_score(truth, pred, labels=truth_classes, average=None, zero_division=0)
        rows[method] = {
            "macro_f1": macro, "accuracy": accuracy, "recall": dict(zip(truth_classes, recalls)),
            "selected": len(result.subset), "retained_fraction": len(result.subset) / len(x),
            "alternatives": result.alternatives, "swaps": result.swaps, "cluster_visits": result.cluster_visits,
            "psc_proposals": result.psc_proposals, "psc_filled": result.psc_filled,
            "psc_clusters": result.psc_clusters, "psc_border_checks": result.psc_border_checks,
            "prediction_s": evaluate_s, "repeats": histories[method],
        }
        archive[method + "_indices"] = result.subset
        archive[method + "_pred"] = pred
        if method in RANK_METHODS:
            archive[method + "_rank"] = result.rank
            archive[method + "_visited"] = result.visited
        if method == "c1":
            archive["initial_witness_count"] = result.counts
            archive["initial_witness_errors"] = result.errors
            archive["cluster_sizes"] = result.cluster_sizes

    key = f"{name}_{seed}"
    output = target / ("e1" if name in E1 else "e2")
    output.mkdir(parents=True, exist_ok=True)
    temp = output / (key + ".tmp.npz")
    np.savez_compressed(temp, **archive)
    temp.replace(output / (key + ".npz"))
    write_json(output / (key + ".json"), {
        "data": name, "seed": seed, "pool": len(x), "witness": len(wx), "outer_test": len(test),
        "capacity": size, "budget": cap, "preprocess_s": shared_preprocess_s,
        "order": schedule, "methods": rows,
    })
    values = " ".join(f"{method}={rows[method]['macro_f1']:.4f}" for method in methods)
    print(f"{key}: m={size}, B={cap}, {values}", flush=True)

