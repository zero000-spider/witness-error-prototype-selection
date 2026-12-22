"""Run the pinned author's full default SpFixedIS at the frozen 10% capacity."""
from __future__ import annotations

import argparse
import ctypes
import gc
import hashlib
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

FORMAL = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(FORMAL))
from runner import DATASETS, MEMORY, PROCESS, SEEDS, MemoryTrace, ProcessMemory, prepared
from SpFixedIS import SpFixedIS

FORMAL_RESULTS = FORMAL / "results"
AUTHOR_COMMIT = "66efff5a75b522987057d1f1e9b03a249322bd70"


class CountedKNN(KNeighborsClassifier):
    prediction_calls = 0

    def predict(self, x):
        self.prediction_calls += 1
        return super().predict(x)


def memory_now():
    value = ProcessMemory()
    value.cb = ctypes.sizeof(value)
    if not MEMORY(PROCESS, ctypes.byref(value), value.cb):
        raise ctypes.WinError()
    return int(value.WorkingSetSize), int(value.PeakWorkingSetSize)


def frozen_metrics():
    rows = pd.read_csv(FORMAL_RESULTS / "all_cells.csv")
    selected = rows[(rows["regime"] == "capacity") & (rows["ratio"] == .10)]
    keyed = selected.set_index(["dataset", "seed", "method"])
    if not keyed.index.is_unique:
        raise ValueError("Frozen metrics do not identify a unique method per case")
    return keyed


def child(output, name, seed):
    previous = frozen_metrics()
    reference = previous.loc[(name, seed, "c1")]
    short = previous.loc[(name, seed, "spfixedis_native")]
    capacity = int(reference.capacity)
    x, y, test, truth, outer = prepared(name)
    test_hash = hashlib.sha256(test.tobytes() + truth.tobytes()).hexdigest()
    with np.load(FORMAL_RESULTS / "splits" / f"{name}_{seed}.npz") as groups:
        if str(groups["test_key"]) != test_hash or str(groups["outer"]) != outer:
            raise ValueError(f"{name}/{seed}: frozen split fingerprint differs")
        pool_ids = groups["pool_ids"]
        if len(pool_ids) != int(reference.pool) or len(groups["witness_ids"]) != int(reference.witness):
            raise ValueError(f"{name}/{seed}: frozen training partition size differs")
    old_f1 = float(reference.macro_f1)
    if capacity != int(short.capacity):
        raise ValueError(f"{name}/{seed}: earlier SpFixedIS capacity differs")

    scaler = StandardScaler().fit(x[pool_ids])
    pool = scaler.transform(x[pool_ids])
    labels = y[pool_ids]
    target = scaler.transform(test)
    gc.collect()
    rss_initial, os_peak_before = memory_now()
    trace = MemoryTrace()
    trace.thread.start()
    logging.disable(logging.CRITICAL)
    start = perf_counter()
    try:
        wrapper = CountedKNN(n_neighbors=1, algorithm="brute", n_jobs=1)
        result = SpFixedIS(pool, labels, wrapper=wrapper, scoring=accuracy_score).run(
            num_instances=capacity, random_state=seed,
        ).results
    finally:
        stop = perf_counter()
        trace.done.set()
        trace.thread.join()
    rss_final, os_peak_after = memory_now()
    memory_peak = max(rss_final, trace.peak(rss_initial, stop))
    selected = np.asarray(result["instances"], dtype=np.int32)
    if len(selected) != capacity or len(np.unique(selected)) != capacity:
        raise ValueError(f"{name}/{seed}: long run did not return the requested capacity")
    loss_trace = np.asarray(result["iter_results"]["values"])
    if loss_trace.shape != (101,) or not np.isfinite(loss_trace).all():
        raise ValueError(f"{name}/{seed}: incomplete default optimizer")

    model = KNeighborsClassifier(n_neighbors=1, algorithm="brute", n_jobs=1)
    estimator = model.fit(pool[selected], labels[selected])
    prediction = estimator.predict(target)
    macro = f1_score(truth, prediction, labels=np.unique(truth), average="macro", zero_division=0)
    record = {
        "dataset": name, "seed": seed, "ratio": .10, "role": reference.role, "outer": outer,
        "capacity": capacity, "pool": len(pool), "test": len(test),
        "test_hash": test_hash, "loops": len(loss_trace), "optimizer_knn_predictions": wrapper.prediction_calls,
        "best_complement_accuracy": float(result["best_value"]), "best_iteration": int(result["total_iter_for_opt"]),
        "long_macro_f1": macro, "long_accuracy": accuracy_score(truth, prediction),
        "long_selection_s": stop - start, "long_rss_start_mib": rss_initial / 2**20,
        "long_sampled_peak_rss_mib": memory_peak / 2**20,
        "long_sampled_increment_mib": (memory_peak - rss_initial) / 2**20,
        "long_os_peak_before_mib": os_peak_before / 2**20,
        "long_os_peak_after_mib": os_peak_after / 2**20, "memory_samples": len(trace.samples),
        "c1_macro_f1": old_f1, "c1_selection_s": float(reference.selection_s),
        "c1_sampled_peak_rss_mib": float(reference.rss_peak_mb),
        "c1_sampled_increment_mib": float(reference.rss_increase_mb),
        "short_macro_f1": float(short.macro_f1), "short_selection_s": float(short.selection_s),
        "short_time_limited": bool(short.time_limited),
    }
    key = f"{name}_{seed}"
    temp = output / f"{key}.tmp.npz"
    np.savez_compressed(temp, selected_pool_indices=selected, predicted=prediction, truth=truth,
                        complement_accuracy_history=loss_trace)
    os.replace(temp, output / f"{key}.npz")
    temp = output / f"{key}.tmp"
    temp.write_text(json.dumps(record, indent=2), encoding="utf-8")
    os.replace(temp, output / f"{key}.json")
    print(f"{key}: macro F1 {macro:.5f}; {stop-start:.3f}s; "
          f"sampled RSS {memory_peak/2**20:.2f} MiB; {len(loss_trace)} loops", flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        child(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]))
