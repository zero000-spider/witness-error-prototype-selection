"""Frozen C1 capacity and wall-clock experiments on existing data."""
from __future__ import annotations

import argparse
from collections import Counter
import ctypes
from ctypes import wintypes
from dataclasses import dataclass
import gc
import hashlib
import json
import logging
import os
from pathlib import Path
import sys
from threading import Event, Thread
from time import perf_counter

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(PROJECT / "data" / "spfixedis"))
from prototypes import data, fcnn_budget, medoids, quotas, swap_with_witness
from SpFixedIS import SpFixedISKernel

DATASETS = (
    "wine", "pendigits", "optdigits", "satimage", "letter", "segment",
    "avila", "spambase", "drybean",
)
SEEDS = (372, 811, 1093, 1729, 2617)
RATIOS = (.10, .20)
WALL = (.25, 1., 3.)
SP_MAX_WALL = 6.
METHODS = (
    "medoid", "c1", "random_cells", "fcnn1", "spfixedis_native", "spfixedis_witness",
)
DEVELOPMENT = {"wine", "pendigits"}


def same_rows(left, right):
    ids = np.unique(np.vstack((left, right)), axis=0, return_inverse=True)[1]
    return int(np.isin(ids[len(left):], ids[:len(left)]).sum())


def group_split(x, fraction, seed):
    groups = np.unique(x, axis=0, return_inverse=True)[1]
    return next(GroupShuffleSplit(n_splits=1, test_size=fraction, random_state=seed).split(x, groups=groups))


def prepared(name):
    grouped_sources = {"spambase", "drybean"}
    rebuilt = {"letter", "segment"}
    x, test, y, truth = data(PROJECT / "data", name, group_split=name in grouped_sources)
    outer = "previous_fixed_outer"
    if name in grouped_sources:
        outer = "previous_exact_group_outer"
    elif name in rebuilt:
        both = np.vstack((x, test))
        labels = np.r_[y, truth]
        train_ix, test_ix = group_split(both, .30, 372)
        x, test, y, truth = both[train_ix], both[test_ix], labels[train_ix], labels[test_ix]
        outer = "rebuilt_exact_group_outer"
    overlap = same_rows(x, test)
    if overlap:
        raise ValueError(f"{name}: {overlap} overlapping outer test rows")
    y, truth = y.astype(str), truth.astype(str)
    return x, y, test, truth, outer


def prepare_run(root):
    root.mkdir(parents=True, exist_ok=True)
    records = []
    for name in DATASETS:
        x, y, test, truth, outer = prepared(name)
        test_key = hashlib.sha256(test.tobytes() + truth.tobytes()).hexdigest()
        for seed in SEEDS:
            a, w = group_split(x, .25, seed)
            overlap = same_rows(x[a], x[w])
            assert overlap == 0
            if not set(y[a]) == set(y):
                raise ValueError(f"{name}: seed {seed} missing class in candidate pool")
            path = root / f"{name}_{seed}.npz"
            np.savez_compressed(path, pool_ids=a, witness_ids=w, test_key=test_key, outer=outer)
            records.append({
                "dataset": name, "seed": seed, "outer": outer, "pool": len(a), "witness": len(w),
                "test": len(test), "outer_overlap": 0, "witness_overlap": overlap,
                "test_sha256": test_key, "pool_labels": dict(Counter(y[a])),
                "test_labels": dict(Counter(truth)),
            })
    (root / "manifest.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    return records


class ProcessMemory(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
        *[(name, ctypes.c_size_t) for name in (
            "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
            "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
            "PagefileUsage", "PeakPagefileUsage", "PrivateUsage",
        )],
    ]


MEMORY = ctypes.WinDLL("psapi").GetProcessMemoryInfo
MEMORY.argtypes = [wintypes.HANDLE, ctypes.POINTER(ProcessMemory), wintypes.DWORD]
MEMORY.restype = wintypes.BOOL
PROCESS_FN = ctypes.WinDLL("kernel32").GetCurrentProcess
PROCESS_FN.restype = wintypes.HANDLE
PROCESS = PROCESS_FN()


def rss_bytes():
    value = ProcessMemory()
    value.cb = ctypes.sizeof(value)
    if not MEMORY(PROCESS, ctypes.byref(value), value.cb):
        raise ctypes.WinError()
    return int(value.WorkingSetSize)


class MemoryTrace:
    def __init__(self):
        self.samples = []
        self.done = Event()
        self.thread = Thread(target=self.sample, daemon=True)

    def sample(self):
        while not self.done.wait(.002):
            self.samples.append((perf_counter(), rss_bytes()))

    def read(self):
        self.samples.append((perf_counter(), rss_bytes()))

    def peak(self, old, end):
        return max([old] + [bytes_used for stamp, bytes_used in self.samples if stamp <= end])


@dataclass
class Incumbent:
    ready: float
    subset: np.ndarray
    origin: str
    swaps: int


def unweighted_refinement(x, y, anchors, candidates, wx, wy, seed, random_cells, publish, alternatives=None):
    """Frozen exchange rule, with publication of training-complete checkpoints."""
    anchors = anchors.copy()
    distances = cdist(wx, x[anchors], metric="sqeuclidean").astype("float32")
    nearest = distances.argmin(axis=1)
    wrong = y[anchors[nearest]] != wy
    boundary_mass = np.bincount(nearest, weights=wrong, minlength=len(anchors))
    rank = (np.random.default_rng(seed).permutation(len(anchors)) if random_cells
            else np.argsort(-boundary_mass, kind="stable"))
    swaps = 0
    row = np.arange(len(wx))
    visit = rank if alternatives is not None else rank[:min(80, len(anchors))]
    for col in visit:
        if alternatives == 0:
            break
        choice = np.asarray(candidates[col][1:])
        if alternatives is not None:
            choice = choice[:alternatives]
            alternatives -= len(choice)
        if not len(choice):
            continue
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
            publish(anchors, "refinement", swaps)
        else:
            distances[:, col] = old
    return anchors, swaps


class BudgetExpired(Exception):
    pass


class TimedSPSA(SpFixedISKernel):
    def __init__(self, settings, witness, publish, deadline, initial_score):
        super().__init__(settings)
        self._logger.logger.setLevel(logging.CRITICAL)
        self.witness = witness
        self.publish = publish
        self.deadline = deadline
        self.published_score = initial_score
        self.calls = 0

    def flush(self):
        if self._best_value > self.published_score:
            self.publish(self._best_instances, "spsa", 0)
            self.published_score = self._best_value

    def eval_instance_set(self, candidate):
        self.flush()
        if perf_counter() >= self.deadline:
            raise BudgetExpired
        self.calls += 1
        if self.witness is None:
            return super().eval_instance_set(candidate)
        selected = self.get_selected_instances(candidate)
        self._wrapper.fit(self._input_x[selected], self._output_y[selected])
        x, y = self.witness
        return round(accuracy_score(y, self._wrapper.predict(x)), 4)


def run_spsa(x, y, wx, wy, method, seed, size, anchors, publish, deadline):
    matched = method == "spfixedis_witness"
    initial_score = -np.inf
    classifier = KNeighborsClassifier(n_neighbors=1, algorithm="brute", n_jobs=1)
    importance = np.zeros(len(x))
    if matched:
        importance[anchors] = .025
        classifier.fit(x[anchors], y[anchors])
        initial_score = round(accuracy_score(wy, classifier.predict(wx)), 4)
    kernel = TimedSPSA({
        "gain_type": "bb", "num_instances": size, "iter_max": 49, "stall_limit": 35,
        "num_grad_avg": 5, "num_gain_smoothing": 1, "stall_tolerance": 1e-8,
        "print_freq": 50, "random_state": seed, "instances_to_keep_indices": None,
        "is_debug": False, "display_rounding": 5,
    }, (wx, wy) if matched else None, publish, deadline, initial_score)
    kernel.set_inputs(x, y, classifier, accuracy_score)
    kernel.init_parameters(importance)
    limited = False
    try:
        kernel.run_kernel()
        kernel.flush()
    except BudgetExpired:
        limited = True
    return kernel.calls, limited or perf_counter() >= deadline


def execute(method, x, y, wx, wy, test, truth, size, seed):
    gc.collect()
    mem = MemoryTrace()
    timeline = []
    metadata = {"spsa_evaluations": 0, "time_limited": False, "fcnn_core": 0}
    baseline = rss_bytes()
    mem.thread.start()
    begin = perf_counter()

    def publish(subset, origin, swaps=0):
        stored = np.asarray(subset, dtype=np.int32).copy()
        if stored.shape != (size,) or len(np.unique(stored)) != size:
            raise ValueError(f"{method}: invalid capacity/duplicates")
        timeline.append(Incumbent(perf_counter() - begin, stored, origin, swaps))

    def make_anchors():
        return medoids(x, y, allocation, seed)

    class LazyMedoids:
        def __iter__(self):
            return iter(make_anchors()[0])

    try:
        allocation = quotas(y, size)
        rng = np.random.default_rng(seed)
        fallback = np.concatenate([rng.choice(g, q, replace=False) for g, q in allocation])
        publish(fallback, "stratified_fallback")
        if method in ("medoid", "c1", "random_cells", "spfixedis_witness"):
            anchors, candidates = make_anchors()
            publish(anchors, "medoid")
        if method in ("c1", "random_cells"):
            unweighted_refinement(x, y, anchors, candidates, wx, wy, seed, method == "random_cells", publish)
        elif method == "fcnn1":
            subset, metadata["fcnn_core"] = fcnn_budget(x, y, size, LazyMedoids())
            publish(subset, "fcnn1")
        elif method.startswith("spfixedis"):
            deadline = begin + SP_MAX_WALL
            metadata["spsa_evaluations"], metadata["time_limited"] = run_spsa(
                x, y, wx, wy, method, seed, size,
                anchors if method == "spfixedis_witness" else None, publish, deadline,
            )
    finally:
        mem.read()
        end = perf_counter()
        mem.done.set()
        mem.thread.join()
    rows, archives = [], {}
    cache = {}
    regimes = [(str(b), b) for b in WALL]
    regimes += [("capacity", SP_MAX_WALL if method.startswith("spfixedis") else end - begin)]
    for regime, limit in regimes:
        eligible = [candidate for candidate in timeline if candidate.ready <= limit]
        if not eligible:
            raise RuntimeError(f"{method}: unable to produce even the fallback by {limit}s")
        out = eligible[-1]
        # The endpoint is elapsed computation, bounded by the available wall time.
        elapsed = min(end - begin, limit)
        key = out.subset.tobytes()
        if key not in cache:
            learner = KNeighborsClassifier(n_neighbors=1, algorithm="brute", n_jobs=1)
            learner.fit(x[out.subset], y[out.subset])
            prediction = learner.predict(test)
            cache[key] = prediction
        prediction = cache[key]
        peak = mem.peak(baseline, begin + elapsed)
        rows.append({
            "method": method, "regime": regime, "capacity": size,
            "macro_f1": f1_score(truth, prediction, average="macro", labels=np.unique(truth), zero_division=0),
            "accuracy": accuracy_score(truth, prediction),
            "selection_s": elapsed, "actual_return_s": end - begin, "ready_s": out.ready,
            "origin": out.origin, "accepted_swaps": out.swaps,
            "rss_start_mb": baseline / 2**20, "rss_peak_mb": peak / 2**20,
            "rss_increase_mb": (peak - baseline) / 2**20, "memory_samples": len(mem.samples),
            "prototype_classes": len(np.unique(y[out.subset])), **metadata,
        })
        archives[f"{method}_{regime}_pred"] = prediction
        archives[f"{method}_{regime}_subset"] = out.subset
    return rows, archives


def benchmarks(output, splits, only=None, limit=None):
    output.mkdir(parents=True, exist_ok=True)
    warm = np.arange(72, dtype=float).reshape(12, 6)
    medoids(warm, np.repeat(np.array(["a", "b"]), 6), quotas(np.repeat(["a", "b"], 6), 4), 372)
    execute("c1", warm[:8], np.repeat(["a", "b"], 4), warm[8:], np.array(["a", "a", "b", "b"]),
            warm[8:], np.array(["a", "a", "b", "b"]), 4, 372)
    count = 0
    for name in DATASETS:
        if only and name not in only:
            continue
        x, y, test, truth, outer = prepared(name)
        test_key = hashlib.sha256(test.tobytes() + truth.tobytes()).hexdigest()
        for seed in SEEDS:
            with np.load(splits / f"{name}_{seed}.npz") as locked:
                a, w = locked["pool_ids"], locked["witness_ids"]
                assert str(locked["test_key"]) == test_key
            scaler = StandardScaler().fit(x[a])
            pool, witness, target = scaler.transform(x[a]), scaler.transform(x[w]), scaler.transform(test)
            py, wy = y[a], y[w]
            for ratio in RATIOS:
                ident = f"{name}_{seed}_{int(ratio * 100)}"
                log = output / f"{ident}.json"
                archive = output / f"{ident}.npz"
                if log.exists() and archive.exists():
                    continue
                capacity = max(2 * len(np.unique(py)), round(len(py) * ratio))
                order = np.random.default_rng(seed + 2209 + int(ratio * 100)).permutation(METHODS)
                rows, raw = [], {"truth": truth}
                for method in order:
                    record, pred = execute(str(method), pool, py, witness, wy, target, truth, capacity, seed)
                    for row in record:
                        row.update(dataset=name, seed=seed, ratio=ratio, pool=len(pool), witness=len(w),
                                   test=len(truth), outer=outer, role="development" if name in DEVELOPMENT else "benchmark")
                    rows.extend(record)
                    raw.update(pred)
                temp_archive = archive.with_suffix(".tmp.npz")
                np.savez_compressed(temp_archive, **raw)
                os.replace(temp_archive, archive)
                temp_log = log.with_suffix(".tmp")
                temp_log.write_text(json.dumps(rows, indent=2), encoding="utf-8")
                os.replace(temp_log, log)
                count += 1
                full = [row for row in rows if row["regime"] == "capacity"]
                print(ident, " ".join(f'{row["method"]}={row["macro_f1"]:.4f}/{row["selection_s"]:.3f}s'
                                      for row in full), flush=True)
                if limit and count >= limit:
                    return


def verify_frozen():
    verified = 0
    for name, seeds in (("wine", SEEDS), ("satimage", (372, 811)), ("drybean", (372, 811))):
        x, y, _, _, _ = prepared(name)
        a, w = group_split(x, .25, 372)
        scaler = StandardScaler().fit(x[a])
        pool, wx = scaler.transform(x[a]), scaler.transform(x[w])
        for seed in seeds:
            for ratio in RATIOS:
                size = round(len(a) * ratio)
                anchors, candidates = medoids(pool, y[a], quotas(y[a], size), seed)
                for random_cells in (False, True) if seed == 372 else (False,):
                    original, count = swap_with_witness(pool, y[a], anchors, candidates, wx, y[w], False, random_cells)
                    current, swaps = unweighted_refinement(
                        pool, y[a], anchors, candidates, wx, y[w], seed, random_cells, lambda *unused: None,
                    )
                    assert np.array_equal(original, current) and count == swaps
                    verified += 1
    print(f"Selected indices and swap counts match the frozen C1 code in {verified} checks.", flush=True)


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("directory", type=Path)
    arg.add_argument("--prepare", action="store_true")
    arg.add_argument("--verification", action="store_true")
    arg.add_argument("--only", nargs="+", choices=DATASETS)
    arg.add_argument("--limit", type=int)
    opt = arg.parse_args()
    opt.directory.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        if opt.prepare:
            print(f"Locked {len(prepare_run(opt.directory / 'splits'))} group splits.", flush=True)
        if opt.verification:
            verify_frozen()
        if not opt.prepare and not opt.verification:
            benchmarks(opt.directory / "runs", opt.directory / "splits", opt.only, opt.limit)
