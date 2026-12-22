"""Run the frozen 512-evaluation comparison and save traces and timing repetitions."""

import argparse
import json
import os
import platform
from datetime import datetime
from pathlib import Path
import sys
from time import perf_counter

for variable in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[variable] = '1'
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.spatial.distance import cdist
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_info, threadpool_limits

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
HISTORY = PROJECT / 'C1_PAA_Final_Validation'
sys.path.insert(0, str(HISTORY))
from budget_and_mechanism import (OLD_RESULTS, DATASETS, E1, RANK_METHODS, SEEDS,
                                  fixed_search, initial_clusters, initial_statistics,
                                  quotas, read_case, stable_descending)

BUDGET = 512
EPSILON = 1e-12
REPEATS = 3
METHODS = (*RANK_METHODS, 'margin')
ORDER_SEED = 36109
OLD_CSV = HISTORY / 'results/fixed_per_seed.csv'



def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def margin_scores(cache, prototype_labels):
    """Score prototype slots using initial geometry and prototype labels only."""
    owner = cache.argmin(axis=1)
    owner_labels = prototype_labels[owner]
    nearest_squared = cache[np.arange(len(cache)), owner]
    enemy_squared = np.full(len(cache), np.inf, dtype=np.float32)
    for label in np.unique(owner_labels):
        rows = np.flatnonzero(owner_labels == label)
        columns = np.flatnonzero(prototype_labels != label)
        if len(columns):
            for first in range(0, len(rows), 256):
                block = rows[first:first + 256]
                enemy_squared[block] = cache[np.ix_(block, columns)].min(axis=1)
    has_enemy = np.isfinite(enemy_squared)
    near = np.sqrt(nearest_squared[has_enemy].astype(np.float64))
    enemy = np.sqrt(enemy_squared[has_enemy].astype(np.float64))
    margin = (enemy - near) / (enemy + near + EPSILON)
    return np.bincount(owner[has_enemy], weights=1 - margin, minlength=len(prototype_labels))


def priority(method, cache, prototype_labels, wy, sizes, seed):
    if method == 'margin':
        scores = margin_scores(cache, prototype_labels)
    elif method in ('c1', 'error_rate'):
        counts, errors = initial_statistics(cache, prototype_labels, wy)
        scores = errors if method == 'c1' else np.divide(errors, counts, out=np.zeros(len(counts)), where=counts > 0)
    elif method == 'witness_count':
        scores = np.bincount(cache.argmin(axis=1), minlength=len(prototype_labels))
    elif method == 'cluster_size':
        scores = sizes
    else:
        return np.random.default_rng(seed).permutation(len(prototype_labels)), None
    return stable_descending(scores), scores


def checked_cache(wx, initial_features):
    cache = cdist(wx, initial_features, metric='sqeuclidean').astype(np.float32)
    if not np.isfinite(cache).all() or cache.min(initial=0) < 0:
        raise ValueError('Nonfinite or negative initial distance')
    return cache


def measure(x, y, wx, wy, size, seed, method, budget):
    start = perf_counter()
    initial, lists, sizes = initial_clusters(x, y, quotas(y, size), seed)
    cache = checked_cache(wx, x[initial])
    prototype_labels = y[initial]
    initialized = perf_counter()
    rank, scores = priority(method, cache, prototype_labels, wy, sizes, seed)
    ordered = perf_counter()
    subset, swaps, visited, final_error = fixed_search(x, y, wx, wy, initial, lists, cache, rank, budget)
    finished = perf_counter()
    timing = {'selection_s': finished - start, 'initialize_s': initialized - start,
              'ranking_s': ordered - initialized, 'search_s': finished - ordered}
    lengths = np.asarray([len(items) for items in lists], dtype=int)
    candidates = np.full((len(lists), lengths.max()), -1, dtype=int)
    for slot, items in enumerate(lists):
        candidates[slot, :lengths[slot]] = items
    visited = np.asarray(visited, dtype=int)
    available = lengths[visited] - 1
    starts = np.r_[0, available.cumsum()[:-1]]
    evaluated = np.minimum(available, budget - starts)
    assert evaluated.min() >= 1 and evaluated.sum() == budget
    changed = np.flatnonzero(initial != subset)
    assert np.isin(changed, visited).all() and len(changed) == swaps
    assert len(np.unique(visited)) == len(visited) and len(np.unique(subset)) == size
    assert np.array_equal(y[subset], prototype_labels)
    arrays = {'rank': rank, 'visited': visited, 'evaluations_per_visit': evaluated,
              'subset': subset, 'changed_slots': changed}
    if scores is not None:
        arrays['scores'] = scores
    counters = {'swaps': swaps, 'active_slots': len(visited), 'final_witness_errors': final_error}
    return initial, candidates, arrays, counters, timing


def check_edges_and_warm_up():
    cache = np.asarray([[0, 0, 1], [1, 9, 4], [4, 0, 1]], dtype=np.float32)
    scores = margin_scores(cache, np.array(['A', 'B', 'A']))
    np.testing.assert_allclose(scores, [2 - 2 / (4 + EPSILON), 1 - 1 / (1 + EPSILON), 0], atol=1e-15)
    np.testing.assert_array_equal(stable_descending(margin_scores(cache, np.array(['A'] * 3))), np.arange(3))
    np.testing.assert_array_equal(margin_scores(cache[:0], np.array(['A', 'B', 'A'])), np.zeros(3))
    rng = np.random.default_rng(73)
    x = rng.normal(size=(36, 4))
    y = np.repeat(np.arange(3), 12)
    wx, wy = x[1::3], y[1::3]
    for method in METHODS:
        measure(x, y, wx, wy, 6, 372, method, 4)


def case(dataset, seed, historical, output):
    training, labels, test, truth, pool, witness = read_case(dataset, seed, OLD_RESULTS)
    start = perf_counter()
    scaler = StandardScaler().fit(training[pool])
    x, wx, test = (scaler.transform(partition) for partition in (training[pool], training[witness], test))
    y, wy = labels[pool], labels[witness]
    preprocess = perf_counter() - start
    classes = np.unique(y)
    size = max(2 * len(classes), round(.10 * len(x)))
    schedule = np.random.default_rng(np.random.SeedSequence([ORDER_SEED, DATASETS.index(dataset), seed]))
    arrays = {'truth': truth, 'pool_rows': pool, 'witness_rows': witness}
    timing_rows, metrics, saved = [], [], {}
    previous_panel = 'e1' if dataset in E1 else 'e2'
    with np.load(OLD_RESULTS / previous_panel / f'{dataset}_{seed}.npz') as prior:
        expected_initial = prior['initial']
        expected_ranks = {method: prior[f'{method}_rank'] for method in RANK_METHODS}
    for repeat in range(1, REPEATS + 1):
        for order_index, method in enumerate(schedule.permutation(METHODS), start=1):
            initial, candidates, keys, counters, timing = measure(x, y, wx, wy, size, seed, method, BUDGET)
            np.testing.assert_array_equal(initial, expected_initial)
            if method in expected_ranks:
                np.testing.assert_array_equal(keys['rank'], expected_ranks[method])
            if 'candidate_lists' not in arrays:
                arrays.update(initial=initial, candidate_lists=candidates)
                initial_errors = int(np.count_nonzero(y[initial][checked_cache(wx, x[initial]).argmin(axis=1)] != wy))
            assert counters['final_witness_errors'] <= initial_errors
            np.testing.assert_array_equal(candidates, arrays['candidate_lists'])
            timing_rows.append({'dataset': dataset, 'seed': seed, 'method': method, 'repeat': repeat,
                                'order_in_repeat': order_index, **timing})
            if method in saved:
                for key, value in keys.items():
                    np.testing.assert_array_equal(value, saved[method][key])
                continue
            saved[method] = keys
            model = KNeighborsClassifier(n_neighbors=1, algorithm='brute', n_jobs=1)
            pred = model.fit(x[keys['subset']], y[keys['subset']]).predict(test)
            f1 = f1_score(truth, pred, labels=np.unique(truth), average='macro', zero_division=0)
            accuracy = accuracy_score(truth, pred)
            if method in RANK_METHODS:
                prior = historical.loc[(dataset, seed, method)]
                for key, value in {'macro_f1': f1, 'accuracy': accuracy}.items():
                    np.testing.assert_allclose(value, prior[key], rtol=0, atol=1e-12)
                for key, value in counters.items():
                    assert value == prior[key], (dataset, seed, method, key, value, prior[key])
                assert size == prior.selected and initial_errors == prior.initial_witness_errors
                f1, accuracy = float(prior.macro_f1), float(prior.accuracy)
            metrics.append({'dataset': dataset, 'seed': seed, 'method': method,
                            'pool_size': len(x), 'witness_size': len(wx), 'test_size': len(test),
                            'prototype_count': size, 'budget': BUDGET, 'initial_witness_errors': initial_errors,
                            'macro_f1': f1, 'accuracy': accuracy, **counters,
                            'accepted_per_100': 100 * counters['swaps'] / BUDGET,
                            'accepted_visit_fraction': counters['swaps'] / counters['active_slots'],
                            'common_preprocessing_s': preprocess,
                            'metric_source': 'previous_512_verified' if method in RANK_METHODS else 'new'})
            for key, value in {**keys, 'prediction': pred}.items():
                arrays[f'{method}_{key}'] = value
    stem = f'{dataset}_{seed}'
    np.savez_compressed(output / f'{stem}.npz', **arrays)
    write_json(output / f'{stem}.json', {'metrics': metrics, 'timings': timing_rows})


def run(out):
    sys.path.insert(0, str(PROJECT))
    from reproduce import verify_release, verify_data
    from restore_arrays import restore_arrays

    verify_release()
    verify_data(DATASETS)
    cases = out / 'cases'
    out.mkdir(parents=True, exist_ok=False)
    cases.mkdir()
    restore_arrays(PROJECT)
    history = pd.read_csv(OLD_CSV)
    history = history.loc[(history.budget == BUDGET) & history.feasible].set_index(['dataset', 'seed', 'method'])
    assert history.index.is_unique and len(history) == 100
    expected = pd.read_csv(ROOT / 'results/per_seed.csv').set_index(['dataset', 'seed', 'method'])
    with threadpool_limits(limits=1):
        threads = threadpool_info()
        for thread in threads:
            assert thread['num_threads'] == 1
            thread.pop('filepath', None)
        write_json(out / 'environment.json', {'started_at': datetime.now().astimezone().isoformat(),
            'os': platform.platform(), 'cpu': os.environ.get('PROCESSOR_IDENTIFIER', platform.processor()),
            'python': sys.version, 'numpy': np.__version__, 'scipy': scipy.__version__, 'pandas': pd.__version__,
            'scikit_learn': sklearn.__version__, 'threads': threads, 'repeats': REPEATS, 'order_seed': ORDER_SEED})
        check_edges_and_warm_up()
        for dataset in DATASETS:
            for seed in SEEDS:
                case(dataset, seed, history, cases)
                record = json.loads((cases / f'{dataset}_{seed}.json').read_text(encoding='utf-8'))
                for measured in record['metrics']:
                    published = expected.loc[(dataset, seed, measured['method'])]
                    for metric in ('macro_f1', 'accuracy', 'swaps', 'active_slots', 'final_witness_errors'):
                        np.testing.assert_allclose(measured[metric], published[metric], rtol=0, atol=1e-12)
                print(f'{dataset} {seed} complete', flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    run(cli.parse_args().out.resolve())
