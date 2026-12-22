"""Sensitivity checks on saved C1 predictions. No selection or fitting is performed."""

import argparse
import csv
import io
import json
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from threadpoolctl import threadpool_limits


ARCHIVE = Path(__file__).resolve().parent.parent / 'C1_Decisive_Validation'
SEEDS = (372, 811, 1093, 1729, 2617)
METHODS = ('c1', 'witness_count', 'cluster_size', 'random', 'error_rate', 'psc_10')
DRAWS = 10_000


def har_labels_and_groups():
    def load(archive):
        paths = [next(name for name in archive.namelist() if name.endswith(suffix))
                 for suffix in ('test/y_test.txt', 'test/subject_test.txt')]
        return tuple(np.loadtxt(archive.open(path), dtype=int) for path in paths)

    with ZipFile(ARCHIVE / 'data/har.zip') as archive:
        inner = next((name for name in archive.namelist() if name.lower().endswith('.zip')), None)
        if inner:
            with ZipFile(io.BytesIO(archive.read(inner))) as unpacked:
                return load(unpacked)
        return load(archive)


def htru_labels_and_groups():
    with ZipFile(ARCHIVE / 'data/htru2.zip') as archive:
        member = next(name for name in archive.namelist() if name.lower().endswith('htru_2.csv'))
        rows = np.loadtxt(archive.read(member).splitlines(), delimiter=',')
    with np.load(ARCHIVE / f'results/splits/htru2_{SEEDS[0]}.npz') as split:
        test_ids = split['test_ids']
    for seed in SEEDS[1:]:
        with np.load(ARCHIVE / f'results/splits/htru2_{seed}.npz') as split:
            np.testing.assert_array_equal(split['test_ids'], test_ids)
    test = rows[test_ids]
    return test[:, -1].astype(int), np.unique(test[:, :-1], axis=0, return_inverse=True)[1]


def score_difference(confusions):
    true_positives = np.diagonal(confusions, axis1=-2, axis2=-1)
    totals = confusions.sum(axis=-1) + confusions.sum(axis=-2)
    f1_by_class = np.divide(2 * true_positives, totals, out=np.zeros_like(true_positives), where=totals > 0)
    f1_by_method_seed = f1_by_class.mean(axis=-1)
    return 100 * (f1_by_method_seed[..., :1, :] - f1_by_method_seed[..., 1:, :])


def confirmation(name, labels, groups, order_results):
    group_count = len(np.unique(groups))
    _, group_index = np.unique(groups, return_inverse=True)
    classes, label_index = np.unique(labels, return_inverse=True)
    class_count = len(classes)
    matrices = np.zeros((group_count, len(METHODS), len(SEEDS), class_count, class_count))
    for seed_index, seed in enumerate(SEEDS):
        with np.load(order_results / f'e2/{name}_{seed}.npz') as record:
            np.testing.assert_array_equal(record['truth'].astype(int), labels)
            for method_index, method in enumerate(METHODS):
                predictions = record[f'{method}_pred'].astype(int)
                assert np.isin(predictions, classes).all()
                prediction_index = np.searchsorted(classes, predictions)
                np.add.at(matrices[:, method_index, seed_index], (group_index, label_index, prediction_index), 1)

    total = matrices.sum(axis=0)
    point = score_difference(total).mean(axis=-1)
    cluster_draws = np.random.default_rng(61957)
    seed_draws = np.random.default_rng(61958)
    results = {'test_groups': [], 'test_groups_and_seeds': []}
    for _ in range(DRAWS // 200):
        weights = cluster_draws.multinomial(group_count, np.full(group_count, 1 / group_count), size=200)
        confusions = (weights @ matrices.reshape(group_count, -1)).reshape((-1,) + total.shape)
        deltas = score_difference(confusions)
        seed_weights = seed_draws.multinomial(len(SEEDS), np.full(len(SEEDS), 1 / len(SEEDS)), size=200)
        results['test_groups'].append(deltas.mean(axis=-1))
        results['test_groups_and_seeds'].append((deltas * seed_weights[:, None, :]).sum(axis=-1) / len(SEEDS))
    intervals = {name: np.quantile(np.concatenate(draws), [.025, .975], axis=0)
                 for name, draws in results.items()}
    effects = {}
    for index, control in enumerate(METHODS[1:]):
        effect = {'mean_pp': float(point[index])}
        for resampling, interval in intervals.items():
            effect[f'{resampling}_percentile_95_pp'] = interval[:, index].tolist()
        if name == 'har':
            leave_one_out = score_difference(total - matrices).mean(axis=-1)[:, index]
            effect['leave_one_subject_out_range_pp'] = [float(leave_one_out.min()), float(leave_one_out.max())]
        effects[control] = effect
    return {'outer_test_rows': len(labels), 'outer_test_groups': group_count, 'effects': effects}


def exploratory():
    by_control = defaultdict(lambda: defaultdict(list))
    with (ARCHIVE / 'results/paired_cases.csv').open(encoding='utf-8', newline='') as stream:
        for row in csv.DictReader(stream):
            if row['experiment'] == 'e1':
                by_control[row['comparison']][row['dataset']].append(100 * float(row['delta_macro_f1']))
    results = {}
    for control, datasets in by_control.items():
        assert len(datasets) == 7 and all(len(cases) == len(SEEDS) for cases in datasets.values())
        means = {dataset: float(np.mean(cases)) for dataset, cases in datasets.items()}
        results[control] = {dataset: float(np.mean([mean for name, mean in means.items() if name != dataset]))
                            for dataset in means}
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--orders', type=Path, required=True, help='Output of reproduce.py orders')
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        print(json.dumps({'draws': DRAWS, 'exploratory_leave_one_dataset_out_pp': exploratory(),
                          'har': confirmation('har', *har_labels_and_groups(), args.orders),
                          'htru2': confirmation('htru2', *htru_labels_and_groups(), args.orders)}, indent=2))
