"""Produce paired analyses and check coverage of the frozen comparison."""

import argparse
from itertools import combinations
from pathlib import Path
import sys
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from run_margin import BUDGET, DATASETS, METHODS, REPEATS, ROOT, SEEDS, write_json


def jaccard(a, b):
    union = np.union1d(a, b)
    return len(np.intersect1d(a, b)) / len(union) if len(union) else 1.0


def read_trace(case_root):
    released = case_root.with_suffix('.arrays.json')
    if released.exists():
        stored = json.loads(released.read_text(encoding='utf-8'))
        return {k: np.asarray(v['values'], dtype=v['dtype']).reshape(v['shape']) for k, v in stored.items()}
    with np.load(case_root.with_suffix('.npz'), allow_pickle=False) as trace:
        return {k: trace[k] for k in trace.files}


def read_results(output):
    rows, timings, similarities = [], [], []
    for dataset in DATASETS:
        for seed in SEEDS:
            case_root = output / 'cases' / f'{dataset}_{seed}'
            case = json.loads(case_root.with_suffix('.json').read_text(encoding='utf-8'))
            rows.extend(case['metrics'])
            timings.extend(case['timings'])
            trace = read_trace(case_root)
            for left, right in combinations(METHODS, 2):
                ranks = [trace[f'{method}_rank'] for method in (left, right)]
                similarities.append({'dataset': dataset, 'seed': seed, 'left': left, 'right': right,
                    'rank_spearman': spearmanr(*(np.argsort(rank) for rank in ranks)).statistic if len(ranks[0]) > 1 else np.nan,
                    'top80_jaccard': jaccard(*(rank[:80] for rank in ranks)),
                    'visited_jaccard': jaccard(*(trace[f'{method}_visited'] for method in (left, right))),
                    'subset_jaccard': jaccard(*(trace[f'{method}_subset'] for method in (left, right)))})
    keys = ['dataset', 'seed', 'method']
    frame, repetitions = pd.DataFrame(rows).set_index(keys), pd.DataFrame(timings)
    assert len(frame) == len(DATASETS) * len(SEEDS) * len(METHODS) and frame.index.is_unique
    assert frame.budget.eq(BUDGET).all() and repetitions.groupby(keys).size().eq(REPEATS).all()
    assert repetitions.groupby(['dataset', 'seed', 'repeat']).order_in_repeat.nunique().eq(len(METHODS)).all()
    times = repetitions.drop(columns=['repeat', 'order_in_repeat']).groupby(keys).median()
    frame = frame.join(times, validate='one_to_one').reset_index()
    assert frame.selection_s.notna().all()
    return frame, repetitions, pd.DataFrame(similarities)


def paired_results(table):
    rng = np.random.default_rng(7724)
    rows = []
    for dataset in DATASETS:
        case = table[table.dataset == dataset]
        values = {field: case.pivot(index='seed', columns='method', values=field).loc[list(SEEDS)]
                  for field in ('macro_f1', 'accuracy', 'selection_s')}
        indices = rng.integers(len(SEEDS), size=(20_000, len(SEEDS)))
        for left, right in combinations(METHODS, 2):
            deltas = {field: 100 * (values[field][left] - values[field][right]).to_numpy()
                      for field in ('macro_f1', 'accuracy')}
            f1 = deltas['macro_f1']
            ratio = values['selection_s'][right] / values['selection_s'][left]
            row = {'dataset': dataset, 'left': left, 'right': right,
                   'right_over_left_selection_time': ratio.median(),
                   'right_over_left_time_min': ratio.min(), 'right_over_left_time_max': ratio.max(),
                   'wins': int((f1 > 1e-10).sum()), 'ties': int((abs(f1) <= 1e-10).sum()),
                   'losses': int((f1 < -1e-10).sum()),
                   'above_practical_band': int((f1 > .50).sum()), 'in_practical_band': int((abs(f1) <= .50).sum()),
                   'below_practical_band': int((f1 < -.50).sum())}
            for field, delta in deltas.items():
                low, high = np.quantile(delta[indices].mean(axis=1), [.025, .975])
                row.update({f'{field}_mean_pp': delta.mean(), f'{field}_median_pp': np.median(delta),
                            f'{field}_low_pp': low, f'{field}_high_pp': high})
            rows.append(row)
    return pd.DataFrame(rows)


def decision(pairs):
    primary = pairs.loc[(pairs.left == 'c1') & (pairs.right == 'margin')].set_index('dataset')
    early = primary.loc[['optdigits', 'spambase']]
    confirm = primary.loc[['har', 'htru2']]
    count_support = ((confirm.macro_f1_mean_pp > .50) & (confirm.macro_f1_low_pp > 0)
                     & (confirm.right_over_left_selection_time > .80)).all()
    margin_support = ((confirm.macro_f1_mean_pp < -.50) & (confirm.macro_f1_high_pp < 0)
                      & (confirm.right_over_left_selection_time <= .80)).all()
    early_margin = ((early.macro_f1_mean_pp < -.50) & (early.macro_f1_high_pp < 0)).any()
    early_count = ((early.macro_f1_mean_pp > .50) & (early.macro_f1_low_pp > 0)).any()
    grade = 'A' if count_support and not early_margin else 'C' if margin_support and not early_count else 'B'
    close = primary.loc[(primary.macro_f1_low_pp >= -.50) & (primary.macro_f1_high_pp <= .50)].index.tolist()
    return {'grade': grade, 'primary_practical_closeness_supported': close,
            'both_confirmation_meet_A_precision_and_cost': bool(count_support),
            'both_confirmation_meet_C_precision_and_cost': bool(margin_support),
            'early_panel_has_clear_margin_advantage': bool(early_margin),
            'early_panel_has_clear_count_advantage': bool(early_count)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT / 'results')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT.parent))
    from reproduce import verify_release
    verify_release()
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=False)
    frame, timings, similarities = read_results(args.source.resolve())
    frame.to_csv(output / 'per_seed.csv', index=False)
    timings.to_csv(output / 'timing_repetitions.csv', index=False)
    similarities.to_csv(output / 'similarity_per_seed.csv', index=False)
    similarities.groupby(['dataset', 'left', 'right']).mean(numeric_only=True).drop(columns='seed').to_csv(output / 'similarity_by_dataset.csv')
    keys = ['macro_f1', 'accuracy', 'accepted_per_100', 'accepted_visit_fraction', 'active_slots']
    costs = ['selection_s', 'initialize_s', 'ranking_s', 'search_s']
    groups = frame.groupby(['dataset', 'method'])
    groups[keys].mean().join(groups[costs].median()).to_csv(output / 'by_dataset.csv')
    pairs = paired_results(frame)
    pairs.to_csv(output / 'paired.csv', index=False)
    write_json(output / 'decision.json', decision(pairs))
