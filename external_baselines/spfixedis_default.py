"""Run the author-default SpFixedIS on the same frozen candidate pools."""

import argparse
import json
import logging
from pathlib import Path
import sys

from benchmark import (E2, SEEDS, ROOT, KNeighborsClassifier, accuracy_score, f1_score,
                       np, pd, perf_counter, prepare, recall_score, restore_arrays,
                       threadpool_limits)

sys.path.insert(0, str(ROOT / "data" / "spfixedis"))
from SpFixedIS import SpFixedIS


def run_case(dataset, seed):
    x, y, _, _, test, truth = prepare(dataset, seed)
    capacity = max(2 * len(np.unique(y)), round(.1 * len(x)))
    classifier = KNeighborsClassifier(n_neighbors=1, algorithm="brute", n_jobs=1)
    start = perf_counter()
    result = SpFixedIS(x, y, wrapper=classifier, scoring=accuracy_score).run(
        num_instances=capacity, random_state=seed).results
    seconds = perf_counter() - start
    bank = np.asarray(result["instances"], dtype=int)
    trace = np.asarray(result["iter_results"]["values"])
    assert len(bank) == len(np.unique(bank)) == capacity
    assert trace.shape == (101,) and np.isfinite(trace).all()
    pred = classifier.fit(x[bank], y[bank]).predict(test)
    recalls = recall_score(truth, pred, average=None, zero_division=0)
    return dict(dataset=dataset, seed=seed, method="spfixedis_default", capacity=capacity,
                macro_f1=f1_score(truth, pred, average="macro"),
                accuracy=accuracy_score(truth, pred), selection_s=seconds,
                evaluations=None, recalls=json.dumps(dict(zip(map(int, np.unique(truth)), recalls))),
                indices=json.dumps(bank.tolist()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    restore_arrays(ROOT)
    logging.disable(logging.CRITICAL)
    with threadpool_limits(limits=1):
        for dataset in E2:
            for seed in SEEDS:
                path = args.out / f"spfixedis_{dataset}_{seed}.json"
                if not path.exists():
                    record = run_case(dataset, seed)
                    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf8")
                print(dataset, seed, flush=True)
    frame = pd.DataFrame([json.loads((args.out / f"spfixedis_{d}_{s}.json").read_text())
                          for d in E2 for s in SEEDS])
    frame.to_csv(args.out / "spfixedis.csv", index=False, lineterminator="\n")


if __name__ == "__main__":
    main()
