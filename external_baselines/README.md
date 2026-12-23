# External selectors on HAR and HTRU2

The comparison uses the five frozen seeds, the same pool-fitted scaling, the same outer tests and the same total prototype capacity. The final classifier is Euclidean 1-NN. The methods keep their own computational budgets.

| Selector | Candidate rows | Labels used for selection | Capacity rule |
| --- | --- | --- | --- |
| Error Count at 512 evaluations | P | P and W | Common proportional quotas |
| CRS with fixed quotas | P | P | Common proportional quotas |
| Genetic search with witness fitness | P | P and W | Common proportional quotas |
| Author-default SpFixedIS | P | P | Common total capacity |

CRS uses greedy reverse-neighborhood coverage from [Hlaváč et al. (2025)](https://doi.org/10.1016/j.is.2025.102564). For these Euclidean datasets, we build exact within-class 10-nearest-neighbor graphs, keep all edges, add self-coverage and select up to the quota. Original pool order resolves equal gains, including when the graph is already fully covered.

The genetic search follows the one-point, fixed-mutation variant of [Ayala-Ramirez et al. (2026)](https://doi.org/10.3390/a19030188) with proportional class quotas. It uses witness accuracy for fitness and reserves the outer test for evaluation. The population contains 20 individuals. It runs 20 generations with size-three tournaments, single-point crossover probability 0.8, per-index mutation probability 0.1 and one copied elite per generation. It repairs duplicated indices by drawing valid indices from the same class. The initial population and 19 new individuals per generation give 400 fitness evaluations.

The SpFixedIS run uses the included author implementation and its default 101-loop optimization. We supply the capacity, the seed, a brute-force Euclidean 1-NN estimator and accuracy scoring on the complement of each selected subset, following the existing seven-dataset comparison.

## Recompute Table 19 from released results

From the repository root, use the Python environment from the top-level README.

    python external_baselines/benchmark.py --summarize external_baselines/results/all_per_seed.csv --out runs/external-summary

The summary gives mean macro F1 and accuracy, median selection time, mean paired effects, fixed-test seed intervals and wins, ties and losses for Error Count against each comparator. There are five paired seeds per contrast. The intervals use all 3,125 ordered resamples of those five seeds. The recall file averages class recalls across seeds. The JSON index arrays in the per-seed file refer to the local candidate pool order.

## Rerun the selectors

    python fetch_data.py har htru2
    python external_baselines/benchmark.py --out runs/external-new
    python external_baselines/spfixedis_default.py --out runs/external-new
    python external_baselines/combine.py runs/external-new

The first benchmark checks Error Count against the archived 512-evaluation scores. The SpFixedIS script records each completed case and can resume in the same output directory. Run the two commands sequentially for timing. The timing starts after shared preprocessing and stops before outer prediction, includes method-specific setup and uses a single measurement per seed. The GA, CRS and Error Count run in seeded order within each case. SpFixedIS runs as a separate batch.
