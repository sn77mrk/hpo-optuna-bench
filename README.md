# hpo-optuna-bench

A hyperparameter-optimisation benchmark built on [Optuna](https://optuna.org). It tunes a gradient-boosting classifier
(scikit-learn `HistGradientBoostingClassifier`, six hyperparameters) on three small classification tasks and asks four questions,
each answered with many seeded repeats and bootstrap intervals instead of one lucky run:

| | Question | Method |
|---|---|---|
| B1 | Does a smarter sampler beat random search at the same number of trials? | random, Sobol quasi-random, TPE, multivariate TPE |
| B2 | Does pruning help at the same *compute* budget? | TPE without pruning vs median pruner vs Hyperband, equal budget of training steps |
| B3 | What does accuracy cost in model size? | multi-objective (log loss, leaves), random vs TPE vs NSGA-II, scored by hypervolume |
| B4 | Which hyperparameters mattered? | fANOVA importances from a TPE study per task |

## How it is set up

- **Trial = a short training run in steps.** A trial trains up to 160 boosting iterations in 8 steps of 20 (`warm_start`) and reports the validation log loss after each step, which is what makes pruning possible and gives a real, measurable cost per trial.
- **Tuning never sees the test split.** Tasks return a `TrainView` (train rows only) to the tuner; the objective makes its own inner 75/25 split. After a study, the best configuration is refit on the full training split and scored once on the test split. The gap between best validation loss and test loss shows how optimistic "best of N trials" is.
- **Equal budgets.** B1 compares at equal number of trials; B2 compares at equal number of training steps (a pruned trial only spends the steps it ran), so pruned studies start more trials.
- **Statistics.** Each cell is several independent studies (different seeds). Results are reported as mean with a bootstrap 95% interval; sampler comparisons add the bootstrap interval of the difference to random search and a Mann-Whitney p-value. With a handful of studies the intervals are wide, and the report says so.
- **Multi-objective.** The two objectives are validation log loss and an upper bound on the number of leaves in the ensemble (deterministic, unlike wall-clock latency). Pruning is not defined for multi-objective studies in Optuna, so B3 does not prune.
- **Tasks.** `breast_cancer` (real data), `synthetic_mid` (moderate noise), `synthetic_noisy` (few rows, many useless features, 20% label noise, 3 classes: easy to overfit).

## Run it

```bash
bash run_all_mac.sh            # venv, install, tests, full benchmark (roughly 3-10 minutes, depends on cores)
bash run_all_mac.sh --quick    # about a minute
python scripts/run_benchmark.py --jobs 4 --seeds 10 --trials 40     # your own settings
```

Open `results/REPORT.md` (figures are PNG files next to it; every trial is in `results/all_trials.csv`).
The report is written by your own run; this README deliberately contains no result numbers.

## Layout

```
hpobench/   tasks.py      tasks and the train/test separation
            objective.py  search space, stepwise objective, test evaluation
            study.py      samplers, pruners, step-budget stopping, trial tables
            analysis.py   best-so-far curves, bootstrap, Mann-Whitney, Pareto front, hypervolume
scripts/    run_benchmark.py  the four experiments and the report;  publish_to_github.sh
tests/      23 tests
ci/ci.yml   copy to .github/workflows/ (publish_to_github.sh does it)
```

## Tests worth reading

- `test_objective.py`: the tuner is built from a train-only view; suggested parameters stay inside the search space; the same seed gives an identical study and different seeds do not; the median pruner really stops trials early and saves steps; the step budget stops a study exactly; the Pareto front computed here equals Optuna's `best_trials`.
- `test_analysis.py`: best-so-far ignores pruned trials, hypervolume and Pareto mask against hand-computed examples, bootstrap intervals shrink with more data, the comparison detects a real difference and not a null one.
- `test_samplers_on_known_function.py`: on a five-dimensional bowl function TPE beats random search on average over fixed seeds.

## Honest limits

- Three small tabular tasks and one model family. Conclusions about samplers and pruners from here do not carry over automatically to deep networks or to large search spaces.
- Six hyperparameters and 30 trials per study by default: this is the regime where random search is hard to beat. TPE needs about 10 startup trials, so it equals random search for the first 10.
- Few seeds per cell by default; the intervals are reported for a reason. Increase `--seeds` for tighter ones.
- Validation loss comes from one inner split, so it is noisy; that noise is part of why best-of-N validation scores look optimistic on the test split.
- The leaves upper bound is a proxy for model size, not measured inference time.
- fANOVA importances come from a single study per task and depend on which regions that study explored.
- Optuna is pinned to the version the tests were written against (samplers change between releases).
