#!/usr/bin/env bash
# Run this yourself AFTER run_all_mac.sh worked and you have read the code.
# It makes the first commit and creates the public repository sn77mrk/hpo-optuna-bench with the gh CLI.
set -euo pipefail
cd "$(dirname "$0")/.."
command -v gh >/dev/null 2>&1 || { echo "gh is not installed: brew install gh && gh auth login" >&2; exit 1; }
gh auth status >/dev/null 2>&1 || { echo "Run: gh auth login" >&2; exit 1; }
mkdir -p .github/workflows && cp ci/ci.yml .github/workflows/ci.yml
[ -d .git ] || git init -q -b main
git add .
git -c user.name="Sofiia Bondar" -c user.email="sophiya.bondar@gmail.com" commit -q -m "Hyperparameter optimisation benchmark with Optuna: samplers, pruning, multi-objective search

Random, Sobol, TPE and multivariate TPE samplers; median and Hyperband pruners compared at equal training-step budget;
NSGA-II multi-objective search (log loss vs model size) scored by hypervolume; fANOVA importances. Many seeded studies per
cell with bootstrap intervals, and a test split that tuning code never sees.

Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01WoKohZGjnRTr8S7PVXZYsJ"
gh repo create sn77mrk/hpo-optuna-bench --public --source=. --push \
  --description "Optuna hyperparameter optimisation benchmark: samplers, pruning, multi-objective search, fANOVA importances, with seeded repeats and honest statistics"
echo "Published: https://github.com/sn77mrk/hpo-optuna-bench"
