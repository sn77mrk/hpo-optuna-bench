#!/usr/bin/env bash
# One command: finds Python 3.10+, makes a venv, installs requirements, runs the tests,
# runs the benchmark (several hundred Optuna studies, parallel over your cores) and writes results/REPORT.md with figures.
# The full run takes roughly 3-10 minutes depending on the number of cores; --quick takes about a minute.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONFAULTHANDLER=1

MIN_MINOR=10
PY=""
for c in python3.13 python3.12 python3.11 python3.10 python3 /opt/homebrew/bin/python3.13 /opt/homebrew/bin/python3.12 \
         /opt/homebrew/bin/python3.11 /opt/homebrew/bin/python3 /usr/local/bin/python3 "$HOME"/.pyenv/versions/*/bin/python3; do
  if command -v "$c" >/dev/null 2>&1 && "$c" -c "import sys; sys.exit(0 if sys.version_info >= (3, $MIN_MINOR) else 1)"; then
    PY="$c"; break
  fi
done
[ -n "$PY" ] || { echo "Python 3.$MIN_MINOR or newer was not found (brew install python@3.12)." >&2; exit 1; }
echo "Using $($PY --version) from $(command -v $PY)"

[ -d .venv ] || "$PY" -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --quiet --upgrade pip
python -m pip install --quiet -r requirements.txt

echo "== tests =="
python -m pytest -q
if [ "${1:-}" = "--quick" ]; then
  python scripts/run_benchmark.py --quick --out results/_scratch
  echo "Quick run done: results/_scratch/REPORT.md"
else
  python scripts/run_benchmark.py
  echo; echo "Done. Open results/REPORT.md (figures are PNG files next to it)."
fi
