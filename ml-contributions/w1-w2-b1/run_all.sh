#!/usr/bin/env bash
# Full reproduction: tests, quick experiment, full experiment.
set -e
cd "$(dirname "$0")"
python -m pytest -q
python experiments/run_smoke.py --quick
python experiments/run_smoke.py
