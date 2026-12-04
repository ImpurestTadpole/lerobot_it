#!/usr/bin/env bash
# Lift sweep with the final config, then template yields at the recorded lift (3 mm) and at the
# sweep's best lift. Measures only (--no-export).
set -eo pipefail
unset PYTHONPATH
cd "$(dirname "$(readlink -f "$0")")/.."
uv run python -u scripts/lift_sweep.py 0.59 0 25 35 40 45 50 55 60 75 100 > data/lift_sweep_final.log 2>&1
best=$(grep '^best:' data/lift_sweep_final.log | sed -E 's/best: lift ([0-9.]+) mm.*/\1/')
echo "best lift $best mm" >> data/lift_sweep_final.log
uv run python -u scripts/run_ob15_templates.py 40 --no-export > data/templates_lift3.log 2>&1
uv run python -u scripts/run_ob15_templates.py 40 --no-export --lift-mm "$best" > data/templates_liftbest.log 2>&1
