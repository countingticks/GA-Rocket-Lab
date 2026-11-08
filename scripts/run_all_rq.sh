#!/usr/bin/env bash
# Runs RQ1..RQ6 on LunarLander sequentially (each experiment uses all workers). Results: experiments_out/
cd "$(dirname "$0")/.."
WORKERS="${1:-14}"
for rq in rq1_baselines rq2_selection rq3_crossover rq4_mutation rq5_elitism rq6_generalization; do
  echo "=== $rq $(date)"
  uv run python -m ga_rocket_lab.cli experiment presets/$rq.json --workers "$WORKERS"
done
echo "=== all done $(date)"
