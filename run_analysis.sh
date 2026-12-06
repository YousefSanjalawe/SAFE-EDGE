#!/bin/bash
# Re-run the offline analysis (no new inference): experiments, robustness, figures, tables.
set -e
cd "$(dirname "$0")/.."
LOG=results/analysis.log
echo "analysis start $(date)" > $LOG
python3 code/run_experiments.py >> $LOG 2>&1
echo "experiments finished $(date)" >> $LOG
python3 code/run_robustness.py >> $LOG 2>&1
echo "robustness finished $(date)" >> $LOG
python3 code/make_figures.py >> $LOG 2>&1 || true
python3 code/make_tables.py >> $LOG 2>&1 || true
echo "ALL DONE $(date)" >> $LOG
