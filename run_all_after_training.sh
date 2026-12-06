#!/bin/bash
# Full post-training pipeline: tier logging (clean + shifts), experiments, robustness, figures, tables.
set -e
cd "$(dirname "$0")/.."
LOG=results/pipeline.log
echo "waiting for training to finish $(date)" >> $LOG
until [ -f results/detector/yolov8n_smoke_stage2/train_meta.json ]; do sleep 60; done
echo "training finished $(date)" >> $LOG
python3 code/run_inference.py --condition clean >> $LOG 2>&1
for c in fog lowlight blur jpeg occlusion shake; do
  python3 code/run_inference.py --condition $c >> $LOG 2>&1
done
echo "inference finished $(date)" >> $LOG
python3 code/run_experiments.py >> $LOG 2>&1
echo "experiments finished $(date)" >> $LOG
python3 code/run_robustness.py >> $LOG 2>&1
echo "robustness finished $(date)" >> $LOG
python3 code/make_figures.py >> $LOG 2>&1 || true
python3 code/make_tables.py >> $LOG 2>&1 || true
echo "ALL DONE $(date)" >> $LOG
