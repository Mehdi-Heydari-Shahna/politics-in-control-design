#!/bin/bash
# waits for artefacts and runs the remaining development pipeline (training seed 2, governance 1 and 2)
cd "$(dirname "$0")"
while [ ! -f results/gov_seed0.json ]; do sleep 20; done
python3 sim/students.py 2 1 > logs/train_seed2.log 2>&1 &
while [ ! -f results/students_seed1.npz ]; do sleep 20; done
python3 sim/gov.py 1 > logs/gov_seed1.log 2>&1
while [ ! -f results/students_seed2.npz ]; do sleep 20; done
python3 sim/gov.py 2 > logs/gov_seed2.log 2>&1
echo PIPELINE_DONE > logs/pipeline.done
