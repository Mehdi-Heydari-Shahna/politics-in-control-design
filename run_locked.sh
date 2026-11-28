#!/bin/bash
cd "$(dirname "$0")"
for st in test heldout phase phase_link stress ablate; do python3 sim/experiments.py $st 2 >> logs/locked_$st.log 2>&1; done
python3 sim/special.py pair 0 > logs/locked_pair.log 2>&1
(python3 sim/special.py fidelity 0 > logs/locked_fid0.log 2>&1; python3 sim/special.py natural 0 > logs/locked_nat0.log 2>&1; python3 sim/special.py fidelity 2 > logs/locked_fid2.log 2>&1) &
python3 sim/special.py fidelity 1 > logs/locked_fid1.log 2>&1; python3 sim/special.py natural 1 > logs/locked_nat1.log 2>&1; python3 sim/special.py natural 2 > logs/locked_nat2.log 2>&1
wait
python3 sim/special.py timing 0 > logs/locked_timing.log 2>&1
echo LOCKED_DONE > logs/locked.done
