"""Writes plan/gate1_plan.md (gate-1 study) with development selections inserted, and freezes it with a manifest."""
import json, sys, glob, hashlib, time
import os; _PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, _PKG)
from sim.gate1 import RES, REPAIR, RULES, DEV, LOCKED
R = _PKG + '/'
K = json.load(open(RES + 'gate1_kappa.json')); T = json.load(open(RES + 'gate1_tuned.json')); Bd = json.load(open(RES + 'gate1_boundary_dev.json'))
bins = '; '.join(f"x in [{b['lo']}, {b['hi']}): {b['agree']:.2f} (n={b['n']})" for b in Bd['bins'] if b['n'])
txt = f"""# Gate-1 study: plan

Frozen (self-attested hash manifest `plan/gate1_manifest.json`, not publicly registered) before any locked seed of this
study (>= {LOCKED}) was simulated.

## 1. Question
The second study ended with the audited vote losing to a well-chosen truly standalone controller inside most single
fault classes. Gate 1 asks whether a redesigned rule removes that loss: **does it beat the best truly standalone
controller inside every fault class?** If not, the work goes to a specialist journal as it stands.

## 2. What is new
- **Velocity repair.** Between samples q_(j+1) - q_j = T (v_j + v_(j+1)) / 2, so the mean error of the velocity
  measurement over the last n = {REPAIR['n']} samples equals (trapezoid sum of the velocity measurements - encoder increment) / (n T)
  up to 2 NQ_BAR / (n T). That mean is subtracted from the velocity measurement. The repaired measurement is given to
  every seat, to the audit and to the residual test; admission and backup keep the raw measurements, so the safety
  argument is unchanged. The repair is not sound against adversarial noise and cannot correct an encoder offset.
- **R3** = velocity repair + residual disqualification of seats (second-study supervisor settings, not retuned)
  + fixed-weight vote + audit of one challenger (first-study predictor, margin and trigger, unchanged). Weights retuned
  per plant with the common allowance of 40 development evaluations: servo {[round(w, 2) for w in T['servo']['weights']]}, two-mass drive {[round(w, 2) for w in T['flex']['weights']]}.
- **Trust boundary (derived).** The audit's preferred command moves by kappa = {K['kappa']:.3f} N m per rad/s of velocity
  error (measured on the audit itself; linear over 0.05-0.2 rad/s). With two commands in dispute separated by d, a
  velocity error delta can reverse the audit's verdict only if kappa |delta| > d / 2. Define x = kappa |delta| / d.
- **Comparators.** Each of the five original controllers as a truly standalone controller (no back-calculation, memory
  driven by its own command), with raw and with repaired velocity: ten standalone variants.

## 3. What was known at the freeze (development seeds {DEV}-{DEV + 999} only)
- A first development run (48 episodes per cell, files `results/gate1/dev_v1/`) compared four variants. The derived
  standing rule (hear an appeal only if d >= 2 kappa eps, eps the uncertainty of the repaired velocity) raised error
  by about 30 % without faults, because eps is a worst-case bound far above the actual error. It was dropped from R3
  and is carried as the variant `R3_standing`. A binary evidence test added nothing once the velocity was repaired.
- In that run the variant now called R3 (with frozen weights) had, relative to the best standalone variant of each
  cell: servo 1.05 (no faults), 0.93 (seat), 0.90 (velocity beyond bound), 0.90 (velocity inside bound), 1.06 (encoder);
  two-mass 1.03, 0.74, 0.75, 0.75, 1.03. **We therefore expect the gate to fail**: in the encoder-offset cells, probably
  in the fault-free cells, and possibly on the servo, where the margins are near the 5 % threshold.
- Trust boundary on development episodes (frozen second-study rule without evidence test, velocity-sensor faults,
  {Bd['n']} heard appeals): agreement of the audit's verdict with the verdict of the same audit fed fault-free measurements,
  by x: {bins}.

## 4. Design
The ten cells of the second study (2 plants x no faults / seat faults / seat + velocity offset beyond the bound /
seat + velocity bias inside the bound / seat + encoder offset), original controllers, 400 fresh locked episodes per
cell (seed base {LOCKED}). Rules run: {', '.join(RULES)}.

## 5. Gate (primary, all-or-nothing)
Endpoint, paired log-ratio contrast and bootstrap as before (10,000 resamples of episodes, 95 % percentile interval).
For each cell the comparator is the standalone variant with the lowest geometric-mean error **on the locked episodes
of that cell** (hindsight, the strictest choice). The gate is passed if and only if the upper bound of R3's error
ratio to that comparator is below 0.95 in each of the eight cells with faults and below 1.05 in each of the two
fault-free cells.

## 6. Secondary (reported whatever the gate's outcome)
Per cell: better / worse / undecided against the hindsight-best standalone; R3 against the residual supervisor with
repaired velocity, against a fixed incumbent (the disturbance-observer seat) under the same audit, against R3 without
disqualification, without audit, with frozen weights and with the standing rule, and against the second-study rule R2;
pooled contrasts; R3 against each single standalone variant pooled over the eight cells with faults; guards.

## 7. Trust-boundary prediction (secondary)
On locked episodes ({LOCKED}+), same procedure as in section 3: agreement at least 0.90 for x < 0.25 and at most 0.70
for x > 1. Development values: {Bd['agree_below_quarter']:.2f} and {Bd['agree_above_one']:.2f}.
"""
open(R + 'plan/gate1_plan.md', 'w').write(txt)
assert not glob.glob(R + 'results/gate1/locked_*')
files = sorted(glob.glob(R + 'sim/*.py') + glob.glob(R + 'tests/*.py') + [R + 'plan/gate1_plan.md', R + 'results/gate1_kappa.json', R + 'results/gate1_tuned.json',
               R + 'results/gate1_boundary_dev.json', R + 'results/confirm_tuned.json', R + 'results/teacher_tuning.json'] + glob.glob(R + 'results/gov_seed*.json') + glob.glob(R + 'results/gov_nets_seed*.npz'))
man = dict(frozen_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), note='gate-1 study; locked seeds >= 30000 first simulated after this time; self-attested',
           sha256={f[len(R):]: hashlib.sha256(open(f, 'rb').read()).hexdigest() for f in files})
json.dump(man, open(R + 'plan/gate1_manifest.json', 'w'), indent=1)
print('frozen', man['frozen_utc'], len(files), 'files')
