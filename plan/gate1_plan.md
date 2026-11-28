# Gate-1 study: plan

Frozen (self-attested hash manifest `plan/gate1_manifest.json`, not publicly registered) before any locked seed of this
study (>= 30000) was simulated.

## 1. Question
The second study ended with the audited vote losing to a well-chosen truly standalone controller inside most single
fault classes. Gate 1 asks whether a redesigned rule removes that loss: **does it beat the best truly standalone
controller inside every fault class?** If not, the work goes to a specialist journal as it stands.

## 2. What is new
- **Velocity repair.** Between samples q_(j+1) - q_j = T (v_j + v_(j+1)) / 2, so the mean error of the velocity
  measurement over the last n = 16 samples equals (trapezoid sum of the velocity measurements - encoder increment) / (n T)
  up to 2 NQ_BAR / (n T). That mean is subtracted from the velocity measurement. The repaired measurement is given to
  every seat, to the audit and to the residual test; admission and backup keep the raw measurements, so the safety
  argument is unchanged. The repair is not sound against adversarial noise and cannot correct an encoder offset.
- **R3** = velocity repair + residual disqualification of seats (second-study supervisor settings, not retuned)
  + fixed-weight vote + audit of one challenger (first-study predictor, margin and trigger, unchanged). Weights retuned
  per plant with the common allowance of 40 development evaluations: servo [3.23, 0.17, 0.23, 0.84, 0.52], two-mass drive [2.58, 0.53, 1.53, 0.07, 0.3].
- **Trust boundary (derived).** The audit's preferred command moves by kappa = 1.397 N m per rad/s of velocity
  error (measured on the audit itself; linear over 0.05-0.2 rad/s). With two commands in dispute separated by d, a
  velocity error delta can reverse the audit's verdict only if kappa |delta| > d / 2. Define x = kappa |delta| / d.
- **Comparators.** Each of the five original controllers as a truly standalone controller (no back-calculation, memory
  driven by its own command), with raw and with repaired velocity: ten standalone variants.

## 3. What was known at the freeze (development seeds 18000-18999 only)
- A first development run (48 episodes per cell, files `results/gate1/dev_v1/`) compared four variants. The derived
  standing rule (hear an appeal only if d >= 2 kappa eps, eps the uncertainty of the repaired velocity) raised error
  by about 30 % without faults, because eps is a worst-case bound far above the actual error. It was dropped from R3
  and is carried as the variant `R3_standing`. A binary evidence test added nothing once the velocity was repaired.
- In that run the variant now called R3 (with frozen weights) had, relative to the best standalone variant of each
  cell: servo 1.05 (no faults), 0.93 (seat), 0.90 (velocity beyond bound), 0.90 (velocity inside bound), 1.06 (encoder);
  two-mass 1.03, 0.74, 0.75, 0.75, 1.03. **We therefore expect the gate to fail**: in the encoder-offset cells, probably
  in the fault-free cells, and possibly on the servo, where the margins are near the 5 % threshold.
- Trust boundary on development episodes (frozen second-study rule without evidence test, velocity-sensor faults,
  76806 heard appeals): agreement of the audit's verdict with the verdict of the same audit fed fault-free measurements,
  by x: x in [0, 0.125): 1.00 (n=10); x in [0.125, 0.25): 0.89 (n=19); x in [0.25, 0.5): 0.83 (n=63); x in [0.5, 1): 0.62 (n=611); x in [1, 2): 0.38 (n=4747); x in [2, 4): 0.24 (n=41613); x in [4, 99): 0.26 (n=29743).

## 4. Design
The ten cells of the second study (2 plants x no faults / seat faults / seat + velocity offset beyond the bound /
seat + velocity bias inside the bound / seat + encoder offset), original controllers, 400 fresh locked episodes per
cell (seed base 30000). Rules run: R3, R3_w0, R3_standing, R3_noscreen, R3_noaudit, R3_fixed4, R2, residual, residual_r, sa0, sa1, sa2, sa3, sa4, sar0, sar1, sar2, sar3, sar4.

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
On locked episodes (30000+), same procedure as in section 3: agreement at least 0.90 for x < 0.25 and at most 0.70
for x > 1. Development values: 0.93 and 0.26.
