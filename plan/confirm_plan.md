# Analysis plan of the second (confirmatory) study

Status: frozen before any locked seed of this study was simulated. The hash of this file, of all code and of all
tuned components is recorded in `plan/confirm_manifest.json`. The plan was not registered with a public registry.

## 1. Why this study was run
The first study (plan `plan/analysis_plan.md`) ended with three gaps that an editorial assessment of version 1.0
identified:
1. A post hoc comparison with a standalone controller that runs without back-calculation removed the advantage of
   the proposed rule (ratio 0.98) and left an advantage only for the fixed-weight vote with audit ("weighted audit").
2. The value of voting was not isolated: the comparison with audited rotation also changes who retains control and
   how the challenger is chosen. No residual-based fault-detection supervisor was run.
3. Seat faults never reached the audit's sensing or plant model, and the only other plant matched a constant predictor.

The assessment asked for a confirmation of the weighted audit's advantage on fresh locked scenarios, on a materially
different plant, with faults that can also degrade the audit's evidence, against three comparators: a standalone
controller without back-calculation, a residual-based supervisor, and a fixed incumbent evaluated with the same
challenger selection and audit budget. This plan implements that request.

## 2. What was known when the plan was frozen (disclosure)
All of the following used development seeds only (15000-15002 exploration, 15101-15115 tuning, 16001-16515 pilots).
No locked seed of this study (>= 20000) had been simulated.
- With seat faults only, the frozen weighted audit was better than the best standalone controller on both plants.
- With velocity-sensor offsets beyond the declared bound, the frozen weighted audit was several times worse than
  the best standalone controller on both plants: the audit acted on corrupted evidence. We therefore expect
  hypothesis C1 to fail in the primary cell.
- An evidence test was designed in response (section 4, R2). With it, the weighted audit was better than the best
  standalone controller on the new plant and worse on the first-study plant in the velocity-sensor cells.
- Velocity-sensor bias inside the declared bound also misled the audit; the sound evidence test cannot fire there.
- The tuned residual supervisor had a lower pooled development error than R2 on both plants. We therefore expect
  the residual part of hypothesis C2 to fail.
- A rule that adds residual-based disqualification to R2 ('full') was tried; it was better in some cells and worse
  in others. It is carried as an exploratory rule with no additional tuning.
The simulator of the first study was extended through optional hooks; `tests/test_regression.py` shows that stored
first-study locked runs reproduce with zero difference.

## 3. Plants, faults and cells
**Plants.** (i) The rigid servo of the first study with the full declared range of inertia and load ('envelope'
profile). (ii) A two-mass flexible drive: motor inertia 1.5-2.0 g m^2, load inertia
0.3-0.7 g m^2, anti-resonance 15-80 Hz (log-uniform), shaft damping ratio
0.02-0.06, load-side friction, external load on the load side scaled by 0.71; exact zero-order-hold
discretisation. Position and velocity are measured and tracked on the motor side. Every controller, the information
set and the audit keep the rigid one-inertia model, so the audit's plant model is wrong on this plant, and the
declared lumped-load bounds are not guaranteed to hold; violations are counted and reported.

**Faults.** Seat faults as in the first study (additive output bias 0.2-0.6 N m for 10-100 samples, rate 1/s, 30 % on
four seats, 70 % on one). Shared sensor faults (rate 1.0/s, 25-250 samples) reach every seat, the information set,
the audit and the residual supervisor:
- *vout*: velocity offset of 1.5-4.0 times the declared bound (0.30 rad/s); violates the declared sensor model;
- *vin*: velocity offset of 0.5-0.95 times the declared bound, total error clipped to the bound; inside the model;
- *qstep*: position offset of 1-5 mrad (declared bound 0.2 mrad); violates the declared sensor model.

**Cells.** 2 plants x 5 fault settings (none; seat; seat+vout; seat+vin; seat+qstep). The **primary cell** is the
two-mass drive with seat faults and vout sensor faults: the new plant with a fault that degrades the audit's evidence.

## 4. Rules
- **R1**, frozen weighted audit of the first study: fixed-weight vote with appeal, with the weights, challenger
  predictor, trigger and margin of training replicate 0, unchanged.
- **R2**, R1 with an evidence test: appeals are heard only while the position and velocity measurements are
  kinematically consistent within the declared sensor bounds (windows (1, 2, 4, 8, 16, 32) samples; after a violation appeals stay
  barred for 16 samples). Under the declared model the test never fires. It has no tuned parameter.
- **Comparator 1**, standalone controller without back-calculation: each of the five original controllers as sole
  ruler; the pre-specified comparator is the best one on development episodes of the same plant.
- **Comparator 2**, residual-based fault-detection supervisor: per-seat residual between the nomination and a
  model-based reference command, exponentially weighted memory, threshold with hysteresis; flagged seats are excluded;
  among the others the supervisor follows a priority order or a fixed-weight election. No audit. Tuned per plant.
- **Comparator 3**, fixed incumbent: a named seat holds the mandate whenever its nomination is admitted; petitioners,
  challenger selection, the two audit evaluations per sample, the margin and (against R2) the evidence test are those
  of the audited vote. The pre-specified incumbent is the best one on development episodes of the same plant.
- Context rules: equal vote; fixed-weight vote; equal vote with appeal; audited rotation; all-candidate audit; best
  standalone with back-calculation; R1 and R2 with the tuned components of replicates 1 and 2; R2 with tolerances
  0.15 and 0.08 rad/s in place of the sound bound; R2 with retuned weights; fixed incumbents for all five seats with
  and without the evidence test; 'full' (residual disqualification + R2) and the same without audit.
Primary analysis: original controllers (exact-teacher bank). Secondary: learned seats (three replicate banks), frozen
rules only (vote, equal vote with appeal, R1, R2, fixed incumbent seat 0 with and without evidence test).

## 5. Selection on development data (common allowance: at most 40 evaluations per tuned component and plant)
Each evaluation: 24 episodes in each of the four fault cells of one plant, seeds 15101-15115.
- **servo**: best standalone without back-calculation: Hinf (seat 0); fixed incumbent: Hinf (seat 0); residual supervisor: memory 0.5, threshold 0.25 N m, reference bandwidth 60 rad/s, policy 'priority', frozen during inadmissible evidence: True; retuned weights: [3.66, 0.01, 0.0, 1.16, 0.17].
  Development scores (mean log error over the four fault cells; lower is better): standalone [-12.961, -11.893, -9.103, -11.548, -11.252]; fixed incumbents [-12.89, -12.447, -11.798, -12.233, -12.118]; residual supervisor -12.833; weighted audit with evidence test, frozen weights -12.753, retuned weights -12.872.
- **flex**: best standalone without back-calculation: SMC (seat 1); fixed incumbent: Hinf (seat 0); residual supervisor: memory 0.2, threshold 0.18 N m, reference bandwidth 120 rad/s, policy 'vote', frozen during inadmissible evidence: True; retuned weights: [3.89, 0.08, 0.04, 0.99, 0.0].
  Development scores (mean log error over the four fault cells; lower is better): standalone [-12.532, -12.853, -10.088, -12.051, -11.455]; fixed incumbents [-13.206, -12.959, -12.143, -12.533, -12.392]; residual supervisor -13.402; weighted audit with evidence test, frozen weights -13.200, retuned weights -13.220.

## 6. Hypotheses and decision rules
Endpoint: per-episode normalised mean squared tracking error (unchanged). Contrast: paired mean log ratio of two
rules on the same episodes, reported as a ratio with a two-sided 95 % percentile bootstrap interval (10,000 resamples
of episodes, fixed seed). "Superior" means that the upper bound of the interval is below 0.95.
- **C1 (confirmation of the frozen rule).** R1 is superior to comparator 1 in (a) the servo cell with seat faults,
  (b) the two-mass cell with seat faults, (c) the primary cell. (a) and (b) confirm the first-study finding where the
  audit's evidence is intact; (c) is the confirmation the assessment asked for.
- **C2 (rule with evidence test).** In the primary cell R2 is superior to comparator 1 and to comparator 2
  (intersection-union: both must hold).
- **C3 (value of voting).** In the primary cell, R2 against comparator 3: 'voting helps' if the upper bound is below 1;
  'voting harms' if the lower bound is above 1; 'equivalent' if the interval lies within 0.95-1.053; otherwise inconclusive.
- **Secondary family.** The three comparisons of R2 in the nine other cells: 27 two-sided bootstrap tests,
  Holm-adjusted at 0.05, each classified better / worse / equivalent (interval within 0.95-1.053) / inconclusive.
- Everything else is exploratory and will be labelled so.

## 7. Sample size and seeds
400 episodes per cell for the original controllers (4 blocks of 100; seed = 20000 + 10 x plant index + fault index + 1,
plus 1000 per block); 200 per cell for each learned-seat replicate. Locked seeds are simulated once.

## 8. Guards and diagnostics reported for every rule and cell
Limit violations; share of samples under backup; share of samples at which the true state or lumped load lay outside
the information set; share at which the lumped load or its rate exceeded the declared bound; estimator inconsistency
flags; shares of appeals heard, upheld and barred; error inside and outside sensor-fault windows.

## 9. Reporting commitments
All ten cells and all rules are reported whatever the outcome. If C1(c) fails, the paper states that the first-study
rule does not survive faults that reach the audit's evidence. If C2 fails, the paper does not claim that the audited
vote is the best rule. The conclusions of the first study are not altered by this study.

## 10. Files frozen with this plan
`sim/*.py` (including `sim/confirm.py`, `sim/confirm_analysis.py`, `sim/confirm_special.py`), `results/confirm_tuned.json`,
`results/gov_seed*.json`, `results/gov_nets_seed*.npz`, `results/students_seed*.npz`, `results/teacher_tuning.json`,
`tests/*.py`, this file. Rules run on the original controllers: nobc0, nobc1, nobc2, nobc3, nobc4, solo0, vote, republic, appeal, republic_appeal, weighted_audit_ev, weighted_audit_ev@g1, weighted_audit_ev@g2, equal_audit_ev, weighted_audit_ev@tol0.15, weighted_audit_ev@tol0.08, weighted_audit_ev_rt, residual, full, full_noaudit, switch_matched, lookahead_all, fixedaudit0, fixedev0, fixedev1, fixedev2, fixedev3, fixedev4.
Rules run on learned seats: vote, appeal, republic_appeal, weighted_audit_ev, fixedaudit0, fixedev0.
