# Analysis plan — "When should a robot overrule the majority?"

Status: frozen before any locked-test seed (>= 9000) was simulated. The SHA-256 of this file, of
the simulation code and of every trained or tuned artefact is recorded in `plan/manifest.json`
together with the time of freezing. The plan is not registered in a public registry; whether to
register a copy before submission is a decision for the authors.

## 1. Question

Under the same information, the same admission check and the same computation budget, when does
giving a losing proposal a verified hearing improve closed-loop tracking over (i) a fixed ruler,
(ii) voting and other aggregation rules, (iii) learned trust in seats and (iv) computation-matched
review that does not protect the minority?

## 2. Units, data and splits

* Plant: sampled-data servo (parameters in `sim/core.py`, class `Par`). Held-out plant:
  gravity-loaded link with Coulomb friction (never used for any fitting or tuning).
* Unit of analysis: the episode (4 s, 2000 samples); each episode has its own plant instance,
  reference, load program, noise and fault program, all derived from (seed, index).
* Development seeds (< 9000): teacher tuning 101; student training 2000-2999; governance labels
  300-399; governance tuning 400-499; phase-map boundary fit 5000-5999.
* Locked test seeds: main conditions 9001-9004 (+1000 per block of 100 episodes); held-out plant
  9300-9301; stress 9400-9499; ablations 9500-9501; fidelity 9600-9601; timing 9700; Fig. 1
  episode 9800; natural-dissent sample 9900-9901; held-out phase map 6000-6999 (plant never used
  in development).
* Three training replicates (seeds 0, 1, 2): student bank and every learned or tuned political
  component are refitted from scratch for each replicate. Inference is conditional on these
  trained artefacts; replicate-to-replicate consistency is reported, not tested.

## 3. Locked test conditions (150 episodes each)

1. `typical`: the distribution on which students and political rules were fitted
   (inertia 0.85-1.15 J0, external load up to 0.4 N m), no seat faults.
2. `envelope`: the full declared envelope (inertia 0.72-1.38 J0, load up to 0.7 N m), no seat faults.
3. `typical_faults`: condition 1 plus seat-output faults (1 per second; 10-100 samples; additive
   bias 0.2-0.6 N m; 30% common-mode on four seats, 70% on one seat).
4. `envelope_faults`: condition 2 plus the same fault program.

The primary domain is the pool of the four conditions with equal weight (600 episodes).

## 4. Endpoints

* Primary: per-episode mean squared tracking error normalised by the squared reference scale,
  `ebar = mean_k e_k^2 / max(s_ref, 0.05 rad)^2`.
* Contrast: paired mean log ratio of `ebar` (rule over rival), i.e. the log of a geometric-mean
  ratio. For each episode the log endpoint is first averaged over the three training replicates.
  Sensitivity analyses: ratio of arithmetic means; ratio of 90th percentiles; per-replicate and
  per-condition contrasts.
* Guards (a rule failing a guard cannot be declared best): zero samples outside the travel and
  velocity limits; zero samples in which the true state or load lies outside the information set
  (in-model conditions); mean command variation at most 0.05 N m per sample; RMS effort at most
  1.2 times that of the equal vote.
* Secondary: RMS and maximum error, effort, command variation, backup use, review frequency,
  overturn rate, audit evaluations per sample.

## 5. Rules

* Proposal (primary): equal-vote election + minority right of appeal (`appeal`).
* Eligible primary rivals (H1): validation-best dictator; equal vote; median (mid-value select);
  mean; trimmed mean; plurality; fixed-weight vote; context-weighted vote; learned one-seat
  selector; verified mixture; fixed-weight vote + appeal; context-weighted vote + appeal;
  lookahead switching supervisor at matched audit frequency (`switch_matched`).
* Mechanism comparators (H2): `switch_matched`; random-trigger review of a random petition at
  matched frequency; runner-up-only review; appeal without burden of proof (eta = 0).
* Controls and ceilings (not eligible): five solo rulers; appeal with audit at every sample;
  switching supervisor auditing every sample; all-candidate lookahead (five audit evaluations per
  sample); the audit model's own minimiser applied directly (min-max one-step controller);
  every rule on the exact-teacher bank (replicate 0).

## 6. Hypotheses and tests

Intervals: cluster (episode) bootstrap, 10,000 resamples, percentile method; one-sided level 0.05.

* H1 (best among tested rules): for every eligible rival the upper one-sided 95% bound of the
  paired mean log ratio lies below log(0.95) on the primary domain, and the proposal meets all
  guards. Intersection-union test; no multiplicity adjustment. Rivals are eligible irrespective
  of their own guard status.
* H2 (politics beyond computation): for each mechanism comparator, superiority at margin 0 with
  Holm adjustment over the four comparators; if not superior, equivalence by two one-sided tests
  with margin +/- 5%; otherwise inconclusive.
* H3 (crossover). Axes are fixed ex ante by the scenario generator, not by outcomes:
  rho = probability that a fault is common-mode (the dissenter is then the healthy seat) and
  D = fault duration in samples. (a) On the servo grid (6 x 6 cells, 40 episodes, development
  seeds) the paired effect of `appeal` against `vote` and against the dictator is estimated per
  cell; the trend with rho is tested by the bootstrap interval of the slope of a least-squares
  fit of cell effect on rho and log D. (b) Transfer: for each of the 16 cells of the held-out
  plant, the sign of the effect (appeal vs dictator; appeal vs vote) predicted from the servo fit
  is compared with the observed sign; accuracy is reported for all cells with an exact binomial
  interval and compared with the always-majority-sign baseline. Cells are dependent through the
  shared artefacts, so the interval is descriptive.
* H4 (fidelity): zero election disagreements in the certified region (a disagreement is a
  defect). Closed-loop equivalence of each student with its teacher as sole ruler: two one-sided
  tests on the paired mean log ratio with margin +/- log(1.25).
* H5 (cost): descriptive timing of the NumPy reference implementation at batch size one; audit
  evaluations per sample for every rule. No real-time claim is made.

## 7. Mapping from results to the summary paragraph

* (A) superiority: H1 holds.
* (C) conditional benefit: H1 fails, the proposal is superior to the equal vote on the primary
  domain (margin 0), and the sign of its effect against the best eligible rival changes across
  conditions or across the (rho, D) grid.
* (B) no advantage: otherwise.
An `appeal worse than vote` outcome on the primary domain is reported as such under (B).

## 8. Deviations

Every deviation is logged in `plan/deviations.md` with date and reason before the affected
analysis is rerun. A software defect is corrected and all affected results are rerun. No
parameter is changed after freezing.

## 9. Secondary analysis added before freezing: factorial effect of the appeal

The appeal is crossed with the three electoral rules. For each of equal votes, fixed weights and
context weights, the paired contrast of the rule with the appeal against the same rule without it
is reported on the primary domain and per condition, with the same bootstrap intervals. The best
rule of the study is also contrasted with the proposal and with the main rivals (descriptive).

## 10. Sample size

The standard deviation of the paired log ratio (appeal against equal vote) on 48 development
episodes was 0.59-0.64 in the three replicates. With 600 locked episodes the standard error of a
paired mean log ratio of that variability is about 0.025, so that a 95% interval has a half-width
of about 5%; this is the resolution at which the 5% margins of H1 and H2 can be judged. The sample
size was fixed at 150 episodes per condition before the locked seeds were simulated; there is no
optional stopping.
