# Politics in Control Design: reproducibility package

Code, analysis plans with hash manifests, deviation log, per-episode results, figures, tests, and the article source for
**"Politics in Control Design: Elections, Courts, and a Bill of Rights for Redundant Feedback Loops"**
(IEEE Control Systems, manuscript version 4.7, 28 November 2026). Authors: Mehdi Heydari Shahna, Soyi Jung, Soohyun Park,
Joongheon Kim, and Jouni Mattila.

> This work has been submitted to the IEEE for possible publication. Copyright may be transferred without notice,
> after which this version may no longer be accessible.

Five controllers of different design (H∞, sliding mode, tube model predictive, adaptive, disturbance observer) propose
a command for one axis at every sample. Rules for choosing among them are compared inside one safety envelope (an
admission check and a certified backup law, Theorem 1 of the article): a rank-score election, a model-based audit of
one losing command (the "court"), a repair of the velocity measurement from the encoder record, disqualification of
faulty controllers by a residual test, and 20 other rules.

* **First study:** the election, the audit and the other rules on a rigid servo with sound measurements and learned seats.
* **Second study (confirmatory):** the weighted vote with audit on fresh locked seeds, on a two-mass flexible drive and under shared sensor faults.
* **Third study:** the complete design (velocity repair, disqualification, weighted vote, audit) against the best standalone controller of each of ten test conditions, chosen in hindsight. The prespecified criterion (at least 5% less error, with 95% confidence, in each of the eight conditions with faults and at most 5% more in each of the two without; Table 1 of the article) was met in 6 of 10 conditions and therefore not met overall.

All results are from simulation. No hardware experiment was run.

The full author archive contains the manuscript and IEEE LaTeX template. This archive contains the code, data, and figures used to reproduce the results.

## Contents

| Path | What it is |
|---|---|
| `sim/` | Simulator (`core.py`, `sim.py`), the five controllers (`teachers.py`), learned seats and selectors (`students.py`, `gov.py`), drivers of the three studies (`experiments.py`, `special.py`, `confirm*.py`, `gate1*.py`), analysis and figures (`analysis.py`, `figures.py`, `confirm_figures.py`, `csm_figures.py`) |
| `constitution_ref/` | Independent reference implementation of the election and its certificate, used for cross-checks |
| `tests/` | `test_core.py`, `test_confirm.py`, `test_intersample.py`, `test_regression.py` (stored first-study runs reproduce bit for bit under the extended simulator), `test_edge_cases.py` (Property 2 of the voting sidebar and its assumptions, suspended disqualification, reset of the information set) |
| `plan/` | Analysis plans and hash manifests frozen before the locked seeds of each study: `analysis_plan.md` + `manifest.json` (first), `confirm_plan.md` + `confirm_manifest.json` (second), `gate1_plan.md` + `gate1_manifest.json` (third); `deviations.md`, the log of every deviation and later change; `first_study_frozen/`, the simulator as frozen for the first and second studies; `publication_manifest.json` and `publication_changes.md`, the record of the published files |
| `results/` | Trained seats and selectors, tuned components, per-episode results (`runs/` first study, `confirm/` second, `gate1/` third), summaries (`summary.json`, `confirm_summary.json`, `gate1_summary.json`), post hoc and revision analyses (`gate1_margin.json`, `gate1_fallback.json`, `gate1_timing.json`, `gate1_repair_error.json`, `gate1_edge_cases.json`), figure source data (`source/`). Files whose names contain `dry`, `pilot` or `dev` are development runs made before a freeze; the plans and `plan/deviations.md` describe them |
| `scripts/` | Number and table generators (`make_tex*.py`), the article build (`build_csm.py`, `references.py`), plan and freeze scripts, post hoc analyses, the historical third-study report (`gate1_report.py`, written to `reports/`), and `verify_manifests.py` |
| `figs/` | All figures (PDF and PNG), drawn from the stored results; `figs/orig/` holds the TikZ source of `fig2_government`. `01_finland_parliamentary_election_2019.jpg`, panel (a) of Figure 4, is a third-party photograph under CC BY-SA 4.0 (credit and license in `figs/PHOTO_CREDITS.md`). `figs/photos/` holds the original third-party photographs of Figures 1, 3, and S1, each under its own license (public domain, CC0 1.0, or CC BY-SA 2.0 to 4.0; credits, sources, and licenses in `figs/photos/PHOTO_CREDITS.md`) |
| `gen/` | Numbers and tables generated from the results and inlined into the article |
| `logs/` | Logs of the development, locked and analysis runs |
| `run_locked.sh`, `pipeline.sh` | Drivers of the locked first-study runs and of the training pipeline |

Every result reported in the article is generated from the stored results (`scripts/make_tex.py`,
`make_tex_confirm.py`, `make_tex_gate1.py`, `make_tex_revision.py` and `build_csm.py`).

## Requirements

Python with NumPy, SciPy, Matplotlib, PyTorch and pytest (`pip install -r requirements.txt`); the environment recorded
in `results/timing.json` and `results/gate1_timing.json` is Python 3.13 with NumPy 2.5. A CPU is enough. PyTorch is imported by
`sim/students.py` and `sim/gov.py` and trains the learned seats and selectors. The manuscript build scripts require the separate author archive and `pdflatex` with the CTAN package `ly1`.

The scripts find the repository from their own location and can be run from any directory.

## Check the package

```bash
python3 -m pytest -q tests                 # unit tests and bit-for-bit regression against stored runs
python3 scripts/verify_manifests.py        # files against the frozen hash manifests and the published hashes
```

## Reproduce

The stored results are complete; each step below recomputes part of them. The plan and freeze scripts
(`scripts/make_confirm_plan.py`, `freeze_confirm.py`, `make_gate1_plan.py`) overwrite the frozen plans and manifests;
they are included to document how those files were made and should not be rerun on this repository. Times are for
two CPU cores.

```bash
# first study
python3 sim/tune_teachers.py                                        # teacher tuning (5 min)
for s in 0 1 2; do python3 sim/students.py $s 2; python3 sim/gov.py $s; done   # about 1 h per replicate
bash run_locked.sh                                                  # locked test, held-out plant, phase maps, stress, ablations (about 2 h)
python3 sim/special.py envelope 0                                   # envelope test
python3 sim/analysis.py && python3 sim/figures.py                   # summary.json, source data, figures
python3 scripts/sens_backcalc.py                                    # post hoc sensitivity analysis (plan/deviations.md)

# second study
python3 sim/confirm.py tune 2                                       # development selection of comparators (about 25 min)
python3 sim/confirm.py locked 2                                     # 10 cells, 460 jobs (about 1.5 h)
python3 scripts/sens_selffed.py 2                                   # post hoc: truly standalone controllers (about 15 min)
python3 sim/confirm_analysis.py locked && python3 sim/confirm_special.py locked && python3 sim/confirm_figures.py locked

# third study
python3 sim/gate1.py kappa && python3 sim/gate1.py tune 2 && python3 sim/gate1.py boundary_dev
python3 sim/gate1.py locked 2 && python3 sim/gate1.py boundary_locked
python3 sim/gate1_analysis.py locked && python3 scripts/make_tex_gate1.py  # Table 1 from saved episode data
python3 scripts/boundary_margin.py                                  # post hoc decision-margin analysis

# analyses added in revision (versions 4.4 and 4.7)
python3 scripts/gate1_fallback.py 400 2      # how often the fixed incumbent with voting fallback falls back on the election (about 4 min)
python3 scripts/gate1_timing.py              # time of one control cycle and of its parts (Table 3; machine dependent)
python3 scripts/gate1_repair_error.py 30     # identification error of the velocity repair
python3 scripts/gate1_edge_cases.py 400 2    # suspended disqualifications and resets of the information set (Figure 7; about 3 min)

# figures and manuscript values
python3 sim/csm_figures.py                   # figures specific to the article (Figures 1, 3, S1 read figs/photos/)
python3 scripts/make_tex.py && python3 scripts/make_tex_confirm.py && python3 scripts/make_tex_revision.py
```

`sim/gate1.py` skips a run whose result file already exists. To recompute a run, move its saved result outside the repository first.

`scripts/gate1_report.py` regenerates a historical report that contains the withdrawn threshold at `x = 0.5`. Equation (19) of manuscript v4.7 gives the corrected verdict-reversal condition. The correction is documented in `plan/deviations.md`.

## Analysis plans and changes

Each plan was frozen and hashed locally before the locked seeds of its study were simulated; the plans are
self-attested and were not registered in a public registry. Every change made after a freeze is logged in
`plan/deviations.md`. For publication, the absolute path of the directory in which the studies were run was
replaced by the repository directory in the scripts. In the files listed in the manifests this changed only the
lines that held the path, and with them the hashes of those files. `plan/publication_changes.md` lists the changed lines, and
`scripts/verify_manifests.py` reports the reason for every difference from a frozen hash.
