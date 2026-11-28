# Changes made at publication (27 Nov 2026)

The scripts referred to the package through the absolute path of the directory in which the studies were run. At publication that path was replaced by the repository directory, computed from the location of each file, `os.path.dirname(os.path.dirname(os.path.abspath(__file__)))` (stored as `_PKG`), and in the two shell drivers by the directory of the script. In the files listed in the frozen manifests only the lines listed below changed (where `os` was not yet imported, `import os; ` was prefixed to the first of them), and no line was added or removed; the other changes made at publication are listed at the end. The reason for every difference from a frozen hash is in `plan/publication_manifest.json`; `python3 scripts/verify_manifests.py` checks the files.

| File | In frozen manifests | Changed lines | Published line(s) |
|---|---|---|---|
| `pipeline.sh` | - | 3 | `cd "$(dirname "$0")"` |
| `run_locked.sh` | - | 2 | `cd "$(dirname "$0")"` |
| `scripts/boundary_margin.py` | - | 11 | `import os; _PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, _PKG)` |
| `scripts/build_csm.py` | - | 4 | `ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/'` |
| `scripts/freeze_confirm.py` | - | 4 | `_PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); R = _PKG + '/'` |
| `scripts/gate1_report.py` | - | 5, 10 | `_PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, _PKG)`<br>`R = _PKG + '/'; RES = R + 'results/'` |
| `scripts/make_confirm_plan.py` | - | 3, 6, 132 | `import os; _PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, _PKG)`<br>`T = json.load(open(_PKG + '/results/confirm_tuned.json'))`<br>`open(_PKG + '/plan/confirm_plan.md', 'w').write(txt)` |
| `scripts/make_gate1_plan.py` | - | 3, 5 | `import os; _PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, _PKG)`<br>`R = _PKG + '/'` |
| `scripts/make_tex.py` | - | 7, 15, 17, 238 | `_PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, _PKG)`<br>`RES = _PKG + '/results/'`<br>`GEN = _PKG + '/gen/'`<br>`dev = open(_PKG + '/plan/deviations.md').read().strip() if os.path.exists(_PKG + '/plan/deviations.md') else ''` |
| `scripts/make_tex_confirm.py` | - | 7, 12 | `_PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, _PKG)`<br>`RES = _PKG + '/results/'; GEN = _PKG + '/gen/'` |
| `scripts/make_tex_gate1.py` | - | 3 | `import os; _PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); RES = _PKG + '/results/'; GEN = _PKG + '/gen/'` |
| `scripts/sens_backcalc.py` | - | 7 | `import os; _PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, _PKG)` |
| `scripts/sens_selffed.py` | - | 13 | `_PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, _PKG)` |
| `sim/analysis.py` | manifest.json, confirm_manifest.json, gate1_manifest.json | 7 | `_PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, _PKG)` |
| `sim/confirm.py` | confirm_manifest.json, gate1_manifest.json | 23, 32, 378 | `_PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, _PKG)`<br>`RES = _PKG + '/results/'`<br>`assert os.path.exists(_PKG + '/plan/confirm_manifest.json'), 'freeze the plan first'` |
| `sim/confirm_analysis.py` | confirm_manifest.json, gate1_manifest.json | 11 | `_PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, _PKG)` |
| `sim/confirm_figures.py` | confirm_manifest.json, gate1_manifest.json | 5, 15 | `_PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, _PKG)`<br>`OUT = _PKG + '/figs/' + ('' if PREFIX == 'locked' else 'pilot/')` |
| `sim/confirm_special.py` | confirm_manifest.json, gate1_manifest.json | 10 | `import os; _PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, _PKG)` |
| `sim/csm_figures.py` | - | 4, 11 | `_PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, _PKG)`<br>`R = _PKG + '/'; RES = R + 'results/'; OUT = R + 'figs/'` |
| `sim/experiments.py` | manifest.json, confirm_manifest.json, gate1_manifest.json | 9, 15 | `_PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, _PKG)`<br>`RES = _PKG + '/results/'` |
| `sim/figures.py` | manifest.json, confirm_manifest.json, gate1_manifest.json | 5, 17 | `_PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, _PKG)`<br>`OUT = _PKG + '/figs/' + ('dry/' if PRE else '')` |
| `sim/gate1.py` | gate1_manifest.json | 20, 192 | `_PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, _PKG)`<br>`assert os.path.exists(_PKG + '/plan/gate1_manifest.json'), 'freeze the plan first'` |
| `sim/gate1_analysis.py` | gate1_manifest.json | 6 | `import os; _PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, _PKG)` |
| `sim/gov.py` | manifest.json, confirm_manifest.json, gate1_manifest.json | 12, 20 | `import os; _PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, _PKG)`<br>`RES = _PKG + '/results/'` |
| `sim/special.py` | manifest.json, confirm_manifest.json, gate1_manifest.json | 7, 17 | `import os; _PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, _PKG)`<br>`RES = _PKG + '/results/'` |
| `sim/students.py` | manifest.json, confirm_manifest.json, gate1_manifest.json | 10, 19, 154 | `import os; _PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, _PKG)`<br>`t = json.load(open(_PKG + '/results/teacher_tuning.json'))`<br>`train_bank(s, out=f'{_PKG}/results/students_seed{s}.npz')` |
| `sim/tune_teachers.py` | manifest.json, confirm_manifest.json, gate1_manifest.json | 6, 45 | `import os; _PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, _PKG)`<br>`json.dump(out, open(_PKG + '/results/teacher_tuning.json', 'w'), indent=1)` |
| `tests/test_confirm.py` | gate1_manifest.json | 4 | `import os; _PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, _PKG)` |
| `tests/test_core.py` | manifest.json, confirm_manifest.json, gate1_manifest.json | 4, 120, 165 | `import os; _PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, _PKG)`<br>`cfg = json.load(open(_PKG + '/results/teacher_tuning.json'))['Hinf']['best']['cfg']`<br>`cf = json.load(open(_PKG + '/results/teacher_tuning.json'))` |
| `tests/test_intersample.py` | - | 6 | `import os; _PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, _PKG)` |
| `tests/test_regression.py` | confirm_manifest.json, gate1_manifest.json | 4, 10 | `import os; _PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, _PKG)`<br>`G = load_gov(0); W = load_bank(_PKG + '/results/students_seed0.npz'); cf = teacher_cfgs()` |

Other changes made at publication: `scripts/build_csm.py` no longer copies the class files from a local copy of the IEEE template (they are kept in `manuscript/`) and also runs `scripts/make_tex_revision.py`; `scripts/gate1_report.py` writes the third-study report to `reports/`. In `logs/`, absolute paths of the same directory were shortened to paths relative to the repository. The changes of manuscript versions 4.4 (27 Nov 2026), 4.5 and 4.6 (both 28 Nov 2026) are logged in `plan/deviations.md`.
