"""Freezes the second study: SHA-256 of the plan, the code and every tuned component, written to
plan/confirm_manifest.json before any locked seed of the second study is simulated."""
import hashlib, json, glob, os, time, sys
_PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); R = _PKG + '/'
assert not glob.glob(R + 'results/confirm/locked_*'), 'locked results already exist'
files = sorted(glob.glob(R + 'sim/*.py') + glob.glob(R + 'tests/*.py') + [R + 'plan/confirm_plan.md', R + 'results/confirm_tuned.json',
               R + 'results/teacher_tuning.json'] + glob.glob(R + 'results/gov_seed*.json') + glob.glob(R + 'results/gov_nets_seed*.npz')
               + glob.glob(R + 'results/students_seed*.npz'))
man = dict(frozen_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
           note='second (confirmatory) study; locked seeds >= 20000 were first simulated after this time',
           sha256={f[len(R):]: hashlib.sha256(open(f, 'rb').read()).hexdigest() for f in files})
json.dump(man, open(R + 'plan/confirm_manifest.json', 'w'), indent=1)
print('frozen', man['frozen_utc'], len(files), 'files')
