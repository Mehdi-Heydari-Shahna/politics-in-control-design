"""Checks the files of this repository against the hash manifests frozen before each study and against the record of
the published files.

For every file listed in plan/manifest.json (first study), plan/confirm_manifest.json (second study) and
plan/gate1_manifest.json (third study) the script reports whether the file still has its frozen SHA-256, and if not,
the reason recorded in plan/publication_manifest.json (a change after the freeze that is logged in plan/deviations.md,
and/or the replacement of the absolute root directory at publication; see plan/publication_changes.md).  Frozen copies
kept in plan/first_study_frozen/ are matched by hash.  Every code file is also checked against its published hash.
Exit status 1 if any file differs from both its frozen hash and its published hash.

usage: python3 scripts/verify_manifests.py [-v]
"""
import os, sys, json, hashlib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MANIFESTS = (('first study', 'plan/manifest.json'), ('second study', 'plan/confirm_manifest.json'), ('third study', 'plan/gate1_manifest.json'))


def sha(rel):
    p = os.path.join(ROOT, rel)
    return hashlib.sha256(open(p, 'rb').read()).hexdigest() if os.path.isfile(p) else None


def main(verbose):
    pub = json.load(open(os.path.join(ROOT, 'plan', 'publication_manifest.json')))
    frozen_dir = os.path.join('plan', 'first_study_frozen')
    copies = {sha(os.path.join(frozen_dir, f)): os.path.join(frozen_dir, f) for f in sorted(os.listdir(os.path.join(ROOT, frozen_dir)))}
    bad = 0
    for study, man in MANIFESTS:
        M = json.load(open(os.path.join(ROOT, man)))
        same = changed = 0
        print(f'{man} ({study}, frozen {M["frozen_utc"]}): {len(M["sha256"])} files')
        for rel, h in M['sha256'].items():
            now = sha(rel)
            if now == h:
                same += 1
                if verbose:
                    print(f'   matches frozen hash   {rel}')
                continue
            changed += 1
            note = pub['status'].get(man, {}).get(rel)
            if now is not None and now == pub['sha256'].get(rel) and note:
                extra = f'; frozen version kept as {copies[h]}' if h in copies else ''
                print(f'   {rel}: {note}{extra}')
            else:
                bad += 1
                print(f'   {rel}: DIFFERS from the frozen hash and from the published hash')
        print(f'   -> {same} files match the frozen hash, {changed} differ with the reason given above\n')
    later = [rel for rel, h in pub['sha256'].items() if sha(rel) != h]
    for rel in later:
        print(f'changed since publication: {rel}')
    bad += len(later)
    print(f'{len(pub["sha256"])} published code files checked; {len(later)} changed since publication')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main('-v' in sys.argv[1:]))
