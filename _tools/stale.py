#!/usr/bin/env python3
"""Flag experiment records whose result report changed after the record was written.

    python -I _tools/stale.py        # exit 1 if any record is stale

Each research/experiments/EXP-*.md carries report_sha, the git blob hash of its report when the
record was generated. A different hash now means the report was edited: reread it, update the
record's verdict if needed, and regenerate (python -I _tools/make_records.py). Standard library only.
"""
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def field(text, name):
    m = re.search(r'^%s:\s*(.+)$' % name, text, re.M)
    return m.group(1).strip() if m else ''


def stale():
    out = []
    for p in sorted((ROOT / 'research' / 'experiments').glob('EXP-*.md')):
        t = p.read_text(encoding='utf-8')
        rep, sha = field(t, 'result_report'), field(t, 'report_sha')
        if not (ROOT / rep).is_file():
            out.append('{}: report {} missing'.format(p.name, rep))
            continue
        now = subprocess.check_output(['git', '-C', str(ROOT), 'hash-object', rep], text=True).strip()
        if now != sha:
            out.append('{}: {} changed since the record was written'.format(p.name, rep))
    return out


if __name__ == '__main__':
    s = stale()
    print('\n'.join(s) if s else 'no stale records')
    sys.exit(1 if s else 0)
