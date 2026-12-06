#!/usr/bin/env python3
"""Navigation benchmark: how many files, and how many bytes, an agent must read to answer ten
fixed questions by following markdown links from an entry file. Measured on any git revision.

    python -I _tools/nav_benchmark.py REV ENTRY [REV ENTRY ...]
    e.g.  python -I _tools/nav_benchmark.py a2596a5d0 README.md a2596a5d0 HANDOVER.md HEAD AGENTS.md

The ten questions were fixed in the restructure proposal before the new structure was built.
Each question's answer is found by a marker: every regex in its list must match in one file.
From ENTRY, a breadth-first walk over relative markdown links (the files as they are at REV)
finds the nearest file holding the answer. Reported per question: files opened on the shortest
path (entry and answer included) and the bytes of those files (about 4 bytes per token).
"not reachable" means no file reachable by links holds the answer: an agent would have to
search the tree or read code and logs. Reads git objects only; changes nothing.
"""
import re
import subprocess
import sys
from collections import deque
from pathlib import PurePosixPath

QUESTIONS = [
    ("What is FCT's five-set gain over vanilla on Polyp-PVT, and where is the evidence?",
     [r'PVT_VANILLA -> S3LMUP', r'\+0\.0052']),
    ('Which launcher and flags produced PRANETV2_FLIP3?', [r'PRANETV2_FLIP3', r'--flip_control 1']),
    ('Which pre-registered FCT-vs-flips tests were met?', [r'(?i)no pre-registered test shows FCT beating plain flips']),
    ('Which seeds of PVT_FLIP1 finished, and where are their logs?', [r'logs_PVT_FLIP1_s1\.txt']),
    ('What scoring rule is primary for the December tests?',
     [r'(?i)(primary rule of all december tests|december tests use the mean of the last 10)']),
    ('Which code lines implement lag-or-margin?', [r'(?i)lag-or-margin', r'(Train_noaug\.py:49\d|line 49\d)']),
    ('If I change --flip_passes, which arms and tests are affected?',
     [r'flip_passes', r'PVT_FLIP1', r'test_flip_control\.py']),
    ('What does plain flipping give PraNet-V2 on PolypGen?', [r'\+1\.79']),
    ('What is the current open decision for the paper?', [r'(?i)(decide the framing|paper framing)']),
    ('Which experiments ran with only one seed?', [r'S3W05_1450', r'S3GATE', r'S3ERR']),
]
SKIP = ('result_map/', 'dataset/', 'model_pth/', 'pretrained_pth/')
LINK = re.compile(r'\[[^\]]*\]\((<[^>]+>|[^)\s]+)\)|^@(\S+\.md)\s*$', re.M)


def git(*a):
    return subprocess.check_output(['git'] + list(a), text=True, errors='replace')


def load(rev):
    names = [n for n in git('ls-tree', '-r', '--name-only', rev).splitlines()
             if n.endswith('.md') and not n.startswith(SKIP)]
    return {n: git('show', '{}:{}'.format(rev, n)) for n in names}


def links(path, text, files):
    out = []
    for m in LINK.finditer(text):
        t = (m.group(1) or m.group(2) or '').strip('<>').split('#')[0]
        if not t or re.match(r'^[a-z]+:', t) or t.startswith('/'):
            continue
        p = str(PurePosixPath(path).parent / t)
        parts = []
        for seg in p.split('/'):
            if seg == '..':
                parts = parts[:-1]
            elif seg not in ('.', ''):
                parts.append(seg)
        p = '/'.join(parts)
        if p not in files and p + '/_index.md' in files:
            p = p + '/_index.md'
        if p in files:
            out.append(p)
    return out


def walk(files, entry, markers):
    if entry not in files:
        return None
    prev, seen, q = {entry: None}, {entry}, deque([entry])
    while q:
        f = q.popleft()
        if all(re.search(m, files[f]) for m in markers):
            path = []
            while f:
                path.append(f)
                f = prev[f]
            return path[::-1]
        for n in links(f, files[f], files):
            if n not in seen:
                seen.add(n)
                prev[n] = f
                q.append(n)
    return None


def main(args):
    pairs = list(zip(args[0::2], args[1::2]))
    print('| # | Question | ' + ' | '.join('{} from {}'.format(r[:9], e) for r, e in pairs) + ' |')
    print('|---|---|' + '---|' * len(pairs))
    trees = {r: load(r) for r in {r for r, _ in pairs}}
    tot = [[0, 0, 0] for _ in pairs]
    rows = []
    for i, (qn, mk) in enumerate(QUESTIONS, 1):
        cells = []
        for j, (r, e) in enumerate(pairs):
            p = walk(trees[r], e, mk)
            if p is None:
                cells.append('not reachable')
            else:
                b = sum(len(trees[r][f].encode('utf-8')) for f in p)
                tot[j][0] += 1
                tot[j][1] += len(p)
                tot[j][2] += b
                cells.append('{} files, {:,} B ({})'.format(len(p), b, ' > '.join(PurePosixPath(f).name for f in p)))
        rows.append('| {} | {} | {} |'.format(i, qn, ' | '.join(cells)))
    print('\n'.join(rows))
    print('| | **Answered by links** | ' + ' | '.join(
        '**{}/10**, {} files, {:,} B'.format(t[0], t[1], t[2]) for t in tot) + ' |')


if __name__ == '__main__':
    main(sys.argv[1:])
