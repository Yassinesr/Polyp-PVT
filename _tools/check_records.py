#!/usr/bin/env python3
"""Check the record library and the map against the repository. Writes research/check.md.

    python -I _tools/check_records.py      # exit 1 on any failure

Checks: experiment schema and paths (report, raw evidence globs, related ids); claims point at
existing experiments; decision ids unique; map line ranges and citations still match the code;
AGENTS.md under 60 lines and CLAUDE.md is the one-line pointer; every workflow stage has a
CONTEXT.md with Inputs/Process/Outputs/Check and its inputs fit an 8k-token budget (4 chars per
token); no stale records (stale.py). Standard library only.
"""
import glob
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stale import stale  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
REQ = ['id', 'title', 'date', 'status', 'hypothesis', 'preregistered', 'host', 'training_split', 'experiment_arms', 'seeds',
       'primary_metric', 'checkpoint_selection', 'compute_matching', 'implementation_commit', 'result_commit', 'launcher',
       'result_report', 'report_sha', 'raw_evidence', 'verdict', 'supersedes', 'related_experiments']
NO_LOG_ARMS = {'S3UP', 'PVT_VANILLA_3X_FLIP', 'IMAGENET', 'RANDOM',
               'CASCADE_VANILLA', 'HGM_VANILLA', 'SAM2UNET_VANILLA'}   # recorded in reports, no log in the repo (the last three: logs on the server only, EXP-24)
fails, notes = [], []


def front(t):
    if not t.startswith('---'):
        return {}
    end = t.find('\n---', 3)
    d = {}
    for line in t[3:end].splitlines():
        if ':' in line:
            k, v = line.split(':', 1)
            d[k.strip()] = v.strip()
    return d


def lst(v):
    return [x.strip() for x in v.strip('[]').split(',') if x.strip()]


arms_logged = set()
tsv = ROOT / 'research' / 'artifacts' / 'runs.tsv'
if tsv.is_file():
    arms_logged = {l.split('\t')[0] for l in tsv.read_text(encoding='utf-8').splitlines()[1:]}
else:
    fails.append('research/artifacts/runs.tsv missing: run _tools/index_artifacts.py')

exps = {}
for p in sorted((ROOT / 'research' / 'experiments').glob('EXP-*.md')):
    f = front(p.read_text(encoding='utf-8'))
    exps[f.get('id')] = (p, f)
    for k in REQ:
        if k not in f:
            fails.append('{}: field {} missing'.format(p.name, k))
    if not (ROOT / f.get('result_report', '')).is_file():
        fails.append('{}: report {} missing'.format(p.name, f.get('result_report')))
    for g in lst(f.get('raw_evidence', '')):
        if not glob.glob(str(ROOT / g)):
            fails.append('{}: raw evidence {} matches nothing'.format(p.name, g))
    for a in lst(f.get('experiment_arms', '')):
        if a not in arms_logged and a not in NO_LOG_ARMS:
            fails.append('{}: arm {} has no log'.format(p.name, a))
for i, (p, f) in exps.items():
    for r in lst(f.get('related_experiments', '')):
        if r not in exps:
            fails.append('{}: related {} unknown'.format(p.name, r))

for p in sorted((ROOT / 'research' / 'claims').glob('CLM-*.md')):
    for e in lst(front(p.read_text(encoding='utf-8')).get('experiments', '')):
        if e not in exps:
            fails.append('{}: experiment {} unknown'.format(p.name, e))
ids = [front(p.read_text(encoding='utf-8')).get('tracker_id') for p in (ROOT / 'research' / 'decisions').glob('DEC-*.md')]
if len(ids) != len(set(ids)):
    fails.append('decisions: duplicate tracker ids')

# map: symbol rows "| 393-552 | `_fct_v2_step` |" must start on that line; citations must exist
src = (ROOT / 'Train_noaug.py').read_text(encoding='utf-8').splitlines()
for line in (ROOT / 'map' / 'train_noaug_symbols.md').read_text(encoding='utf-8').splitlines():
    m = re.match(r'^\|\s*(\d+)[-, \d]*\|\s*`([A-Za-z_]\w*)`', line)
    if m:
        n, name = int(m.group(1)), m.group(2)
        code = src[n - 1] if n <= len(src) else ''
        pat = r"^if __name__ == '__main__'" if name == '__main__' else r'^(def |class )?%s\b' % re.escape(name)
        if not re.match(pat, code):
            fails.append('map: Train_noaug.py:{} is not {}'.format(n, name))
for p in sorted((ROOT / 'map').rglob('*.md')):
    for fn, n in re.findall(r'`([\w./-]+\.py):(\d+)`', p.read_text(encoding='utf-8')):
        q = ROOT / fn
        if not q.is_file() or int(n) > len(q.read_text(encoding='utf-8').splitlines()):
            fails.append('{}: citation {}:{} does not exist'.format(p.relative_to(ROOT), fn, n))

agents = (ROOT / 'AGENTS.md').read_text(encoding='utf-8').splitlines()
if len(agents) > 60:
    fails.append('AGENTS.md has {} lines (limit 60)'.format(len(agents)))
if (ROOT / 'CLAUDE.md').read_text(encoding='utf-8').strip() != '@AGENTS.md':
    fails.append('CLAUDE.md is not the one-line @AGENTS.md pointer')

for st in sorted((ROOT / 'workflows').glob('[0-9][0-9]_*')):
    c = st / 'CONTEXT.md'
    if not c.is_file():
        fails.append('{}: no CONTEXT.md'.format(st.name))
        continue
    t = c.read_text(encoding='utf-8')
    for h in ('## Inputs', '## Process', '## Outputs', '## Check'):
        if h not in t:
            fails.append('{}: missing {}'.format(st.name, h))
    chars = len(t)
    sec = t.split('## Inputs', 1)[-1].split('##', 1)[0]
    for ref in re.findall(r'`([^`\s]+)`', sec):
        q = (st / ref).resolve()
        if q.is_dir():
            q = q / '_index.md'
        if q.is_file() and q.suffix in ('.md', '.sh', '.txt'):
            chars += len(q.read_text(encoding='utf-8', errors='replace'))
    tokens = chars // 4
    notes.append('{}: inputs about {} tokens'.format(st.name, tokens))
    if tokens > 8000:
        fails.append('{}: inputs about {} tokens (budget 8000)'.format(st.name, tokens))


# walk test: from AGENTS.md, every claim's evidence (the reports it links) within 3 links
def _links(path):
    out = []
    for m in re.finditer(r'\[[^\]]*\]\(([^)\s#]+)', path.read_text(encoding='utf-8')):
        t = m.group(1)
        if re.match(r'^[a-z]+:', t) or t.startswith('/'):
            continue
        q = (path.parent / t).resolve()
        if q.is_dir():
            q = q / '_index.md'
        if q.suffix == '.md' and q.is_file():
            out.append(q)
    return out


dist, frontier = {(ROOT / 'AGENTS.md').resolve(): 0}, [(ROOT / 'AGENTS.md').resolve()]
while frontier:
    nxt = []
    for f in frontier:
        for n in _links(f):
            if n not in dist:
                dist[n] = dist[f] + 1
                nxt.append(n)
    frontier = nxt
for p in sorted((ROOT / 'research' / 'claims').glob('CLM-*.md')):
    reps = [q for q in _links(p) if 'reports' in q.parts or 'history' in q.parts]
    if not reps:
        fails.append('walk: {} links no report'.format(p.name))
    for q in reps:
        d = dist.get(q, 99)
        if d > 3:
            fails.append('walk: {} evidence {} is {} links from AGENTS.md'.format(p.name, q.name, d))
    notes.append('walk: {} -> evidence in {} links'.format(p.name, max([dist.get(q, 99) for q in reps] or [99])))

fails += ['stale: ' + s for s in stale()]
status = 'pass' if not fails else 'fail: {} problem(s)'.format(len(fails))
body = [status, '', 'Written by `python -I _tools/check_records.py`. Experiments {}, claims {}, decisions {}.'.format(
    len(exps), len(list((ROOT / 'research' / 'claims').glob('CLM-*.md'))), len(ids)), ''] + \
    ['- ' + x for x in fails] + [''] + ['- ' + x for x in notes]
(ROOT / 'research' / 'check.md').write_text('\n'.join(body) + '\n', encoding='utf-8')
print('\n'.join(body))
sys.exit(0 if not fails else 1)
