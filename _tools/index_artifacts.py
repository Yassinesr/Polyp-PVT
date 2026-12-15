#!/usr/bin/env python3
"""Index the raw run evidence: one row per training log, one per closed output file.

    python -I _tools/index_artifacts.py            # writes research/artifacts/_index.md and runs.tsv
    python -I _tools/index_artifacts.py --check    # exit 1 if the written files are out of date

Indexes only files tracked by git, so every clone and the server produce the same index
(untracked logs in a working folder are ignored). Reads only. Deterministic: rows are sorted, no clock time is written, so two runs on the same
tree give byte-identical files. Everything comes from the files themselves:
  evidence/logs/logs_<RUN>.txt  the header block Train_noaug.py prints (model, optimizer, batch, epochs,
                         FCT/control/EMA lines), the evaluation blocks (five per-set Dice lines and
                         "mean:"), and "=== training finished" when the run ended normally.
  evidence/runs/*        launcher stdout and summary files: size and sha256 prefix.
  evidence/tables/*      the same.
  model_pth/<RUN>/       which checkpoint files exist (names only; files may be LFS pointers).
Standard library only.
"""
import hashlib
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'research' / 'artifacts'
SETS = ['CVC-300', 'CVC-ClinicDB', 'Kvasir', 'CVC-ColonDB', 'ETIS-LaribPolypDB']
RUN = re.compile(r'^logs_(.+)\.txt$')
SEED = re.compile(r'^(.*)_s(\d+)$')


def parse_log(p):
    t = p.read_text(encoding='utf-8', errors='replace').splitlines()
    # the optimizer's repr opens with its class name, "AdamW (" or "Adam ("; warnings may come first
    opt = next((x.split(' ')[0] for x in t[:40] if re.match(r'^[A-Za-z]+ \($', x)), t[0].split(' ')[0] if t else '')
    r = {'model': '', 'optimizer': opt, 'batch': '', 'epochs': '',
         'train_images': '', 'fct': '', 'control': '', 'ema': '', 'evals': 0, 'last_mean': '',
         'best_mean': '', 'finished': 'no', 'first': '', 'last': ''}
    means, ts = [], []
    for i, line in enumerate(t):
        s = line.strip()
        if s == 'MODEL' and i + 1 < len(t):
            r['model'] = t[i + 1].strip()
        m = re.match(r'batchsize (\d+) .*epochs (\d+)', s)
        if m:
            r['batch'], r['epochs'] = m.group(1), m.group(2)
        m = re.match(r'usable pairs after filter\s*:\s*(\d+)', s)
        if m:
            r['train_images'] = m.group(1)
        if s.startswith('FCT:') and not r['fct']:
            r['fct'] = s[4:].strip()[:60]
        if s.startswith('FLIPS-ONLY CONTROL') and not r['control']:
            m = re.search(r'(\d+|one|two|three|four) pass', s)
            n = {'one': '1', 'two': '2', 'three': '3', 'four': '4'}.get(m.group(1), m.group(1)) if m else '?'
            o = 'eight orientations' if 'symmetries' in s else 'three orientations'
            r['control'] = '{} pass(es), {}'.format(n, o)
        if s.startswith('weight EMA:') and not r['ema']:
            r['ema'] = s.split(':', 1)[1].strip()[:20]
        m = re.match(r'^mean:\s+([0-9.]+)', line)
        if m:
            means.append(float(m.group(1)))
        m = re.match(r'^(\d{4}-\d\d-\d\d \d\d:\d\d)', line)
        if m:
            ts.append(m.group(1))
        m = re.match(r'^=== training finished: (\d+) epochs, best five-set mean ([0-9.]+)', line)
        if m:
            r['finished'] = 'yes'
            r['best_mean'] = m.group(2)
    r['evals'] = len(means)
    if r['finished'] == 'no' and r['epochs'] and len(means) >= int(r['epochs']) - 1:
        r['finished'] = 'all epochs, no end marker'
    elif r['finished'] == 'no' and not r['epochs']:
        r['finished'] = 'unknown (older log format)'
    if means:
        r['last_mean'] = '%.4f' % means[-1]
        if not r['best_mean']:
            r['best_mean'] = '%.4f' % max(means)
    if ts:
        r['first'], r['last'] = ts[0], ts[-1]
    return r


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()[:12]


def build():
    rows = []
    tracked = subprocess.check_output(['git', '-C', str(ROOT), 'ls-files', 'evidence'], text=True).split()
    for p in sorted(ROOT / f for f in tracked if f.startswith('evidence/logs/logs_') and f.endswith('.txt')):
        run = RUN.match(p.name).group(1)
        m = SEED.match(run)
        arm, seed = (m.group(1), m.group(2)) if m else (run, '')
        r = parse_log(p)
        ck = ROOT / 'model_pth' / run
        cks = ','.join(sorted(x.name for x in ck.glob('*.pth'))) if ck.is_dir() else ''
        maps = 'yes' if (ROOT / 'result_map' / run).is_dir() else 'no'
        rows.append([arm, seed, run, r['model'], r['optimizer'], r['batch'], r['epochs'], r['train_images'],
                     r['fct'], r['control'], r['ema'], str(r['evals']), r['best_mean'], r['last_mean'],
                     r['finished'], r['first'], r['last'], maps, cks, 'evidence/logs/' + p.name])
    files = []
    for d in ('evidence/runs', 'evidence/tables', 'evidence/measurements', 'evidence/logs'):
        for p in sorted(ROOT / f for f in tracked if f.startswith(d + '/')):
            if p.is_file() and p.name != 'CONTEXT.md' and not (d == 'evidence/logs' and p.name.startswith('logs_')):
                files.append([d + '/' + p.name, str(p.stat().st_size), sha(p)])
    return rows, files


HEAD = ['arm', 'seed', 'run', 'model', 'optimizer', 'batch', 'epochs', 'train_images', 'fct', 'control', 'ema',
        'evals', 'best_five_set', 'last_five_set', 'finished', 'first_step', 'last_step', 'result_map', 'checkpoints', 'log']


def render(rows, files):
    tsv = '\t'.join(HEAD) + '\n' + ''.join('\t'.join(r) + '\n' for r in rows)
    arms = {}
    for r in rows:
        a = arms.setdefault(r[0], {'n': 0, 'fin': 0, 'model': r[3], 'ep': r[6], 'logs': []})
        a['n'] += 1
        a['fin'] += r[14] != 'no'
        a['logs'].append(r[19])
    md = ['---', 'type: index', 'description: Every training log and closed run output, parsed from the files (generated).', '---', '',
          '# Raw evidence index', '',
          'Generated by `python -I _tools/index_artifacts.py`. Never edit by hand. Per-run rows: [runs.tsv](runs.tsv).',
          'Best and last five-set means are the training script\'s own per-epoch scores (Train_noaug.py `evaluate_all`),',
          'not the official eval_dice numbers in the reports.', '',
          '## Arms ({} arms, {} logs)'.format(len(arms), len(rows)), '',
          '| Arm | Logs | Complete | Model | Epochs | First log |', '|---|---|---|---|---|---|']
    for a in sorted(arms):
        v = arms[a]
        md.append('| {} | {} | {} | {} | {} | [{}](../../{}) |'.format(a, v['n'], v['fin'], v['model'] or '?', v['ep'] or '?',
                                                                     v['logs'][0], v['logs'][0]))
    md += ['', '## Closed outputs and tables', '', '| File | Bytes | sha256[:12] |', '|---|---|---|']
    for f in files:
        md.append('| [{0}](../../{0}) | {1} | {2} |'.format(*f))
    return tsv, '\n'.join(md) + '\n'


def main():
    tsv, md = render(*build())
    targets = {OUT / 'runs.tsv': tsv, OUT / '_index.md': md}
    if '--check' in sys.argv:
        bad = [str(p.relative_to(ROOT)) for p, c in targets.items() if not p.is_file() or p.read_text(encoding='utf-8') != c]
        print('artifact index ' + ('stale: ' + ', '.join(bad) if bad else 'up to date'))
        sys.exit(1 if bad else 0)
    OUT.mkdir(parents=True, exist_ok=True)
    for p, c in targets.items():
        p.write_text(c, encoding='utf-8')
    print('wrote', ', '.join(str(p.relative_to(ROOT)) for p in targets))


if __name__ == '__main__':
    main()
