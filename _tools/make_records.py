#!/usr/bin/env python3
"""Write research/experiments/EXP-*.md from _tools/records_data.py.

    python -I _tools/make_records.py

Each record gets the date its result report was first committed (the literal in records_data.py,
else read from git), and
report_sha, the git blob hash of that report when the record was written; _tools/stale.py
flags the record when the report changes afterwards. Deterministic for a given tree and history.
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from records_data import E  # noqa: E402

OUT = ROOT / 'research' / 'experiments'


def git(*a):
    return subprocess.check_output(['git', '-C', str(ROOT)] + list(a), text=True).strip()


def first_date(path):
    # the report's first commit, under its current path or its pre-restructure path (results/, reports/, root)
    name = path.split('/')[-1]
    old = ['results/' + name, 'reports/' + name, name]
    out = git('log', '--format=%ad', '--date=short', '--', path, *old)
    return sorted(out.split())[0] if out else ''


def yaml_list(v):
    return '[' + ', '.join(v) + ']'


def q(s):
    return '"' + s.replace('\\', '\\\\').replace('"', '\\"') + '"'


def render(e):
    rep = e['report']
    sha = git('hash-object', rep)
    date = e.get('date') or first_date(rep) or 'not recorded'
    rel = lambda p: '../../' + p  # noqa: E731
    front = [
        '---', 'type: experiment', 'id: ' + e['id'], 'title: ' + q(e['title']),
        'description: ' + q(date + ': ' + (e['verdict'] if len(e['verdict']) <= 160 else e['verdict'][:157].rsplit(' ', 1)[0] + ' ...')),
        'date: ' + date, 'status: ' + q(e['status']), 'hypothesis: ' + q(e['hypothesis']),
        'preregistered: ' + q(e['preregistered']), 'host: ' + q(e['host']), 'training_split: "1,288 of the 1,450 images of the usual training split"',
        'experiment_arms: ' + yaml_list(e['arms']), 'seeds: ' + q(e['seeds']), 'primary_metric: ' + q(e['metric']),
        'checkpoint_selection: ' + q(e['selection']), 'compute_matching: ' + q(e['compute']),
        'implementation_commit: ' + q(e['impl']), 'result_commit: ' + q(e['result']), 'launcher: ' + q(e['launcher']),
        'result_report: ' + rep, 'report_sha: ' + sha, 'raw_evidence: ' + yaml_list(e['raw']),
        'verdict: ' + q(e['verdict']), 'supersedes: ' + q(e.get('supersedes', 'none')),
        'related_experiments: ' + yaml_list(e['related']), '---', '']
    body = ['# {} {}'.format(e['id'], e['title']), '',
            '**Verdict (quoted from the report):** ' + e['verdict'], '',
            '- **Hypothesis:** ' + e['hypothesis'],
            '- **Pre-registered:** ' + e['preregistered'],
            '- **Network and recipe:** ' + e['host'],
            '- **Arms:** ' + ', '.join('`{}`'.format(a) for a in e['arms']) + '; seeds ' + e['seeds'],
            '- **Primary metric:** ' + e['metric'] + '. **Checkpoint:** ' + e['selection'],
            '- **Compute:** ' + e['compute'],
            '- **Report:** [{}]({})'.format(rep.split('/')[-1], rel(rep)),
            '- **Launcher:** ' + e['launcher'],
            '- **Raw evidence:** ' + ', '.join('`{}`'.format(r) for r in e['raw']) + ' (per-run rows: [runs.tsv](../artifacts/runs.tsv))',
            '- **Commits:** implementation ' + e['impl'] + '; results ' + e['result'],
            '- **Related:** ' + ', '.join('[{0}]({0}.md)'.format(r) for r in e['related']),
            '']
    if e.get('supersedes'):
        body.insert(-1, '- **Supersedes:** ' + e['supersedes'])
    return '\n'.join(front + body)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for e in E:
        (OUT / (e['id'] + '.md')).write_text(render(e), encoding='utf-8')
    print('wrote', len(E), 'records to', OUT.relative_to(ROOT))


if __name__ == '__main__':
    main()
