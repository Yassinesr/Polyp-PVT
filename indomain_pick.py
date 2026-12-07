"""Re-pick each run's epoch on the in-domain test sets only, from the training logs (no GPU).

Rule, fixed before this script was first run (2 Dec 2026):

  * Selection score = mean Dice of the two in-domain test sets, Kvasir (100 images) and
    CVC-ClinicDB (62 images). Their images come from the same two datasets as the training
    images. Each run keeps the epoch with the highest selection score (earliest on ties).
  * Reported at that epoch: CVC-ColonDB, CVC-300 and ETIS, which no training image comes
    from, and their unweighted mean ("unseen mean"). These three sets play no part in the
    pick, so their numbers are free of epoch-picking bias.
  * Reference columns, same sets: the epoch picked on the five-set mean (the current rule,
    labelled "oracle") and the mean of the last 10 epochs (no pick at all).
  * Comparisons, paired by seed: FCT - vanilla, views alone - vanilla, FCT - views alone,
    on Polyp-PVT and PraNet-V2. 95% paired t interval, exact permutation p (seed_summary.py),
    seeds won.
  * This is a reporting check, not a new test: it reads the scores the training script logged
    at every epoch (Train_noaug.test), which differ slightly from eval_dice.py's official
    numbers. PolypGen cannot be re-picked: only each run's best and last checkpoints exist.

Usage: python indomain_pick.py [--out evidence/tables/indomain_pick.txt]
       python indomain_pick.py --compare PRANETV2_S3 PRANETV2_FLIP3 --n_ep 29   # A - B, any two arms
       python indomain_pick.py --ema PRANETV2_FLIP3 --n_ep 29                   # EMA - raw, same runs
"""
import argparse
import os
import re

import numpy as np

from seed_summary import t_crit, t_pvalue, perm_pvalue

SETS = ['Kvasir', 'CVC-ClinicDB', 'CVC-ColonDB', 'CVC-300', 'ETIS-LaribPolypDB']
IN_DOMAIN = ['Kvasir', 'CVC-ClinicDB']
UNSEEN = ['CVC-ColonDB', 'CVC-300', 'ETIS-LaribPolypDB']
SHORT = {'CVC-ColonDB': 'ColonDB', 'CVC-300': 'CVC-300', 'ETIS-LaribPolypDB': 'ETIS', 'unseen': 'unseen mean',
         'five': 'five-set mean'}
RULES = (('indomain', 'picked on Kvasir + ClinicDB'),
         ('oracle', 'picked on the five-set mean (current rule, "oracle")'),
         ('last10', 'mean of the last 10 evaluations (no pick)'),
         ('final', 'last evaluation (no pick)'))
NETS = [('Polyp-PVT', 'PVT_VANILLA', 'S3', 'S3LMUP', 99),
        ('PraNet-V2', 'PRANETV2_VANILLA', 'PRANETV2_S3', 'PRANETV2_S3LMUP', 29)]
SEEDS = [1, 2, 3, 4, 5, 6]
LINE = re.compile(r'^(EMA )?(CVC-300|CVC-ClinicDB|Kvasir|CVC-ColonDB|ETIS-LaribPolypDB)\s*:\s*([\d.]+)\s*$')


def epochs(path, ema=False):
    """Per-evaluation dicts {set: Dice}, in log order: the live model, or with ema=True the
    weight average (the 'EMA ...' lines that --ema adds)."""
    out, cur = [], {}
    for line in open(path, errors='replace'):
        m = LINE.match(line.strip())
        if not m or bool(m.group(1)) != ema:
            continue
        cur[m.group(2)] = float(m.group(3))
        if len(cur) == len(SETS):
            out.append(cur)
            cur = {}
    return out


def scores(ev, rule):
    """Unseen-set Dice for one run under a rule: 'indomain', 'oracle' or 'last10'."""
    if rule in ('last10', 'final'):
        rows = ev[-10:] if rule == 'last10' else [ev[-1]]
        d = {s: float(np.mean([r[s] for r in rows])) for s in UNSEEN}
    else:
        key = IN_DOMAIN if rule == 'indomain' else SETS
        sel = [float(np.mean([r[s] for s in key])) for r in ev]
        e = int(np.argmax(sel))           # first maximum = earliest on ties
        d = {s: ev[e][s] for s in UNSEEN}
        d['epoch'] = e + 1
    d['unseen'] = float(np.mean([d[s] for s in UNSEEN]))
    rows = ev[-10:] if rule == 'last10' else [ev[-1]] if rule == 'final' else [ev[d['epoch'] - 1]]
    d['five'] = float(np.mean([np.mean([r[s] for s in SETS]) for r in rows]))
    return d


def compare(a, b):
    """Paired a - b over seeds, in Dice points."""
    a, b = 100 * np.asarray(a), 100 * np.asarray(b)
    d = a - b
    n = len(d)
    m, se = d.mean(), d.std(ddof=1) / np.sqrt(n)
    h = t_crit(n - 1) * se
    p = t_pvalue(m / se, n - 1) if se > 0 else 0.0
    return m, m - h, m + h, p, perm_pvalue(a, b), int((np.round(d, 2) > 0).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='.')
    ap.add_argument('--out', default='')
    ap.add_argument('--compare', nargs=2, metavar=('A', 'B'), default=None, help='report A - B, paired by seed')
    ap.add_argument('--ema', metavar='ARM', default=None, help='report EMA - raw within the same runs')
    ap.add_argument('--n_ep', type=int, default=None, help='evaluations expected per log')
    ap.add_argument('--seeds', nargs='+', type=int, default=SEEDS)
    opt = ap.parse_args()
    lines = []

    def say(s=''):
        print(s)
        lines.append(s)

    def load(arm, ema=False):
        runs = []
        for s in opt.seeds:
            p = os.path.join(opt.root, 'logs_{}_s{}.txt'.format(arm, s))
            ev = epochs(p, ema)
            if opt.n_ep and len(ev) != opt.n_ep:
                say('  !! {}{}: {} evaluations found, expected {}'.format(
                    os.path.basename(p), ' (EMA)' if ema else '', len(ev), opt.n_ep))
            runs.append(ev)
        return runs

    def table(A, B, label):
        say('     {:<30} {:<13} {:>7} {:>18} {:>8} {:>7} {:>6}'.format(
            'comparison', 'set', 'diff', '95% CI', 'p t', 'p perm', 'won'))
        for key in ['five'] + UNSEEN + ['unseen']:
            m, lo, hi, p, pp, w = compare([x[key] for x in A], [x[key] for x in B])
            say('     {:<30} {:<13} {:>+7.2f} [{:>+6.2f}, {:>+6.2f}] {:>8.3f} {:>7.3f} {:>4}/{}'.format(
                label, SHORT[key], m, lo, hi, p, pp, w, len(A)))

    if opt.compare or opt.ema:
        a_runs, b_runs, label = ((load(opt.compare[0]), load(opt.compare[1]),
                                  '{} - {}'.format(*opt.compare)) if opt.compare else
                                 (load(opt.ema, ema=True), load(opt.ema), 'EMA - raw, ' + opt.ema))
        say('{}; seeds {}. Dice points, paired by seed; 95% t interval; exact permutation p; seeds won.'.format(
            label, ' '.join(map(str, opt.seeds))))
        for rule, title in RULES:
            say('  -- ' + title)
            table([scores(ev, rule) for ev in a_runs], [scores(ev, rule) for ev in b_runs], label)
        if opt.out:
            with open(opt.out, 'w') as f:
                f.write('\n'.join(lines) + '\n')
        return

    say('In-domain re-pick: epoch chosen on Kvasir + ClinicDB only; ColonDB, CVC-300, ETIS reported.')
    say('Dice points, paired by seed (seeds 1-6); 95% t interval; exact permutation p; seeds won.')
    for net, van, views, fct, n_ep in NETS:
        runs = {}
        for arm in (van, views, fct):
            runs[arm] = []
            for s in SEEDS:
                p = os.path.join(opt.root, 'logs_{}_s{}.txt'.format(arm, s))
                ev = epochs(p)
                if len(ev) != n_ep:
                    say('  !! {}: {} epochs found, expected {}'.format(os.path.basename(p), len(ev), n_ep))
                runs[arm].append(ev)
        say()
        say('== {} ({} epochs per run)'.format(net, n_ep))
        picks = {arm: [scores(ev, 'indomain')['epoch'] for ev in runs[arm]] for arm in runs}
        orac = {arm: [scores(ev, 'oracle')['epoch'] for ev in runs[arm]] for arm in runs}
        for arm in runs:
            say('  {:<18} epoch picked in-domain {}   on the five-set mean {}'.format(arm, picks[arm], orac[arm]))
        for rule, title in (('indomain', 'picked on Kvasir + ClinicDB'),
                            ('oracle', 'picked on the five-set mean (current rule, "oracle")'),
                            ('last10', 'mean of the last 10 epochs (no pick)')):
            say('  -- {}'.format(title))
            S = {arm: [scores(ev, rule) for ev in runs[arm]] for arm in runs}
            say('     {:<30} {:<12} {:>7} {:>18} {:>8} {:>7} {:>6}'.format(
                'comparison', 'set', 'diff', '95% CI', 'p t', 'p perm', 'won'))
            for a, b, label in ((fct, van, 'FCT - vanilla'), (views, van, 'views alone - vanilla'),
                                (fct, views, 'FCT - views alone')):
                for key in UNSEEN + ['unseen']:
                    m, lo, hi, p, pp, w = compare([x[key] for x in S[a]], [x[key] for x in S[b]])
                    say('     {:<30} {:<12} {:>+7.2f} [{:>+6.2f}, {:>+6.2f}] {:>8.3f} {:>7.3f} {:>4}/6'.format(
                        label, SHORT[key], m, lo, hi, p, pp, w))
    if opt.out:
        with open(opt.out, 'w') as f:
            f.write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
