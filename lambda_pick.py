"""DEC-40: choose PraNet-V2's consistency strength on the 162 held-out validation images, never on a test set.

Lowest mean orientation index among lambda 8, 16 and 32 (seeds 1-3, best epoch) whose mean Dice there is at
most 0.5 points below lambda 8's. Prints the tag (L80, L160, L320) on the last line.
  python lambda_pick.py ceiling_val.tsv
"""
import collections, sys
D = collections.defaultdict(list)
for l in open(sys.argv[1]).read().splitlines()[1:]:
    c = l.split('\t'); v = list(map(float, c[4:]))
    D[c[0].rsplit('_s', 1)[0].rsplit('_', 1)[1], c[0][-1]].append((100 * v[0], 50 * (v[3] + v[4])))
tags = ['L80', 'L160', 'L320']; m = {}
for t in tags:
    r = [[sum(x[k] for x in D[t, s]) / len(D[t, s]) for k in (0, 1)] for s in '123']      # fails if a run is missing
    assert all(len(D[t, s]) == 162 for s in '123'), t
    m[t] = [sum(q[k] for q in r) / 3 for k in (0, 1)]
    print('{:<5s} validation Dice {:.2f}  index {:.2f}  | seeds index {}'.format(t, *m[t], ' '.join('%.2f' % q[1] for q in r)))
print(min((t for t in tags if m[t][0] >= m['L80'][0] - 0.5), key=lambda t: m[t][1]))
