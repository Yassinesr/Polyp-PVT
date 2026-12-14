"""Refresh known table ranges from the training source. Fail on unmapped definitions."""
import argparse
import ast
from pathlib import Path
import re

root = Path(__file__).resolve().parents[1]
source = (root / 'Train_noaug.py').read_text(encoding='utf8')
target = root / 'map/train_noaug_symbols.md'
nodes = {}
for n in ast.parse(source).body:
    if isinstance(n, (ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)):
        nodes[n.name] = n
    elif isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name):
        if n.targets[0].id in ('TESTSETS', 'HOST', 'ELOC_ARMS'):
            nodes[n.targets[0].id] = n
    elif isinstance(n, ast.If) and '__main__' in ast.get_source_segment(source, n.test):
        nodes['__main__'] = n
seen = set()
def row(match):
    names = re.findall(r'`(\w+)`', match[1])
    if seen.intersection(names):
        raise ValueError('Duplicate symbol row ' + match[1])
    seen.update(names)
    first, last = nodes[names[0]].lineno, nodes[names[-1]].end_lineno
    span = str(first) if first == last else f'{first}-{last}'
    return f'| {span} | {match[1]} |'
old = target.read_text(encoding='utf8')
new = re.sub(r'^\| [0-9, -]+ \| ([^|]+?) \|', row, old, flags=re.M)
if set(nodes) != seen:
    raise SystemExit('Add descriptions for ' + str(sorted(set(nodes)-seen)))
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--write', action='store_true')
if parser.parse_args().write:
    target.write_text(new, encoding='utf8')
elif new != old:
    raise SystemExit('Stale symbol ranges. Review with --write and git diff.')
print('Verified', len(seen), 'training symbols')
