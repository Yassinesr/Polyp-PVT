"""Dataset manifest, strict benchmark scoring, and ELOC screening gate."""
import argparse
import hashlib
import json
from pathlib import Path

SETS = ['CVC-300', 'CVC-ClinicDB', 'Kvasir', 'CVC-ColonDB', 'ETIS-LaribPolypDB']


def digest(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(1048576), b''):
            h.update(chunk)
    return h.hexdigest()


def pairs(root):
    root = Path(root)
    masks = root / 'masks'
    if not masks.is_dir():
        masks = root / 'gt'
    images = sorted(p for p in (root / 'images').iterdir() if p.suffix in ('.jpg', '.png'))
    targets = sorted(p for p in masks.iterdir() if p.suffix in ('.tif', '.png'))
    if not images or len(images) != len(targets) or any(a.stem != b.stem for a, b in zip(images, targets)):
        raise SystemExit('Unpaired or empty dataset: ' + str(root))
    if len({p.stem for p in images}) != len(images):
        raise SystemExit('Duplicate image stems: ' + str(root))
    return [(a.name, b.name, digest(a), digest(b)) for a, b in zip(images, targets)]


def manifest(args):
    result = {'train': pairs(args.train), 'validation': pairs(args.val)}
    if len(result['train']) != 1288:
        raise SystemExit('Expected 1288 training pairs')
    for name in SETS:
        result[name] = pairs(Path(args.test) / name)
    train_hash = {r[2] for r in result['train']}
    val_hash = {r[2] for r in result['validation']}
    if train_hash & val_hash:
        raise SystemExit('Exact image overlap between train and validation')
    for name in SETS:
        test_hash = {r[2] for r in result[name]}
        if (train_hash | val_hash) & test_hash:
            raise SystemExit('Exact image overlap with benchmark ' + name)
    Path(args.out).write_text(json.dumps(result, indent=2) + '\n')
    print('Dataset manifest PASS:', {k: len(v) for k, v in result.items()})


def score(args):
    import eval_dice as ev
    ev.set_thresholds('matlab')
    maps = Path(args.maps)
    for name in SETS:
        both, missing, extra = ev.list_images(args.test, str(maps.parent), maps.name, name)
        if not both or missing or extra:
            raise SystemExit(f'Incomplete benchmark {name}: missing={len(missing)}, extra={len(extra)}')
    result = ev.score_run(args.test, str(maps.parent), maps.name, SETS)
    if set(result) != set(SETS):
        raise SystemExit('Missing benchmark scores')
    data = {k: {'mDice': float(d), 'mIoU': float(i), 'n': n} for k, (d, i, n) in result.items()}
    data['mean'] = {m: sum(data[k][m] for k in SETS)/len(SETS) for m in ('mDice', 'mIoU')}
    Path(args.out).write_text(json.dumps(data, indent=2) + '\n')
    print(json.dumps(data, indent=2))


def gate(args):
    root = Path(args.root)
    def read(arm):
        d = root / arm
        if not (d / 'COMPLETE').is_file():
            raise SystemExit('Incomplete run: ' + arm)
        return json.loads((d / 'scores.json').read_text()), digest(d / 'manifest.json'), (d / 'recipe.txt').read_text()
    target, manifest_hash, recipe = read('A5')
    def compatible_recipe(a, b):
        if a == b:
            return True
        # The AMP smoke-only patch changes the initial scale for the discarded
        # one-batch smoke run, not full training. Preserve both true SHAs.
        import subprocess
        first, *rest_a = a.splitlines()
        second, *rest_b = b.splitlines()
        if rest_a != rest_b:
            return False
        def git(*args):
            return subprocess.check_output(['git', *args], text=True).strip()
        changed = set(git('diff', '--name-only', first, second).splitlines())
        if not changed <= {'Train_noaug.py', 'eloc_results.py'}:
            return False
        old = "'scaler': GradScaler() if opt.amp else None,"
        new = "'scaler': GradScaler(init_scale=1.0 if opt.smoke_steps else 65536.0) if opt.amp else None,"
        def normalized(ref):
            return git('show', ref + ':Train_noaug.py').replace(new, old)
        if normalized(first) != normalized(second):
            return False
        print('Compatible training recipe across smoke-only patch:', first, second)
        return True

    comparisons = {}
    for arm in args.against:
        other, mh, r = read(arm)
        if mh != manifest_hash or not compatible_recipe(r, recipe):
            raise SystemExit('Unmatched data or recipe: ' + arm)
        comparisons[arm] = {s: target[s]['mDice'] - other[s]['mDice'] for s in SETS}
    margins = {s: min(v[s] for v in comparisons.values()) for s in SETS}
    passed = all(v > 0 for v in margins.values()) and max(margins.values()) >= .01
    print(json.dumps({'delta_vs_each': comparisons, 'minimum_margin': margins, 'gate_pass': passed}, indent=2))
    return 0 if passed else 1


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)
    m = sub.add_parser('manifest')
    for key in ('train', 'val', 'test', 'out'):
        m.add_argument('--' + key, required=True)
    s = sub.add_parser('score')
    for key in ('maps', 'test', 'out'):
        s.add_argument('--' + key, required=True)
    g = sub.add_parser('gate')
    g.add_argument('--root', required=True)
    g.add_argument('--against', nargs='+', choices=['baseline', 'A3', 'A4'], default=['baseline'])
    a = p.parse_args()
    if a.cmd == 'manifest':
        manifest(a)
    elif a.cmd == 'score':
        score(a)
    else:
        raise SystemExit(gate(a))
