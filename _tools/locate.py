"""Find tracked paths from the Git index without reading file contents."""
import argparse
from pathlib import Path
import subprocess

def find(paths, term):
    term = term.casefold().strip()
    if not term:
        return []
    hits = []
    for path in paths:
        name = path.casefold()
        if term in name:
            base = name.rsplit('/',1)[-1]
            rank = 0 if name == term else 1 if base == term else 2 if term in base else 3
            hits.append((rank, len(path), path))
    return [p for _,_,p in sorted(hits)]

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('--all', action='store_true', help='include tracked datasets and model outputs')
    args = parser.parse_args()
    specs = [] if args.all else [':(exclude)'+p+'/**' for p in
                                 ('dataset','model_pth','result_map','pretrained_pth')]
    data = subprocess.check_output(['git','ls-files','-z','--',*specs],
                                   cwd=Path(__file__).resolve().parents[1])
    results = find(data.decode(errors='replace').split('\0'),args.name)
    if not results:
        raise SystemExit('No tracked match. Check the study manifest for local outputs.')
    print('\n'.join(results[:20]))
    if len(results)>20:
        print(f'{len(results)} matches. Narrow the path to see more.')
