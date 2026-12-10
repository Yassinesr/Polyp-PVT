"""Compact comparison of source-validation probe outputs."""
import argparse
import json
from pathlib import Path
import numpy as np

def main():
    p=argparse.ArgumentParser()
    p.add_argument('files', nargs='+')
    a=p.parse_args()
    reference=None
    for f in a.files:
        data=json.loads(Path(f).read_text())
        keys={(r['image'],r['condition']):(r['area'],r['contrast']) for r in data['per_image']}
        if reference is None:
            reference=keys
        elif reference!=keys:
            raise SystemExit('Unmatched validation samples: '+f)
        print('\n'+f+' | '+data['checkpoint_sha256'][:12])
        for group, conditions in data['summary'].items():
            if not conditions:
                continue
            print('\n'+group+' (n='+str(conditions['clean']['n'])+')')
            print('condition            dice     delta    worst    fusion   oracle+  sharedFN  repairFN  sharedErr')
            for c,m in conditions.items():
                shared=m['shared_fraction_of_upright_errors']
                vals=[m['upright'],m['upright_delta_vs_clean'],m['worst_view'],m['mean_fusion'],
                      m['oracle_gain'],m['shared_fn'],m['recoverable_fn']]
                print(f'{c:20s}'+' '.join(f'{100*v:8.2f}' for v in vals)+
                      ('     n/a' if shared is None else f'{100*shared:10.2f}'))
        # Paired image-level spread, not a significance claim (video clusters may correlate).
        rows=data['per_image']
        clean={r['image']:r['upright'] for r in rows if r['condition']=='clean'}
        print('\nPaired Dice change quartiles (percentage points):')
        for c in data['summary']['all']:
            if c=='clean':
                continue
            d=[100*(r['upright']-clean[r['image']]) for r in rows if r['condition']==c]
            print(c, np.quantile(d,[.25,.5,.75]).round(2).tolist())
if __name__=='__main__':
    main()
