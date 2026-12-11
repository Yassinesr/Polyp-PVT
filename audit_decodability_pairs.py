"""CPU-only retrospective audit of existing decodability and source evidence.
No model fitting, no new threshold search, no dataset changes.
Similarity flags are not confirmed duplicates or independent patient groups.
"""
import argparse
from collections import Counter, defaultdict
import csv
import html
import json
from pathlib import Path
import statistics

COMPARISONS=(
 ('backbone.layer3/full_linear','mean_view_logit'),
 ('backbone.layer3/pca32_linear','rfb3_1/pca32_linear'),
 ('backbone.layer3/pca32_mlp','rfb3_1/pca32_mlp'),
)
DIRECTIONS=('add','remove','add_far','remove_far')
COUNTS=('n','positives','recovered','damaged','edits')


def ratio(a,b):
    return a/b if b else None


def totals(rows):
    s={k:sum(r[k] for r in rows) for k in COUNTS}
    s.update(images=len(rows),prevalence=ratio(s['positives'],s['n']),
             precision=ratio(s['recovered'],s['edits']),
             recall=ratio(s['recovered'],s['positives']))
    return s


def analyze(rows):
    result={}
    for left,right in COMPARISONS:
        comparison={}
        for direction in DIRECTIONS:
            pairs=[(r['methods'][left][direction],r['methods'][right][direction]) for r in rows]
            for a,b in pairs:
                for k in ('n','positives','edits'):
                    if a[k]!=b[k]:
                        raise ValueError('Unmatched candidate population or budget')
            diffs=[100*(a['auc']-b['auc']) for a,b in pairs
                   if a['auc'] is not None and b['auc'] is not None]
            differences=[a['recovered']-b['recovered'] for a,b in pairs]
            def describe(d):
                return dict(n=len(d),mean=statistics.mean(d) if d else None,
                            median=statistics.median(d) if d else None,
                            wins=sum(x>1e-8 for x in d),losses=sum(x<-1e-8 for x in d),
                            ties=sum(abs(x)<=1e-8 for x in d))
            comparison[direction]=dict(auc_delta_pp=describe(diffs),
                recovered_delta_pixels=describe(differences),
                left_all=totals([a for a,b in pairs]),right_all=totals([b for a,b in pairs]),
                no_error_images=totals([a for a,b in pairs if not a['positives']]),
                left_error_images=totals([a for a,b in pairs if a['positives']]),
                right_error_images=totals([b for a,b in pairs if b['positives']]))
        result[left+' versus '+right]=comparison
    return result


def partition_role(p):
    if p in ('pixel_fit','region_fit'):
        return 'readout_fit'
    if p in ('base_fit','base_val'):
        return p
    return p


def source_path(p,name,split):
    root=Path('dataset/ValidationDataset') if p=='source_val' else split/p
    path=(root/'images'/name).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def audit_candidates(e,split,review):
    pairs=e['perceptual_candidates']
    raw=Counter()
    roles=Counter()
    suspect_dev=set()
    suspect_original_val=set()
    records=[]
    for distance,pa,na,pb,nb in pairs:
        raw[' / '.join(sorted((pa,pb)))]+=1
        roles[' / '.join(sorted((partition_role(pa),partition_role(pb))))]+=1
        for p,n,other in ((pa,na,pb),(pb,nb,pa)):
            if p=='development' and other in ('base_fit','base_val','pixel_fit','region_fit'):
                suspect_dev.add(Path(n).stem)
            if p=='source_val' and other!='source_val':
                suspect_original_val.add(n)
        records.append((distance,pa,na,pb,nb))
    # Local review only; keep all original pairs and no automatic exclusion.
    with (review/'candidate_review.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['distance','partition_a','image_a','partition_b','image_b','review_same_scene','confirmed_group','notes'])
        for r in records:
            w.writerow([*r,'','',''])
    doc=['<!doctype html><meta charset="utf-8"><title>Source pair review</title>',
         '<style>body{font:16px system-ui;max-width:1100px;margin:30px auto}article{border-top:1px solid #aaa;padding:18px 0}img{width:320px;height:240px;object-fit:contain;background:#eee}figure{display:inline-block;margin:8px}figcaption{max-width:320px;overflow-wrap:anywhere}</style>',
         '<h1>Perceptual similarity candidates</h1><p>Review visually, then record verified provenance in candidate_review.csv. Similarity alone does not prove patient identity. Do not remove examples or tune the model based on these flags.</p>']
    for i,(dist,pa,na,pb,nb) in enumerate(records,1):
        doc.append(f'<article><b>Pair {i} — hash distance {dist}</b><br>')
        for p,n in ((pa,na),(pb,nb)):
            uri=html.escape(source_path(p,n,split).as_uri(),quote=True)
            doc.append(f'<figure><img loading="lazy" src="{uri}"><figcaption>{html.escape(p+" / "+n)}</figcaption></figure>')
        doc.append('</article>')
    (review/'candidate_review.html').write_text('\n'.join(doc))
    return dict(pairs=len(pairs),partition_pairs=dict(sorted(raw.items())),
                role_pairs=dict(sorted(roles.items())),
                flagged_development_images=sorted(suspect_dev),
                flagged_original_validation_images=sorted(suspect_original_val),
                warning='Unverified perceptual candidates, not proof of leakage. Excluding flagged images is a descriptive sensitivity check only.')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',default='runs/failure_investigation')
    p.add_argument('--split',default='dataset/ERF_s1')
    a=p.parse_args()
    root=Path(a.root);split=Path(a.split)
    d=json.loads((root/'decodability.json').read_text())
    e=json.loads((root/'evidence.json').read_text())
    rows=d['per_image']
    if len(rows)!=d['n'] or len({Path(r['image']).stem for r in rows})!=len(rows):
        raise ValueError('Invalid development coverage')
    review=root/'paired_audit'
    review.mkdir(exist_ok=False)
    source=audit_candidates(e['source_audit'],split,review)
    flagged=set(source['flagged_development_images'])
    names={Path(r['image']).stem for r in rows}
    if not flagged<=names:
        raise ValueError('Flagged development identity missing from readout')
    retained=[r for r in rows if Path(r['image']).stem not in flagged]
    result=dict(source=source,all_images=analyze(rows),
                sensitivity_without_flagged=analyze(retained),
                n_all=len(rows),n_retained=len(retained),
                attention_dependency=e['evidence']['attention_dependency'],
                scope='Paired descriptive analysis, no independent significance or deployment claim. No-error-image conditional precision uses GT; not a deployable gate.')
    (review/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('Candidate pairs by role:',source['role_pairs'])
    print('Flagged development:',len(flagged),'/',len(rows))
    print('Flagged original validation:',len(source['flagged_original_validation_images']))
    print('Attention dependency:',result['attention_dependency'])
    for label,key in [('All images','all_images'),('Without flagged development images (sensitivity only)','sensitivity_without_flagged')]:
        print('\n'+label)
        for comp,dirs in result[key].items():
            print(comp)
            for name,v in dirs.items():
                print(name,'paired AUC delta pp',v['auc_delta_pp'],
                      'forced damage on no-error images',v['no_error_images']['damaged'],
                      'error-image precision L/R',v['left_error_images']['precision'],v['right_error_images']['precision'],
                      'recovered pixel delta',v['recovered_delta_pixels'])
    print('Local visual review:',review/'candidate_review.html')

if __name__=='__main__':
    main()
