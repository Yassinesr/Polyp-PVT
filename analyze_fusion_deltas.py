"""Read-only distribution audit for already-generated external multi-view results.

Does not load images, models, labels, or checkpoints. Does not change datasets,
thresholds, or predictions. Reports robust summaries of mean_fusion-upright.
"""
import argparse
import json
from pathlib import Path

import numpy as np

ARMS=("A6","hard","persistent","global","spatial")
SETS=("CVC-300","CVC-ClinicDB","Kvasir","CVC-ColonDB","ETIS-LaribPolypDB")
GROUPS={
    "all_five":SETS,
    "distinct_source":("CVC-300","CVC-ColonDB","ETIS-LaribPolypDB"),
    "same_source":("CVC-ClinicDB","Kvasir"),
}


def trimmed_mean(x, proportion=.10):
    x=np.sort(np.asarray(x,dtype=np.float64))
    k=int(np.floor(len(x)*proportion))
    if len(x)-2*k<=0:
        return float(np.mean(x))
    return float(np.mean(x[k:len(x)-k]))


def summarize(x):
    x=np.asarray(x,dtype=np.float64)
    pos=x[x>1e-12]
    neg=x[x< -1e-12]
    order=np.sort(x)
    k=min(5,len(order))
    top=order[-k:]
    bottom=order[:k]
    without_top5=float(np.mean(order[:-k])) if len(order)>k else None
    return {
        "n":int(len(x)),
        "mean_pp":float(100*x.mean()),
        "median_pp":float(100*np.median(x)),
        "trimmed10_mean_pp":100*trimmed_mean(x),
        "q10_pp":float(100*np.quantile(x,.10)),
        "q25_pp":float(100*np.quantile(x,.25)),
        "q75_pp":float(100*np.quantile(x,.75)),
        "q90_pp":float(100*np.quantile(x,.90)),
        "wins_pct":float(100*np.mean(x>1e-12)),
        "losses_pct":float(100*np.mean(x< -1e-12)),
        "ties_pct":float(100*np.mean(np.abs(x)<=1e-12)),
        "mean_positive_pp":float(100*pos.mean()) if len(pos) else None,
        "mean_negative_pp":float(100*neg.mean()) if len(neg) else None,
        "mean_without_top5_gains_pp":float(100*without_top5) if without_top5 is not None else None,
        "top5_gains_sum_pp":float(100*top.sum()),
        "bottom5_losses_sum_pp":float(100*bottom.sum()),
        "largest_gain_pp":float(100*x.max()),
        "largest_loss_pp":float(100*x.min()),
    }


def load(root):
    data={}
    for arm in ARMS:
        data[arm]={}
        for ds in SETS:
            p=root/arm/(ds+".json")
            if not p.is_file():
                raise FileNotFoundError(p)
            rows=json.loads(p.read_text())
            if not rows:
                raise ValueError("Empty result "+str(p))
            delta=np.array([r["mean_fusion"]-r["upright"] for r in rows],dtype=np.float64)
            if not np.isfinite(delta).all():
                raise ValueError("Nonfinite delta "+str(p))
            data[arm][ds]=(rows,delta)
    return data


def main(a):
    data=load(Path(a.root))
    report={"definition":"per-image normalized hard Dice at .5: mean_fusion minus upright",
            "trim":"10% two-sided trimmed mean; top/bottom five are influence diagnostics",
            "groups":{},"per_dataset":{}}
    print("PER-DATASET DISTRIBUTIONS (percentage points)")
    for arm in ARMS:
        report["per_dataset"][arm]={}
        print("\n"+arm)
        for ds in SETS:
            rows,x=data[arm][ds]
            s=summarize(x)
            report["per_dataset"][arm][ds]=s
            print(f"{ds:22s} mean={s['mean_pp']:+.3f} median={s['median_pp']:+.3f} "
                  f"trim10={s['trimmed10_mean_pp']:+.3f} "
                  f"q10/q90=[{s['q10_pp']:+.3f},{s['q90_pp']:+.3f}] "
                  f"wins/losses={s['wins_pct']:.1f}/{s['losses_pct']:.1f}% "
                  f"without_top5={s['mean_without_top5_gains_pp']:+.3f}")
    print("\nEQUAL-DATASET-WEIGHTED MACRO DISTRIBUTIONS")
    for arm in ARMS:
        report["groups"][arm]={}
        print("\n"+arm)
        for group, members in GROUPS.items():
            # Each dataset contributes equally to the macro mean; bootstrap and
            # point estimates must use the same estimand.
            by_dataset=[summarize(data[arm][ds][1]) for ds in members]
            x=np.array([s["mean_pp"] for s in by_dataset])
            med=np.array([s["median_pp"] for s in by_dataset])
            trim=np.array([s["trimmed10_mean_pp"] for s in by_dataset])
            wins=np.array([s["wins_pct"] for s in by_dataset])
            out=dict(mean_of_dataset_means_pp=float(x.mean()),
                     mean_of_dataset_medians_pp=float(med.mean()),
                     mean_of_dataset_trim10_pp=float(trim.mean()),
                     mean_of_dataset_win_pct=float(wins.mean()),
                     dataset_means_pp={ds:s["mean_pp"] for ds,s in zip(members,by_dataset)})
            report["groups"][arm][group]=out
            print(f"{group:18s} mean={out['mean_of_dataset_means_pp']:+.3f} "
                  f"median_macro={out['mean_of_dataset_medians_pp']:+.3f} "
                  f"trim10_macro={out['mean_of_dataset_trim10_pp']:+.3f} "
                  f"mean_win={out['mean_of_dataset_win_pct']:.1f}%")
    if a.out:
        p=Path(a.out)
        if p.exists():
            raise FileExistsError(p)
        p.parent.mkdir(parents=True,exist_ok=True)
        p.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
        print("\nWrote",p)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",default="runs/external_generalization_s1")
    p.add_argument("--out",default=None)
    main(p.parse_args())
