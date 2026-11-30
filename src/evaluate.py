"""Evaluate on the held-out test split with fixed synthetic defects, against two baselines.

Baselines
  mirror : contralateral hemi-pelvis (already mirrored in prepare.py), translated to best fit
           the remaining bone, then used to fill the defect (the standard clinical approach).
  meanHU : shape from the model, HU = mean HU of the patient's remaining bone (density baseline).

Usage: python evaluate.py --data data_cubes --ckpt runs/exp1/best.pt --out runs/exp1/eval
"""
import argparse, csv, json
from pathlib import Path
import numpy as np
import torch
from scipy import ndimage
from common import hu_to_net
from train import Cases
from model import load_model, infer, get_device
from metrics import case_metrics

def mirror_fill(other_hip, other_ct, remaining, search=4):
    """Translate contralateral bone so it best overlaps the remaining bone (centroid + small search)."""
    c_t = np.argwhere(remaining).mean(0); c_o = np.argwhere(other_hip).mean(0)
    base = np.round(c_t - c_o).astype(int)
    best, best_s = -1, base
    sub = (slice(None, None, 2),) * 3
    for dx in range(-search, search + 1, 2):
        for dy in range(-search, search + 1, 2):
            for dz in range(-search, search + 1, 2):
                s = base + [dx, dy, dz]
                sh = ndimage.shift(other_hip.astype(np.uint8), s, order=0)
                score = (sh[sub] & remaining[sub]).sum()
                if score > best:
                    best, best_s = score, s
    hip_m = ndimage.shift(other_hip.astype(np.uint8), best_s, order=0).astype(bool)
    ct_m = ndimage.shift(other_ct, best_s, order=1, cval=-1000)
    return hip_m.astype(np.float32), ct_m

def summarize(rows, key):
    v = np.array([r[key] for r in rows], float)
    return float(np.nanmean(v)), float(np.nanstd(v))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data_cubes")
    ap.add_argument("--ckpt", default="runs/exp1/best.pt")
    ap.add_argument("--out", default="runs/exp1/eval")
    ap.add_argument("--split", default="test")
    ap.add_argument("--defects_per_case", type=int, default=3)
    a = ap.parse_args()

    device = get_device()
    model, ck = load_model(a.ckpt, device)
    data = Path(a.data); names = json.load(open(data / "split.json"))[a.split]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    rows = []
    for k in range(a.defects_per_case):
        ds = Cases([data / f"{n}.npz" for n in names], fixed_seed=50000 + 1000 * k)
        for i, n in enumerate(names):
            ct, hip, region, x_ct = ds.sample(i)
            prob, hu = infer(model, hu_to_net(x_ct), region, device)
            r = {"case": n, "defect_id": k, "method": "model"}; r.update(case_metrics(prob, hu, hip, ct, region, ds.spacing))
            rows.append(r)

            remaining = hip & ~region
            mhu = np.full_like(hu, ct[remaining].mean())
            r = {"case": n, "defect_id": k, "method": "meanHU"}; r.update(case_metrics(prob, mhu, hip, ct, region, ds.spacing))
            rows.append(r)

            sub, side = n.rsplit("_", 1)
            other = data / f"{sub}_{'right' if side == 'left' else 'left'}.npz"
            if other.exists():
                o = np.load(other)
                mp, mct = mirror_fill(o["hip"].astype(bool), o["ct"].astype(np.float32), remaining)
                r = {"case": n, "defect_id": k, "method": "mirror"}; r.update(case_metrics(mp, mct, hip, ct, region, ds.spacing))
                rows.append(r)

    with open(out / "per_case.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

    keys = ["implant_dice", "implant_hd95_mm", "volume_err_pct", "hu_mae", "hu_corr"]
    summary = {}
    for m in ("model", "mirror", "meanHU"):
        rr = [r for r in rows if r["method"] == m]
        if rr:
            summary[m] = {"n": len(rr), **{k: summarize(rr, k) for k in keys}}
    json.dump(summary, open(out / "summary.json", "w"), indent=1)

    print(f"{'method':8s} {'n':>4s} " + " ".join(f"{k:>18s}" for k in keys))
    for m, s in summary.items():
        print(f"{m:8s} {s['n']:4d} " + " ".join(f"{s[k][0]:9.3f}±{s[k][1]:<8.3f}" for k in keys))
    print("note: meanHU shares the model's shape, so only its HU columns are a baseline.")

if __name__ == "__main__":
    main()
