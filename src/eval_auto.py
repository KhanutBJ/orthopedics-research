"""Held-out comparison on identical synthetic defects: automatic models (no mask) vs baselines that are given the exact mask."""
import argparse, json, csv
from pathlib import Path
import numpy as np
from common import hu_to_net
from model import load_model, infer, get_device
from train import Cases
from auto import infer_auto, auto_metrics
from evaluate import mirror_fill
from ssm import SSM

KEYS = ["implant_dice", "implant_hd95_mm", "volume_err_pct", "leak_pct", "hu_mae", "hu_corr", "iface_logE_mae", "iface_jump_err"]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--auto", nargs="+", required=True, help="name=path")
    ap.add_argument("--mask_unet"); ap.add_argument("--ssm"); ap.add_argument("--n_defects", type=int, default=3)
    a = ap.parse_args(); device = get_device(); data = Path(a.data)
    names = json.load(open(data / "split.json"))["test"]; out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    autos = {s.split("=", 1)[0]: load_model(s.split("=", 1)[1], device)[0] for s in a.auto}
    mu = load_model(a.mask_unet, device)[0] if a.mask_unet else None
    ssm = SSM(a.ssm) if a.ssm else None
    rows = []
    for k in range(a.n_defects):
        ds = Cases([data / f"{n}.npz" for n in names], fixed_seed=2000 + 1000 * k)
        for i, n in enumerate(names):
            ct, hip, region, x_ct = ds.sample(i); x_net = hu_to_net(x_ct); ret = hip & ~region
            add = lambda meth, m: rows.append({"case": n, "defect": k, "method": meth, **m})
            for name, mdl in autos.items():
                p, h = infer_auto(mdl, x_net, ret, device); add(name, auto_metrics(p, h, hip, ct, region, ds.spacing))
            mean_hu = np.full(hip.shape, ct[ret].mean(), np.float32)
            if mu is not None:
                p, h = infer(mu, x_net, region, device)
                add("mask_unet", auto_metrics(p, h, hip, ct, region, ds.spacing, restrict=region))
                add("mean_hu", auto_metrics(p, mean_hu, hip, ct, region, ds.spacing, restrict=region))
            if ssm is not None:
                p = ssm.complete(ret.astype(np.float32), region, hip.shape[0])
                add("ssm", auto_metrics(p, mean_hu, hip, ct, region, ds.spacing, restrict=region))
            sub, side = n.rsplit("_", 1); other = data / f"{sub}_{'right' if side == 'left' else 'left'}.npz"
            if other.exists():
                o = np.load(other); mp, mct = mirror_fill(o["hip"].astype(bool), o["ct"].astype(np.float32), ret)
                add("mirror", auto_metrics(mp, mct, hip, ct, region, ds.spacing, restrict=region))
    with open(out / "per_case.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    summ = {}
    for m in dict.fromkeys(r["method"] for r in rows):
        rr = [r for r in rows if r["method"] == m]

        cases = sorted({r["case"] for r in rr})
        pc = {c: {k: float(np.nanmean([r[k] for r in rr if r["case"] == c])) for k in KEYS} for c in cases}
        summ[m] = {"n_cases": len(cases), **{k: [float(np.nanmean([pc[c][k] for c in cases])), float(np.nanstd([pc[c][k] for c in cases]))] for k in KEYS}}
    json.dump(summ, open(out / "summary.json", "w"), indent=1)
    for m, s in summ.items():
        print(f"{m:12s}", " ".join(f"{k}={s[k][0]:.3f}" for k in KEYS), flush=True)

if __name__ == "__main__":
    main()
