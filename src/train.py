"""Self-supervised training: random synthetic defects -> restore bone shape + HU.

Usage: python train.py --data data_cubes --out runs/exp1 --epochs 200
"""
import argparse, json, os, time
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from common import hu_to_net
from defects import make_region, apply_defect
from model import UNet3D, infer, get_device
from metrics import case_metrics

class Cases(Dataset):
    def __init__(self, files, fixed_seed=None, aug=False):
        self.files, self.fixed_seed, self.aug = files, fixed_seed, aug

    def __len__(self):
        return len(self.files)

    def sample(self, i):
        d = np.load(self.files[i])
        ct = d["ct"].astype(np.float32); hip = d["hip"].astype(bool); acet = d["acet"]
        self.spacing = float(d["spacing"]) if "spacing" in d else 2.0
        rng = np.random.default_rng(None if self.fixed_seed is None else self.fixed_seed + i)
        if self.aug:
            ct = ct * rng.uniform(0.95, 1.05) + rng.uniform(-20, 20)
        region = make_region(hip, acet, rng, spacing=self.spacing)
        x_ct = apply_defect(ct, hip, region, rng)
        return ct, hip, region, x_ct

    def __getitem__(self, i):
        ct, hip, region, x_ct = self.sample(i)
        x = np.stack([hu_to_net(x_ct), region.astype(np.float32)])
        return (torch.from_numpy(x), torch.from_numpy(hip.astype(np.float32))[None],
                torch.from_numpy(hu_to_net(ct))[None], torch.from_numpy(region.astype(np.float32))[None])

def loss_fn(y, bone, hu, region):
    logit, hu_p = y[:, :1], y[:, 1:]
    w = 1.0 + 9.0 * region
    l_bce = F.binary_cross_entropy_with_logits(logit, bone, weight=w)
    p = torch.sigmoid(logit) * region; t = bone * region
    l_dice = 1 - (2 * (p * t).sum() + 1) / (p.sum() + t.sum() + 1)
    m_in, m_out = bone * region, bone * (1 - region)
    l_hu = (torch.abs(hu_p - hu) * (m_in + 0.1 * m_out)).sum() / (m_in + 0.1 * m_out).sum().clamp(min=1)
    return l_bce + l_dice + 2.0 * l_hu, (l_bce.item(), l_dice.item(), l_hu.item())

def validate(model, ds, device):
    model.eval(); res = []
    for i in range(len(ds)):
        ct, hip, region, x_ct = ds.sample(i)
        prob, hu = infer(model, hu_to_net(x_ct), region, device)
        res.append(case_metrics(prob, hu, hip, ct, region, ds.spacing))
    model.train()
    return {k: float(np.nanmean([r[k] for r in res])) for k in res[0]}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data_cubes")
    ap.add_argument("--out", default="runs/exp1")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--base", type=int, default=16)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--val_every", type=int, default=5)
    a = ap.parse_args()

    device = get_device()
    data = Path(a.data); split = json.load(open(data / "split.json"))
    tr = Cases([data / f"{n}.npz" for n in split["train"]], aug=True)
    va = Cases([data / f"{n}.npz" for n in split["val"]], fixed_seed=1000)
    dl = DataLoader(tr, a.bs, shuffle=True, num_workers=a.workers, drop_last=len(tr) >= a.bs,
                    persistent_workers=a.workers > 0)

    cfg = {"base": a.base}
    d0 = np.load(tr.files[0])
    geom = {"spacing": float(d0["spacing"]) if "spacing" in d0 else 2.0, "size": int(d0["ct"].shape[0])}
    model = UNet3D(**cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    best, log = -1.0, []
    print(f"device={device} train={len(tr)} val={len(va)}")

    for ep in range(1, a.epochs + 1):
        t0, parts = time.time(), []
        for x, bone, hu, region in dl:
            x, bone, hu, region = (t.to(device) for t in (x, bone, hu, region))
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                y = model(x)
            loss, p = loss_fn(y.float(), bone, hu, region)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            parts.append(p)
        sched.step()
        rec = {"epoch": ep, "bce": np.mean([p[0] for p in parts]), "dice_loss": np.mean([p[1] for p in parts]),
               "hu_l1": np.mean([p[2] for p in parts]), "sec": round(time.time() - t0, 1)}
        if ep % a.val_every == 0 or ep == a.epochs:
            v = validate(model, va, device); rec.update({f"val_{k}": v[k] for k in v})
            if v["implant_dice"] > best:
                best = v["implant_dice"]
                torch.save({"model": model.state_dict(), "cfg": cfg, "geom": geom, "epoch": ep, "val": v}, out / "best.pt")
        torch.save({"model": model.state_dict(), "cfg": cfg, "geom": geom, "epoch": ep}, out / "last.pt")
        log.append(rec); json.dump(log, open(out / "log.json", "w"), indent=1)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}, flush=True)
    print("best val implant dice:", best)

if __name__ == "__main__":
    main()
