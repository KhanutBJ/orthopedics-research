"""Fully automatic (prompt-free) completion.

Input  : [CT with defect, retained-bone mask]  (retained bone = what a segmenter finds on the defective scan)
Output : [complete-bone logit, HU]             (no box, no clicks, no defect mask)
Implant = predicted bone that is not already retained.

Usage: python auto.py --data DATA --out RUN --epochs 100 [--lam_int 1.0]
"""
import argparse, json, time
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from torch.utils.data import DataLoader
from common import hu_to_net
from model import UNet3D, get_device
from metrics import dice, hd95_mm
from sil import sil_loss, interface_metrics
from train import Cases

class AutoCases(Cases):
    def __getitem__(self, i):
        ct, hip, region, x_ct = self.sample(i)
        retained = (hip & ~region).astype(np.float32)
        x = np.stack([hu_to_net(x_ct), retained])
        return (torch.from_numpy(x), torch.from_numpy(hip.astype(np.float32))[None],
                torch.from_numpy(hu_to_net(ct))[None], torch.from_numpy(region.astype(np.float32))[None])

def loss_fn(y, bone, hu, region, retained, ct_in):
    logit, hu_p = y[:, :1], y[:, 1:]
    hardneg = ((ct_in > 0.15) & (bone < 0.5)).float()
    l_bce = F.binary_cross_entropy_with_logits(logit, bone, weight=1.0 + 9.0 * region + 4.0 * hardneg)
    near = F.max_pool3d(region, 17, 1, 8)
    cand = (1 - retained) * near
    p = torch.sigmoid(logit) * cand; t = bone * cand
    l_dice = 1 - (2 * (p * t).sum() + 1) / (p.sum() + t.sum() + 1)
    m_in, m_out = bone * region, bone * (1 - region)
    w = m_in + 0.1 * m_out
    l_hu = (torch.abs(hu_p - hu) * w).sum() / w.sum().clamp(min=1)
    return l_bce + l_dice + 2.0 * l_hu, (l_bce.item(), l_dice.item(), l_hu.item())

@torch.no_grad()
def infer_auto(model, ct_net, retained, device):
    x = torch.from_numpy(np.stack([ct_net, retained.astype(np.float32)]))[None].to(device)
    with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
        y = model(x).float()
    return torch.sigmoid(y[0, 0]).cpu().numpy(), (y[0, 1] * 1000.0).cpu().numpy()

def auto_metrics(prob, hu, hip, ct, region, spacing=2.0, restrict=None, thr=0.5):
    """restrict=None: mask-free (any non-retained voxel may be implant). restrict=region: method was given the mask."""
    retained = hip & ~region; true_imp = hip & region
    pred_imp = (prob > thr) & ~retained
    if restrict is not None: pred_imp &= restrict
    both = true_imp & pred_imp
    m = {"implant_dice": dice(pred_imp, true_imp), "implant_hd95_mm": hd95_mm(pred_imp, true_imp, spacing),
         "volume_err_pct": 100.0 * (pred_imp.sum() - true_imp.sum()) / max(true_imp.sum(), 1),
         "leak_pct": 100.0 * (pred_imp & ~region).sum() / max(true_imp.sum(), 1),
         "hu_mae": float(np.abs(hu[both] - ct[both]).mean()) if both.any() else float("nan"),
         "hu_corr": float(np.corrcoef(hu[both], ct[both])[0, 1]) if both.sum() > 10 else float("nan")}
    m.update(interface_metrics(prob, hu, hip, ct, region, np.ones_like(region) if restrict is None else restrict, thr))
    return m

def validate(model, ds, device):
    model.eval(); res = []
    for i in range(len(ds)):
        ct, hip, region, x_ct = ds.sample(i)
        prob, hu = infer_auto(model, hu_to_net(x_ct), hip & ~region, device)
        res.append(auto_metrics(prob, hu, hip, ct, region, ds.spacing))
    model.train()
    return {k: float(np.nanmean([r[k] for r in res])) for k in res[0]}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=100); ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--base", type=int, default=24)
    ap.add_argument("--workers", type=int, default=2); ap.add_argument("--val_every", type=int, default=5)
    ap.add_argument("--init", default=None, help="checkpoint to fine-tune from"); ap.add_argument("--lam_int", type=float, default=0.0); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(); torch.manual_seed(a.seed); np.random.seed(a.seed)
    device = get_device(); data = Path(a.data); split = json.load(open(data / "split.json"))
    tr = AutoCases([data / f"{n}.npz" for n in split["train"]], aug=True)
    va = AutoCases([data / f"{n}.npz" for n in split["val"]], fixed_seed=1000)
    dl = DataLoader(tr, a.bs, shuffle=True, num_workers=a.workers, drop_last=True, persistent_workers=a.workers > 0)
    cfg = {"base": a.base}; model = UNet3D(**cfg).to(device)
    if a.init: model.load_state_dict(torch.load(a.init, map_location=device, weights_only=False)["model"])
    opt = torch.optim.AdamW(model.parameters(), a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); best, log = -1.0, []
    print(f"device={device} train={len(tr)} val={len(va)} lam_int={a.lam_int}", flush=True)
    for ep in range(1, a.epochs + 1):
        t0, parts = time.time(), []
        for x, bone, hu, region in dl:
            x, bone, hu, region = (t.to(device) for t in (x, bone, hu, region))
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                y = model(x)
            y = y.float(); loss, p = loss_fn(y, bone, hu, region, x[:, 1:2], x[:, :1]); l_s = 0.0
            if a.lam_int > 0:
                s = sil_loss(y, hu, bone, region); loss = loss + a.lam_int * s; l_s = s.item()
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            parts.append(p + (l_s,))
        sched.step()
        rec = {"epoch": ep, "bce": float(np.mean([q[0] for q in parts])), "dice_loss": float(np.mean([q[1] for q in parts])),
               "hu_l1": float(np.mean([q[2] for q in parts])), "sil": float(np.mean([q[3] for q in parts])), "sec": round(time.time() - t0, 1)}
        if ep % a.val_every == 0 or ep == a.epochs:
            v = validate(model, va, device); rec.update({f"val_{k}": v[k] for k in v})
            if v["implant_dice"] > best:
                best = v["implant_dice"]
                torch.save({"model": model.state_dict(), "cfg": cfg, "epoch": ep, "val": v}, out / "best.pt")
        log.append(rec); json.dump(log, open(out / "log.json", "w"), indent=1)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}, flush=True)
    print("best val implant dice:", best)

if __name__ == "__main__":
    main()
