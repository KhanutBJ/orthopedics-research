"""Qualitative figure: truth vs prediction vs signed HU error. Usage: python fig_results.py DATA CKPT OUT [idx ...]"""
import sys, json
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
sys.path.insert(0, "/content/pelvis_inpaint"); sys.path.insert(0, ".")
from train import Cases
from common import hu_to_net
from model import load_model, get_device
from auto import infer_auto

plt.rcParams.update({"font.family": ["DM Sans","DejaVu Sans"], "font.size": 9})
INK = "#2B2B36"
PAST = LinearSegmentedColormap.from_list("past", ["#CFE5F7", "#CDEBDD", "#FBF1CB", "#FBD9C9", "#F5CFDB"])
DIV = LinearSegmentedColormap.from_list("div", ["#7FA8D6", "#EAF1F8", "#FFFFFF", "#FBE6EE", "#D9648D"])
data, ckpt, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True)
idxs = [int(a) for a in sys.argv[4:]] or [0, 3, 7]
names = json.load(open(data / "split.json"))["test"]; dev = get_device(); model, _ = load_model(ckpt, dev)
fig, axs = plt.subplots(len(idxs), 4, figsize=(10, 2.7 * len(idxs)))
axs = np.atleast_2d(axs)
for r, i in enumerate(idxs):
    ds = Cases([data / f"{names[i]}.npz"], fixed_seed=2000 + i); ct, hip, region, x_ct = ds.sample(0)
    ret = hip & ~region; prob, hu = infer_auto(model, hu_to_net(x_ct), ret, dev)
    true_imp = hip & region; pred = (prob > 0.5) & ~ret
    c = np.round(np.argwhere(true_imp).mean(0)).astype(int)
    sl = lambda a: np.rot90(a[:, c[1], :])
    both = true_imp & pred
    d = np.where(both, hu - ct, np.nan)
    bg = lambda ax: (ax.imshow(sl(ct), cmap="gray", vmin=-150, vmax=700), ax.axis("off"))
    ax = axs[r, 0]; bg(ax); ax.imshow(sl(x_ct), cmap="gray", vmin=-150, vmax=700); ax.set_title("input (defect, mask unknown)" if r == 0 else "", fontsize=9, color=INK)
    ax = axs[r, 1]; bg(ax); ax.imshow(np.ma.masked_where(~sl(true_imp), sl(ct)), cmap=PAST, vmin=0, vmax=600); ax.set_title("truth: missing bone, HU" if r == 0 else "", fontsize=9, color=INK)
    ax = axs[r, 2]; bg(ax); ax.imshow(np.ma.masked_where(~sl(pred), sl(hu)), cmap=PAST, vmin=0, vmax=600); ax.set_title("prediction" if r == 0 else "", fontsize=9, color=INK)
    ax = axs[r, 3]; bg(ax); im = ax.imshow(np.ma.masked_invalid(sl(d)), cmap=DIV, vmin=-300, vmax=300); ax.set_title("HU error (pred - truth)" if r == 0 else "", fontsize=9, color=INK)
    ax.contour(sl(true_imp).astype(float), [0.5], colors="#2B2B36", linewidths=0.8, linestyles="--")
    axs[r, 0].text(-0.02, 0.5, f"case {i}", transform=axs[r, 0].transAxes, rotation=90, va="center", ha="right", fontsize=8, color="#6E6D7D")
cb = fig.colorbar(im, ax=axs[:, 3], fraction=0.04, pad=0.02); cb.set_label("HU", color="#6E6D7D"); cb.outline.set_visible(False)
fig.savefig(out / "E_qualitative.png", dpi=100, facecolor="white", bbox_inches="tight"); print("saved")
