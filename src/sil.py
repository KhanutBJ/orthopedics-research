"""Stiffness-Interface Loss (SIL).

Relative bone modulus is a power law of density, E ~ rho^1.49 (Morgan et al. 2003 trabecular fit), with rho
proxied by the normalised HU channel. The loss acts only in a shell around the defect boundary, where the
implant meets real bone: it penalises (a) the log-modulus error and (b) the error in the local stiffness
gradient magnitude, i.e. an artificial stiffness step or an over-smoothed seam (a stress-shielding proxy).
Everything is differentiable, so no finite-element solve is needed.
"""
import numpy as np, torch, torch.nn.functional as F
from scipy import ndimage

EPS, POW, R = 1e-3, 1.49, 3

def modulus_t(h):
    return h.clamp(min=0.05) ** POW

def band_t(region, r=R):
    k = 2 * r + 1
    return (F.max_pool3d(region, k, 1, r) + F.max_pool3d(-region, k, 1, r)).clamp(0, 1)

def gmag_t(f):
    gx = f[:, :, 1:, :-1, :-1] - f[:, :, :-1, :-1, :-1]
    gy = f[:, :, :-1, 1:, :-1] - f[:, :, :-1, :-1, :-1]
    gz = f[:, :, :-1, :-1, 1:] - f[:, :, :-1, :-1, :-1]
    return torch.sqrt(gx ** 2 + gy ** 2 + gz ** 2 + 1e-8)

def sil_loss(y, hu_true_net, bone_true, region):
    prob, hu_p = torch.sigmoid(y[:, :1]), y[:, 1:]
    e_true = bone_true * modulus_t(hu_true_net) + (1 - bone_true) * EPS
    e_in = prob * modulus_t(hu_p) + (1 - prob) * EPS
    e_pred = region * e_in + (1 - region) * e_true
    lt, lp = torch.log(e_true + EPS), torch.log(e_pred + EPS)
    band = band_t(region)
    w_in = band * region
    l_e = (torch.abs(lp - lt) * w_in).sum() / w_in.sum().clamp(min=1)
    bc = band[:, :, :-1, :-1, :-1]
    l_j = (torch.abs(gmag_t(lp) - gmag_t(lt)) * bc).sum() / bc.sum().clamp(min=1)
    return l_e + l_j

def _mod(hu):
    return np.clip(hu / 1000.0, 0.05, 1.8) ** POW

def interface_metrics(prob, hu_pred, hip, ct, region, pred_region, thr=0.5, r=R):
    """Stiffness consistency at the bone-implant seam, using HU in real units."""
    pred_bone = (prob > thr) & pred_region
    e_true = np.where(hip, _mod(ct), EPS)
    e_pred = np.where(region, np.where(pred_bone, _mod(hu_pred), EPS), e_true)
    band = ndimage.binary_dilation(region, iterations=r) & ~ndimage.binary_erosion(region, iterations=r)
    inb = band & region
    lt, lp = np.log(e_true + EPS), np.log(e_pred + EPS)
    out = {"iface_logE_mae": float(np.abs(lp - lt)[inb].mean()) if inb.any() else float("nan")}
    g = lambda f: np.sqrt(sum(np.diff(f, axis=a, append=f.take([-1], axis=a)) ** 2 for a in range(3)))
    out["iface_jump_err"] = float(np.abs(g(lp) - g(lt))[band].mean()) if band.any() else float("nan")
    both = inb & hip & pred_bone
    out["iface_mod_err_pct"] = float(np.median(np.abs(e_pred[both] / e_true[both] - 1)) * 100) if both.any() else float("nan")
    return out
