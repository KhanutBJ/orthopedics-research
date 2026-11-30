"""Evaluation metrics for the defect region."""
import numpy as np
from scipy import ndimage

def dice(a, b):
    a, b = a.astype(bool), b.astype(bool)
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else 2.0 * (a & b).sum() / s

def surface(m):
    return m & ~ndimage.binary_erosion(m)

def hd95_mm(a, b, spacing=2.0):
    """95th-percentile symmetric surface distance in mm."""
    a, b = a.astype(bool), b.astype(bool)
    if a.sum() == 0 or b.sum() == 0:
        return float("nan")
    sa, sb = surface(a), surface(b)
    da = ndimage.distance_transform_edt(~sb, sampling=spacing)[sa]
    db = ndimage.distance_transform_edt(~sa, sampling=spacing)[sb]
    return float(np.percentile(np.concatenate([da, db]), 95))

def implant_from(bone_pred, region, remaining_bone):
    """Implant = predicted bone inside the defect region that is not already there."""
    return bone_pred & region & ~remaining_bone

def case_metrics(prob, hu_pred, hip, ct_hu, region, spacing=2.0, thr=0.5):
    remaining = hip & ~region
    true_imp = hip & region
    pred_imp = implant_from(prob > thr, region, remaining)
    both = true_imp & pred_imp
    return {
        "implant_dice": dice(pred_imp, true_imp),
        "implant_hd95_mm": hd95_mm(pred_imp, true_imp, spacing),
        "volume_err_pct": 100.0 * (pred_imp.sum() - true_imp.sum()) / max(true_imp.sum(), 1),

        "hu_mae": float(np.abs(hu_pred[both] - ct_hu[both]).mean()) if both.any() else float("nan"),
        "hu_corr": float(np.corrcoef(hu_pred[both], ct_hu[both])[0, 1]) if both.sum() > 10 else float("nan"),
        "defect_voxels": int(true_imp.sum()),
    }
