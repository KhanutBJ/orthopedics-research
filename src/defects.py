"""Synthetic defect generator (self-supervised training signal).

A defect *region* is a union of 1-3 random ellipsoids, biased towards the acetabulum
(where revision-THA defects occur). Inside the region, bone is replaced by soft tissue.
The model gets (CT with defect, region mask) and must restore bone shape + HU.
"""
import numpy as np

def ellipsoid(shape, c, r, rot):
    """Boolean ellipsoid; evaluated only inside its bounding box for speed."""
    out = np.zeros(shape, bool)
    R = int(np.ceil(r.max())) + 1
    lo = np.maximum(np.floor(c).astype(int) - R, 0)
    hi = np.minimum(np.floor(c).astype(int) + R + 1, shape)
    if np.any(hi <= lo):
        return out
    g = np.stack(np.meshgrid(*[np.arange(a, b) for a, b in zip(lo, hi)], indexing="ij"), -1) - c
    g = g @ rot.T
    out[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = ((g / r) ** 2).sum(-1) <= 1.0
    return out

def random_rotation(rng):
    q = rng.normal(size=4); q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])

def make_region(hip, acet, rng, spacing=2.0, p_acet=0.7, r_mm=(10, 32), min_bone=300, tries=20):
    bone_idx = np.argwhere(hip)
    for _ in range(tries):
        region = np.zeros(hip.shape, bool)
        for _ in range(rng.integers(1, 4)):
            if acet[0] >= 0 and rng.random() < p_acet:
                c = acet + rng.normal(0, 8 / spacing, 3)
            else:
                c = bone_idx[rng.integers(len(bone_idx))].astype(float)
            r = rng.uniform(*r_mm, 3) / spacing
            region |= ellipsoid(hip.shape, c, r, random_rotation(rng))
        if (region & hip).sum() >= min_bone:
            return region
    return region

def apply_defect(ct_hu, hip, region, rng):
    """Bone voxels inside the region become soft tissue (~0-60 HU + noise)."""
    x = ct_hu.copy()
    rm = region & hip
    x[rm] = rng.uniform(0, 60) + rng.normal(0, 15, rm.sum())
    return x
