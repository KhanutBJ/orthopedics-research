"""Make tiny fake subjects in TotalSegmentator layout, only to smoke-test the pipeline end to end."""
import sys
from pathlib import Path
import numpy as np
import nibabel as nib
from scipy import ndimage


def ell(g, c, r):
    return ((((g - c) / r) ** 2).sum(-1)) <= 1


def subject(rng, shape=(200, 150, 170), sp=1.5):
    g = np.stack(np.meshgrid(*[np.arange(s) * sp for s in shape], indexing="ij"), -1)
    ct = np.full(shape, -1000.0, np.float32)
    body = ell(g, np.array([150, 112, 128]), np.array([140, 100, 140]))
    ct[body] = 40
    segs = {}
    for side, sx in (("left", 1), ("right", -1)):
        j = rng.uniform(0.9, 1.1, 3)
        cx = 150 + sx * 60
        wing = ell(g, np.array([cx + sx * 15, 112, 175]), np.array([12, 45, 50]) * j)
        acet_c = np.array([cx + sx * 25, 105, 120])
        cup = ell(g, acet_c, np.array([24, 24, 24]) * j[0]) & ~ell(g, acet_c, np.array([16, 16, 16]) * j[0])
        pubis = ell(g, np.array([cx - sx * 20, 80, 95]), np.array([30, 10, 15]) * j)
        hip = wing | cup | pubis
        femur = ell(g, acet_c + [sx * 2, 0, 0], np.array([15, 15, 15])) | (
            ell(g[..., :2], acet_c[:2] + [sx * 12, 0], np.array([9, 9])) & (g[..., 2] < acet_c[2]) & (g[..., 2] > 15))
        femur &= ~hip
        inner = ndimage.binary_erosion(hip, iterations=2)
        ct[hip] = 1100 + rng.normal(0, 80, hip.sum())
        ct[inner] = rng.uniform(150, 350) + rng.normal(0, 40, inner.sum())
        ct[femur] = 700
        segs[f"hip_{side}"] = hip; segs[f"femur_{side}"] = femur
    return ct, segs


def main(root, n=8):
    rng = np.random.default_rng(0)
    aff = np.diag([1.5, 1.5, 1.5, 1.0])
    for i in range(n):
        d = Path(root) / f"s{i:04d}"; (d / "segmentations").mkdir(parents=True, exist_ok=True)
        ct, segs = subject(rng)
        nib.save(nib.Nifti1Image(ct.astype(np.int16), aff), d / "ct.nii.gz")
        for k, m in segs.items():
            nib.save(nib.Nifti1Image(m.astype(np.uint8), aff), d / "segmentations" / f"{k}.nii.gz")
        print("wrote", d)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 8)
