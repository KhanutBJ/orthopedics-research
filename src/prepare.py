"""Build hemi-pelvis cubes from the TotalSegmentator v2 dataset.

Expected layout (TotalSegmentator v2):
  ROOT/s0001/ct.nii.gz
  ROOT/s0001/segmentations/hip_left.nii.gz, hip_right.nii.gz, femur_left.nii.gz, femur_right.nii.gz

Right hips are mirrored to look like left hips, so the model sees one side only.
Output: OUT/<subject>_<side>.npz  (ct int16 HU, hip uint8, acet = acetabulum centre in cube voxels or -1)
        OUT/split.json             (subject-level train/val/test split)

Usage: python prepare.py --root /data/Totalsegmentator_dataset_v201 --out data_cubes
"""
import argparse, json, random, os
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import nibabel as nib
from common import load_canonical, crop_resample

def acetabulum_center(femur, spacing):
    """Femoral head centre ~ acetabulum centre: centroid of the top 40 mm of the femur."""
    if femur.sum() < 50:
        return np.array([-1, -1, -1])
    z = np.where(femur.any(axis=(0, 1)))[0]
    top = z.max()
    head = femur.copy()
    head[:, :, : max(top - int(40 / spacing), 0)] = False
    return np.argwhere(head).mean(0).round().astype(int)

def process_subject(args):
    s, a = args
    out = Path(a.out); seg = s / "segmentations"; ct_img = None; sides = []
    for side, flip in (("left", False), ("right", True)):
        try:
            hp = seg / f"hip_{side}.nii.gz"
            if not hp.exists():
                continue
            hip = np.asarray(load_canonical(hp).dataobj) > 0
            if hip.sum() < a.min_voxels:
                continue
            zs = np.where(hip.any(axis=(0, 1)))[0]
            if zs.min() == 0 or zs.max() == hip.shape[2] - 1:
                continue
            if ct_img is None:
                ct_img = load_canonical(s / "ct.nii.gz")
            fp = seg / f"femur_{side}.nii.gz"
            femur = np.asarray(load_canonical(fp).dataobj) > 0 if fp.exists() else np.zeros_like(hip)
            res = crop_resample(ct_img, {"hip": hip, "femur": femur}, hip,
                                spacing=a.spacing, size=a.size, flip=flip, margin_mm=a.margin)
            if res is None:
                continue
            cube, aff = res
            acet = acetabulum_center(cube["femur"], a.spacing)
            np.savez_compressed(out / f"{s.name}_{side}.npz",
                                ct=np.clip(cube["ct"], -1024, 3000).astype(np.int16),
                                hip=cube["hip"].astype(np.uint8), acet=acet, affine=aff, spacing=a.spacing)
            sides.append(f"{s.name}_{side}")
        except Exception as e:
            print("error", s.name, side, e)
    return s.name, sides

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="data_cubes")
    ap.add_argument("--spacing", type=float, default=2.0)
    ap.add_argument("--size", type=int, default=144)
    ap.add_argument("--margin", type=float, default=8.0)
    ap.add_argument("--min_voxels", type=int, default=20000, help="skip partial hips (original voxels)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    subjects = sorted(p for p in Path(a.root).iterdir() if (p / "ct.nii.gz").exists())
    global ARGS; ARGS = a
    kept = {}
    with Pool(max(1, os.cpu_count())) as pool:
        for name, sides in pool.imap_unordered(process_subject, [(s, a) for s in subjects], chunksize=2):
            if sides: kept[name] = sides
    print(f"kept {sum(len(v) for v in kept.values())} hemi-pelves from {len(kept)} of {len(subjects)} subjects")
    names = sorted(kept); random.Random(a.seed).shuffle(names)
    n = len(names); nv = max(1, int(0.1 * n)); nt = max(1, int(0.15 * n))
    split = {k: sum((kept[x] for x in v), []) for k, v in
             {"test": names[:nt], "val": names[nt:nt + nv], "train": names[nt + nv:]}.items()}
    json.dump(split, open(out / "split.json", "w"), indent=1)
    print({k: len(v) for k, v in split.items()}, "cases (subject-level split)")

if __name__ == "__main__":
    main()
