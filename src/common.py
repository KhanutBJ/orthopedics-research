"""Shared helpers: loading, cropping/resampling a hemi-pelvis into a fixed cube, and mapping back to world space."""
import numpy as np
import nibabel as nib
from scipy import ndimage

HU_MIN, HU_MAX = -200.0, 1800.0

def hu_to_net(hu):
    return (np.clip(hu, HU_MIN, HU_MAX) / 1000.0).astype(np.float32)

def net_to_hu(x):
    return x * 1000.0

def load_canonical(path):
    img = nib.as_closest_canonical(nib.load(str(path)))
    return img

def crop_resample(ct_img, mask_imgs, ref_mask, spacing=2.0, size=112, margin_mm=12.0, flip=False):
    """Crop around ref_mask, resample to isotropic `spacing`, center into a cube of `size`^3.

    Returns dict of arrays (cube space) and the 4x4 affine cube-index -> world mm.
    Returns None if the bone does not fit in the cube.
    """
    ref = np.asarray(ref_mask) > 0
    if ref.sum() == 0:
        return None
    vox = np.array(ct_img.header.get_zooms()[:3], dtype=float)
    idx = np.argwhere(ref)
    lo = np.maximum(idx.min(0) - np.ceil(margin_mm / vox).astype(int), 0)
    hi = np.minimum(idx.max(0) + np.ceil(margin_mm / vox).astype(int) + 1, ref.shape)
    sl = tuple(slice(a, b) for a, b in zip(lo, hi))
    zoom = vox / spacing

    ct = np.asarray(ct_img.dataobj, dtype=np.float32)[sl]
    ct = ndimage.zoom(ct, zoom, order=1, mode="nearest")
    out = {"ct": ct}
    for k, m in mask_imgs.items():
        m = (np.asarray(m)[sl] > 0).astype(np.float32)
        out[k] = ndimage.zoom(m, zoom, order=1) > 0.5

    shp = np.array(ct.shape)
    if np.any(shp > size):
        return None
    off = (size - shp) // 2
    cube = {}
    for k, a in out.items():
        fill = -1000.0 if k == "ct" else 0
        c = np.full((size,) * 3, fill, dtype=a.dtype)
        c[off[0]:off[0] + shp[0], off[1]:off[1] + shp[1], off[2]:off[2] + shp[2]] = a
        if flip:
            c = c[::-1].copy()
        cube[k] = c

    A = ct_img.affine
    F = np.eye(4)
    if flip:
        F[0, 0], F[0, 3] = -1, size - 1
    T_off = np.eye(4); T_off[:3, 3] = -off
    S = np.eye(4); S[:3, :3] = np.diag(1.0 / zoom)
    T_lo = np.eye(4); T_lo[:3, 3] = lo
    cube_affine = A @ T_lo @ S @ T_off @ F
    return cube, cube_affine

def save_nifti(arr, affine, path):
    nib.save(nib.Nifti1Image(np.asarray(arr), affine), str(path))
