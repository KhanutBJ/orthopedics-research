"""Image-based statistical shape model (SSM) baseline for defect completion.

The classical approach for pelvic defect reconstruction: PCA over binary bone volumes of healthy
training hemi-pelves, then fit the mode coefficients to the bone that remains outside the defect
(regularised least squares) and read off the reconstruction inside it.

build: python ssm.py --data data_cubes --out ssm.npz --modes 60
"""
import argparse, json
from pathlib import Path
import numpy as np

DS = 2

def down(m):
    s = m.shape[0] // DS
    return m[:s * DS, :s * DS, :s * DS].reshape(s, DS, s, DS, s, DS).mean((1, 3, 5)).astype(np.float32)

def up(v, size):
    out = np.repeat(np.repeat(np.repeat(v, DS, 0), DS, 1), DS, 2)
    pad = size - out.shape[0]
    return np.pad(out, ((0, pad),) * 3) if pad > 0 else out

def build(files, modes):
    X = np.stack([down(np.load(f)["hip"].astype(np.float32)).ravel() for f in files])
    mean = X.mean(0); Xc = X - mean
    G = Xc @ Xc.T
    w, V = np.linalg.eigh(G); idx = np.argsort(w)[::-1][:modes]
    w, V = w[idx], V[:, idx]
    U = (Xc.T @ V) / np.sqrt(np.maximum(w, 1e-8))
    sd = np.sqrt(np.maximum(w, 1e-8) / max(len(files) - 1, 1))
    return mean.astype(np.float32), U.astype(np.float32), sd.astype(np.float32)

class SSM:
    def __init__(self, path):
        d = np.load(path); self.mean, self.U, self.sd = d["mean"], d["U"], d["sd"]
        self.s = round(len(self.mean) ** (1 / 3))

    def complete(self, hip_remaining, region, size, lam=1.0):
        """Fit modes to voxels outside the (down-sampled) region; return full-size bone probability."""
        obs = down((~region).astype(np.float32)).ravel() > 0.99
        x = down(hip_remaining.astype(np.float32)).ravel()
        Uo = self.U[obs]; r = x[obs] - self.mean[obs]
        A = Uo.T @ Uo + lam * np.diag(1.0 / self.sd ** 2)
        c = np.linalg.solve(A, Uo.T @ r)
        rec = np.clip(self.mean + self.U @ c, 0, 1).reshape(self.s, self.s, self.s)
        return up(rec, size)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data_cubes"); ap.add_argument("--out", default="ssm.npz")
    ap.add_argument("--modes", type=int, default=60)
    a = ap.parse_args()
    data = Path(a.data); names = json.load(open(data / "split.json"))["train"]
    mean, U, sd = build([data / f"{n}.npz" for n in names], min(a.modes, len(names) - 1))
    np.savez(a.out, mean=mean, U=U, sd=sd); print("SSM modes:", U.shape, "from", len(names), "shapes")

if __name__ == "__main__":
    main()
