"""SAM-style prompts for *generative* bone completion.

Channels fed to the network (all cube-sized):
  0 CT with defect (net-scaled)      1 box / region prompt (where to complete)
  2 positive clicks ("bone here")    3 negative clicks ("no bone here", e.g. space for cup/screws)
  4 previous prediction (bone prob, 0 on the first round)
Clicks are small balls (radius ~2 voxels). Corrective clicks are simulated like SAM/nnInteractive:
click at the centre of the largest error (false negative -> positive, false positive -> negative).
"""
import numpy as np
from scipy import ndimage

CLICK_R = 2

def ball(shape, c, r=CLICK_R):
    out = np.zeros(shape, bool)
    lo = np.maximum(np.array(c) - r, 0); hi = np.minimum(np.array(c) + r + 1, shape)
    g = np.stack(np.meshgrid(*[np.arange(a, b) for a, b in zip(lo, hi)], indexing="ij"), -1)
    out[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = ((g - c) ** 2).sum(-1) <= r * r
    return out

def box_of(region, pad=1):
    """Axis-aligned bounding box of the defect region (what a user would draw)."""
    idx = np.argwhere(region)
    lo = np.maximum(idx.min(0) - pad, 0); hi = np.minimum(idx.max(0) + pad + 1, region.shape)
    b = np.zeros_like(region); b[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = True
    return b

def random_click(mask, rng):
    idx = np.argwhere(mask)
    return None if len(idx) == 0 else idx[rng.integers(len(idx))]

def center_of_largest_error(err):
    """Point deepest inside the largest connected error component (standard click simulation)."""
    if not err.any():
        return None
    lab, n = ndimage.label(err)
    if n > 1:
        sizes = ndimage.sum(err, lab, range(1, n + 1)); err = lab == (np.argmax(sizes) + 1)
    d = ndimage.distance_transform_edt(np.pad(err, 1))[1:-1, 1:-1, 1:-1]
    return np.unravel_index(np.argmax(d), err.shape)

class PromptState:
    """Holds the prompts for one case and turns them into network channels."""

    def __init__(self, shape, prompt_region):
        self.prompt_region = prompt_region
        self.pos = np.zeros(shape, bool); self.neg = np.zeros(shape, bool)
        self.prev = np.zeros(shape, np.float32)
        self.n_clicks = 0

    def add(self, c, positive):
        (self.pos if positive else self.neg)[ball(self.pos.shape, c)] = True
        self.n_clicks += 1

    def channels(self, ct_net):
        return np.stack([ct_net, self.prompt_region.astype(np.float32), self.pos.astype(np.float32),
                         self.neg.astype(np.float32), self.prev]).astype(np.float32)

    def correct(self, prob, target, thr=0.5):
        """Add one corrective click from the current prediction. Returns False if nothing to fix."""
        pred = prob > thr
        fn = target & ~pred & self.prompt_region
        fp = pred & ~target & self.prompt_region
        use_fn = fn.sum() >= fp.sum()
        c = center_of_largest_error(fn if use_fn else fp)
        if c is None:
            c = center_of_largest_error(fp if use_fn else fn); use_fn = not use_fn
        if c is None:
            return False
        self.add(c, positive=use_fn)
        return True

def initial_prompt(hip, region, rng, p_box=0.5, max_pos=2, max_neg=1):
    """Training-time prompt: the defect region or its box, plus a few random clicks."""
    prompt_region = box_of(region) if rng.random() < p_box else region.copy()
    st = PromptState(hip.shape, prompt_region)
    missing = hip & region
    for _ in range(rng.integers(0, max_pos + 1)):
        c = random_click(missing, rng)
        if c is not None: st.add(c, True)
    for _ in range(rng.integers(0, max_neg + 1)):
        c = random_click(prompt_region & ~hip, rng)
        if c is not None: st.add(c, False)
    return st
