"""Small 3D U-Net. In: [CT with defect, region mask]. Out: [bone logit, HU (scaled /1000)]."""
import torch
import torch.nn as nn

def get_device():
    import torch
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

def block(ci, co):
    return nn.Sequential(
        nn.Conv3d(ci, co, 3, padding=1, bias=False), nn.InstanceNorm3d(co, affine=True), nn.LeakyReLU(0.01, True),
        nn.Conv3d(co, co, 3, padding=1, bias=False), nn.InstanceNorm3d(co, affine=True), nn.LeakyReLU(0.01, True))

class UNet3D(nn.Module):
    def __init__(self, cin=2, cout=2, base=16, levels=4):
        super().__init__()
        ch = [base * 2 ** i for i in range(levels)]
        self.enc = nn.ModuleList([block(cin if i == 0 else ch[i - 1], ch[i]) for i in range(levels)])
        self.pool = nn.MaxPool3d(2)
        self.bott = block(ch[-1], ch[-1] * 2)
        self.up = nn.ModuleList([nn.ConvTranspose3d(ch[i] * 2, ch[i], 2, 2) for i in reversed(range(levels))])
        self.dec = nn.ModuleList([block(ch[i] * 2, ch[i]) for i in reversed(range(levels))])
        self.head = nn.Conv3d(ch[0], cout, 1)

    def forward(self, x):
        skips = []
        for e in self.enc:
            x = e(x); skips.append(x); x = self.pool(x)
        x = self.bott(x)
        for u, d, s in zip(self.up, self.dec, reversed(skips)):
            x = d(torch.cat([u(x), s], 1))
        return self.head(x)

@torch.no_grad()
def infer(model, ct_net, region, device):
    """ct_net: (D,H,W) float32 network-scaled CT with defect; region: (D,H,W) bool.
    Returns bone probability and HU (both numpy, cube space)."""
    import numpy as np
    x = torch.from_numpy(np.stack([ct_net, region.astype(np.float32)]))[None].to(device)
    with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
        y = model(x).float()
    prob = torch.sigmoid(y[0, 0]).cpu().numpy()
    hu = (y[0, 1] * 1000.0).cpu().numpy()
    return prob, hu

def load_model(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    m = UNet3D(**ck.get("cfg", {})).to(device)
    m.load_state_dict(ck["model"]); m.eval()
    return m, ck
