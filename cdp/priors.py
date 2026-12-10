import re
from pathlib import Path

import torch
from torch.hub import load_state_dict_from_url

from .mfoe.mfoe import MFoE

ROOT = Path(__file__).resolve().parents[1]
KAIR_URL = "https://github.com/cszn/KAIR/releases/download/v1.0/dncnn_{}.pth"


class KairDnCNN(torch.nn.Module):
    def __init__(self, level, device):
        super().__init__()
        sd = load_state_dict_from_url(KAIR_URL.format(level), map_location="cpu", file_name=f"dncnn_{level}.pth")
        idx = sorted({int(k.split(".")[1]) for k in sd})
        layers = []
        for i, j in enumerate(idx):
            w = sd[f"model.{j}.weight"]
            layers.append(torch.nn.Conv2d(w.shape[1], w.shape[0], w.shape[2], padding=w.shape[2] // 2, bias=True))
            if i < len(idx) - 1:
                layers.append(torch.nn.ReLU(inplace=True))
        self.model = torch.nn.Sequential(*layers)
        self.load_state_dict(sd, strict=True)
        self.to(device).eval()

    def forward(self, x, sigma=None):
        return x - self.model(x)


class DnCNNLadder(torch.nn.Module):
    def __init__(self, levels, device):
        super().__init__()
        self.levels = levels
        self.nets = torch.nn.ModuleDict({str(s): KairDnCNN(s, device) for s in levels})

    def forward(self, x, sigma):
        s = min(self.levels, key=lambda lv: abs(lv / 255 - float(sigma)))
        return self.nets[str(s)](x)


class TV(torch.nn.Module):
    def __init__(self):
        super().__init__()
        from deepinv.models import TVDenoiser

        self.base = TVDenoiser()

    def forward(self, x, sigma):
        return self.base(x, ths=float(sigma))


def load_mfoe(device):
    infos = torch.load(ROOT / "weights/MFoE_weights.pth", map_location="cpu", weights_only=True)
    config = infos["config"]
    model = MFoE(param_model=config["model_params"], param_multi_conv=config["multi_convolution"])
    model.load_state_dict(infos["state_dict"], strict=False)
    model = model.to(device).eval()
    with torch.no_grad():
        model.conv_layer.spectral_norm(mode="power_method", n_steps=500)
    return model


class MFoEGradientStep(torch.nn.Module):
    def __init__(self, device, step=1.0, inner=1):
        super().__init__()
        self.model = load_mfoe(device)
        self.step = step
        self.inner = inner

    @torch.no_grad()
    def forward(self, x, sigma):
        level = float(sigma) if not torch.is_tensor(sigma) else sigma.flatten()[0].item()
        s = torch.as_tensor(level, device=x.device, dtype=x.dtype).view(1, 1, 1, 1).expand(x.shape[0], 1, 1, 1)
        for _ in range(self.inner):
            grad, _ = self.model.grad_cost(x, s)
            x = x - self.step * grad / self.model.lip()
        self.model.clear_cache()
        return x


def gsdrunet(device):
    from deepinv.models.GSPnP import GSDRUNet
    from deepinv.models.utils import get_weights_url

    m = GSDRUNet(in_channels=1, out_channels=1, device=device)
    sd = load_state_dict_from_url(get_weights_url("gradientstep", "GSDRUNet_grayscale_torch.ckpt"),
                                  map_location=device, file_name="GSDRUNet_grayscale_torch.ckpt")
    if "state_dict" in sd:
        sd = sd["state_dict"]
    sd = {k: v for k, v in sd.items() if "PSNR" not in k}
    m.load_state_dict(sd, strict=True)
    m.detach = True
    return m


def build_denoiser(name, device):
    if name == "drunet":
        from deepinv.models import DRUNet

        return DRUNet(in_channels=1, out_channels=1, pretrained="download", device=device).eval()
    if name == "tv":
        return TV()
    if name == "bm3d":
        from deepinv.models import BM3D

        return BM3D(use_legacy=False, device=device)
    if name == "epll":
        from deepinv.models import EPLLDenoiser

        return EPLLDenoiser(channels=1, pretrained="download", device=device)
    if name == "dncnn":
        return DnCNNLadder([15, 25, 50], device)
    if name == "gsdrunet":
        return gsdrunet(device)
    if name.startswith("mfoe"):
        inner = int(m.group(1)) if (m := re.search(r"_i(\d+)", name)) else 1
        step = float(m.group(1)) if (m := re.search(r"_k([\d.]+)", name)) else 1.0
        return MFoEGradientStep(device, step=step, inner=inner)
    raise ValueError(name)
