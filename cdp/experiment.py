import json
import math
import time
from dataclasses import dataclass

import numpy as np
import torch
from scipy.ndimage import shift as nd_shift

from .algorithms import data_step, flip, unflip, RealImagPrior
from .physics import CodedDiffraction
from .priors import build_denoiser

GRID = 512


@dataclass
class Recipe:
    model: str = "drunet"
    half_range: float = 4.0
    sigma0: float = 2.0
    mult: float = 0.9995
    iters: int = 1900
    eta: float = 1.0
    lam_pow: float = 0.0
    lamb: float = 1e20
    noise_sub: float = 108.0
    flips: bool = False
    support_radius: int = 130
    center_radius: float = 6.0
    readout_every: int = 150
    seed: int = 0


FRAMEWORKS = {
    "RED": Recipe(eta=0.97, noise_sub=148.0),
    "PnP-HQS": Recipe(noise_sub=140.0),
    "ScorePrior": Recipe(lam_pow=0.25),
    "PnP-PGD": Recipe(iters=3000, lamb=3.0),
    "LSR": Recipe(model="gsdrunet"),
    "MFoE": Recipe(model="mfoe_i30_k2", half_range=1.0, sigma0=12.6, noise_sub=140.0),
    "Without prior": Recipe(eta=0.0, noise_sub=148.0),
}

TEST_SIGNALS = Recipe(sigma0=3.0, iters=2400, noise_sub=105.0, flips=True)

PATTERN_CHOICE = Recipe(sigma0=3.0, iters=1900, noise_sub=103.0, support_radius=120, readout_every=50)


def disk(radius, center=GRID / 2 - 0.5):
    yy, xx = torch.meshgrid(torch.arange(GRID), torch.arange(GRID), indexing="ij")
    return (torch.sqrt((xx - center) ** 2 + (yy - center) ** 2) <= radius).to(torch.float32)


def central_crop(a, size):
    h, w = a.shape
    return a[h // 2 - size // 2:h // 2 + size // 2, w // 2 - size // 2:w // 2 + size // 2]


def embed(signal):
    if signal.shape[0] > GRID:
        c = (signal.shape[0] - GRID) // 2
        signal = signal[c:c + GRID, c:c + GRID]
    full = np.zeros((GRID, GRID))
    s = signal.shape[0]
    o = GRID // 2 - s // 2
    full[o:o + s, o:o + s] = signal
    return full, slice(o, o + s)


def preprocess(frame, noise_sub, shift, center_radius):
    y = frame.astype(np.float64) - noise_sub
    y[y < 0] = 0
    y = nd_shift(y, shift=shift, order=3, mode="grid-wrap")
    y[y < 0] = 0
    yy, xx = np.mgrid[:GRID, :GRID]
    rr = np.sqrt((yy - GRID // 2) ** 2 + (xx - GRID // 2) ** 2)
    ring = (rr > center_radius) & (rr <= center_radius + 5)
    y[rr <= center_radius] = np.median(y[ring])
    return y


def global_phase(x, ref):
    inner = (x.conj() * ref).sum(dim=(-2, -1), keepdim=True)
    return inner / (inner.abs() + 1e-12) * x


def reconstruct(frame, signal, slm_phase, instrument_phase, shift, recipe, device):
    D = np.exp(1j * (central_crop(slm_phase, GRID) + instrument_phase))
    op = CodedDiffraction(GRID, GRID, 1, device, masks=[torch.from_numpy(D).unsqueeze(0).to(device).to(torch.complex64)])
    y = preprocess(frame, recipe.noise_sub, shift, recipe.center_radius)
    y = torch.from_numpy(y.copy()).unsqueeze(0).to(device).to(torch.float32)
    y = y / (y.norm() / op(torch.ones((1, 1, GRID, GRID), device=device, dtype=torch.complex64)).norm())

    gt, sl = embed(signal.astype(np.float64))
    support = disk(recipe.support_radius).to(device)
    x_true = torch.from_numpy(np.exp(1j * gt)).unsqueeze(0).unsqueeze(0).to(device).to(torch.complex64) * support
    mask = support.squeeze().cpu().numpy().astype(bool)[sl, sl]
    gt_crop = gt[sl, sl][mask]

    torch.manual_seed(recipe.seed)
    x = torch.randn((1, 1, GRID, GRID), device=device, dtype=torch.complex64)
    model = build_denoiser(recipe.model, device)
    if hasattr(model, "eval"):
        model.eval()
    prior = RealImagPrior(model, recipe.half_range, level="unit")
    sigma = recipe.sigma0
    best = (0, None, np.inf)
    t0 = time.time()
    for i in range(recipe.iters):
        x = data_step(x, y, op, lamb=recipe.lamb)
        sigma = sigma * recipe.mult
        lam = recipe.eta * (sigma / recipe.sigma0) ** recipe.lam_pow
        with torch.no_grad():
            xt = flip(x, i) if recipe.flips else x
            xt = xt + lam * (prior(xt, sigma) - xt)
            x = unflip(xt, i) if recipe.flips else xt
            x = x.abs() * support * torch.exp(1j * x.angle() * support)
        if (i + 1) % recipe.readout_every == 0:
            snap = global_phase(torch.exp(1j * x.angle()) * support, x_true)
            ph = snap.angle().squeeze().cpu().numpy()[sl, sl][mask]
            rmse = float(np.sqrt(np.mean(np.angle(np.exp(1j * (ph - gt_crop))) ** 2)))
            if rmse < best[2]:
                best = (i + 1, x.detach().cpu().clone(), rmse)
    return best[1], x.detach().cpu(), {"readout_iter": best[0], "readout_rmse_r130": best[2], "runtime_s": time.time() - t0}


def score(x, signal, radius=125):
    gt, sl = embed(signal.astype(np.float64))
    yy, xx = np.mgrid[:GRID, :GRID]
    d = np.sqrt((yy - (GRID / 2 - 0.5)) ** 2 + (xx - (GRID / 2 - 0.5)) ** 2) <= radius
    x_true = torch.from_numpy(np.exp(1j * gt))[None, None].to(torch.complex64) * torch.from_numpy(d.astype(np.float32))
    z = x.squeeze().numpy()
    z = np.where(np.abs(z) > 0, np.exp(1j * np.angle(z)), 0).astype(np.complex64)
    ph = global_phase(torch.from_numpy(z)[None, None], x_true).angle().squeeze().numpy()
    delta = np.angle(np.exp(1j * (ph[sl, sl] - gt[sl, sl])))[d[sl, sl]]
    rmse = float(np.sqrt(np.mean(delta ** 2)))
    return {"cs": float(np.abs(np.mean(np.exp(1j * delta)))), "rmse": rmse,
            "psnr": float(20 * np.log10(np.pi / max(rmse, 1e-9)))}


def load_json(path):
    with open(path) as f:
        return json.load(f)
