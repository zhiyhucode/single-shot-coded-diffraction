import json
import math
import os
from pathlib import Path

import torch
from deepinv.utils import load_example

from .algorithms import RealImagPrior, pnp_simulation, projections, spectral_init
from .physics import CodedDiffraction, StackedCodedDiffraction, side_for_ratio
from .priors import build_denoiser

IMG = 256
ITERS = 6000
SIGMA0 = 0.2
MULT = 0.9997


def cameraman(device):
    img = load_example("cameraman.png", img_size=IMG, grayscale=True, resize_mode="resize", device=device,
                       dtype=torch.float32)
    return img, torch.exp(1j * math.pi * img)


def phase_error(x_true, x_rec):
    d = torch.exp(1j * (torch.angle(x_rec) - torch.angle(x_true)))
    theta = torch.angle(d.mean())
    err = torch.angle(d * torch.exp(-1j * theta))
    rmse = torch.sqrt((err ** 2).mean()).item()
    return rmse, (20 * math.log10(math.pi / rmse) if rmse > 0 else float("inf"))


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=1))
    os.replace(tmp, path)


def build_model(n_layers, ratio, masks, device):
    if masks > 1:
        return StackedCodedDiffraction(masks, IMG, device), float(masks)
    side = side_for_ratio(ratio, IMG)
    return CodedDiffraction(IMG, side, n_layers, device), (side / IMG) ** 2


def run_pair(x, n_layers, ratio, seed, prior, out, branches=("noreg", "reg"), masks=1, save_x=False, device="cuda"):
    targets = {b: Path(out) / b / f"a{ratio:.1f}_s{seed:02d}.json" for b in branches}
    if all(t.exists() for t in targets.values()):
        return
    torch.manual_seed(seed)
    op, realized = build_model(n_layers, ratio, masks, device)
    y = op(x)
    torch.manual_seed(seed)
    x0 = spectral_init(y, op)
    base = dict(n_layers=n_layers, masks=masks, ratio=ratio, realized_ratio=realized, seed=seed)
    if "noreg" in targets:
        x_rec = projections(x0, y, op, ITERS)
        rmse, psnr = phase_error(x, x_rec)
        write_json(targets["noreg"], dict(base, branch="noreg", rmse=rmse, psnr=psnr))
        if save_x:
            torch.save(x_rec.cpu(), targets["noreg"].with_suffix(".pt"))
    if "reg" in targets:
        x_rec = pnp_simulation(x0, y, op, prior, ITERS, SIGMA0, MULT)
        rmse, psnr = phase_error(x, x_rec)
        write_json(targets["reg"], dict(base, branch="reg", rmse=rmse, psnr=psnr))
        if save_x:
            torch.save(x_rec.cpu(), targets["reg"].with_suffix(".pt"))


def natural_prior(name, device):
    return RealImagPrior(build_denoiser(name, device), 1.0, level="direct", clamp=True)


def run_prior_comparison(x, name, ratio, noise, out, device, seed=0):
    path = Path(out) / f"{name}_a{ratio:g}_n{noise:g}.json"
    if path.exists():
        return
    prior = natural_prior(name, device)
    sigma0 = 3.0 if name == "mfoe" else SIGMA0
    side = side_for_ratio(ratio, IMG)
    torch.manual_seed(seed)
    op = CodedDiffraction(IMG, side, 1, device)
    y_clean = op(x)
    torch.manual_seed(1000)
    sigma_n = noise * y_clean.mean().item()
    y = (y_clean + sigma_n * torch.randn_like(y_clean)).clamp(min=0.0)
    bx = op.B(x)
    e = op.B_adjoint((y.sqrt() - bx.abs()) * torch.exp(1j * bx.angle()))
    sigma_min = 0.5 * e.real.std().item()
    torch.manual_seed(seed)
    x0 = spectral_init(y, op)
    x_rec = pnp_simulation(x0, y, op, prior, ITERS, sigma0, MULT, sigma_min)
    rmse, psnr = phase_error(x, x_rec)
    write_json(path, dict(prior=name, ratio=ratio, noise=noise, sigma_min=sigma_min, rmse=rmse, psnr=psnr,
                          psnr_spectral=phase_error(x, x0)[1]))
    torch.save(x_rec.cpu(), path.with_suffix(".pt"))
