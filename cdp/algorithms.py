import math

import torch


def spectral_init(y, op, n_iter=5000, lamb=10.0, rtol=1e-5):
    x = torch.randn((y.shape[0],) + op.img_size, dtype=op.dtype, device=y.device)
    norm_x = torch.sqrt(y.sum())
    x = x.to(torch.cfloat)
    y = y / torch.mean(y)
    t = torch.max(1 - 1 / y, torch.tensor(-5.0)).to(torch.cfloat)
    for _ in range(n_iter):
        x_new = op.B_adjoint(t * op.B(x)) + lamb * x
        x_new = x_new / torch.linalg.norm(x_new)
        if torch.linalg.norm(x_new - x) / torch.linalg.norm(x) < rtol:
            break
        x = x_new
    return x * norm_x


@torch.no_grad()
def data_step(x, y, op, lamb=float("inf")):
    bx = op.B(x)
    return 1 / (1 + 1 / lamb) * op.B_adjoint(y.sqrt() * torch.exp(1j * bx.angle()) - bx) + x


def flip(x, t):
    k = t % 8
    if k == 1:
        return torch.flip(x, [2])
    if k == 2:
        return torch.flip(x, [3])
    if k == 3:
        return torch.rot90(x, 1, [2, 3])
    if k == 4:
        return torch.rot90(x, 2, [2, 3])
    if k == 5:
        return torch.rot90(x, 3, [2, 3])
    if k == 6:
        return torch.flip(torch.rot90(x, 1, [2, 3]), [2])
    if k == 7:
        return torch.flip(torch.rot90(x, 1, [2, 3]), [3])
    return x


def unflip(x, t):
    k = t % 8
    if k == 1:
        return torch.flip(x, [2])
    if k == 2:
        return torch.flip(x, [3])
    if k == 3:
        return torch.rot90(x, 3, [2, 3])
    if k == 4:
        return torch.rot90(x, 2, [2, 3])
    if k == 5:
        return torch.rot90(x, 1, [2, 3])
    if k == 6:
        return torch.rot90(torch.flip(x, [2]), 3, [2, 3])
    if k == 7:
        return torch.rot90(torch.flip(x, [3]), 3, [2, 3])
    return x


class RealImagPrior:
    def __init__(self, model, half_range, level="direct", clamp=False):
        self.model = model
        self.s = 2 * half_range
        self.level = level
        self.clamp = clamp

    def __call__(self, x, sigma):
        sig = sigma if self.level == "direct" else max(sigma / (2 * math.pi), 5e-3)
        parts = torch.cat([x.real / self.s + 0.5, x.imag / self.s + 0.5], dim=0)
        if self.clamp:
            parts = parts.clamp(0.0, 1.0)
        d = self.model(parts, sigma=sig)
        if self.clamp:
            d = d.clamp(0.0, 1.0)
        return (d[0:1] - 0.5) * self.s + 1j * ((d[1:2] - 0.5) * self.s)


def pnp_simulation(x0, y, op, prior, iters, sigma0, mult, sigma_min=0.0):
    x = x0.clone()
    sigma = sigma0
    for t in range(iters):
        with torch.no_grad():
            x = unflip(prior(flip(x, t), sigma=sigma), t)
        x = data_step(x, y, op)
        sigma = max(sigma * mult, sigma_min)
    return x


def projections(x0, y, op, iters):
    x = x0.clone()
    for _ in range(iters):
        x = data_step(x, y, op)
    return x
