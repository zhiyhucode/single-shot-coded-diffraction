import math

import torch


def fft2c(x):
    return torch.fft.fftshift(torch.fft.fft2(torch.fft.ifftshift(x), norm="ortho"))


def ifft2c(x):
    return torch.fft.fftshift(torch.fft.ifft2(torch.fft.ifftshift(x), norm="ortho"))


def _margins(small, large):
    d = large - small
    return math.ceil(d / 2), math.floor(d / 2)


def pad(x, size):
    top, bottom = _margins(x.shape[-2], size)
    left, right = _margins(x.shape[-1], size)
    return torch.nn.ZeroPad2d((left, right, top, bottom))(x)


def trim(x, size):
    top, bottom = _margins(size, x.shape[-2])
    left, right = _margins(size, x.shape[-1])
    x = x[..., top:, :] if bottom == 0 else x[..., top:-bottom, :]
    return x[..., left:] if right == 0 else x[..., left:-right]


def rademacher_mask(side, device):
    phase = torch.tensor([1, -1])[torch.randint(0, 2, (1, side, side))].to(torch.complex64)
    return (torch.ones((1, side, side), dtype=torch.complex64) * phase).to(device)


class CodedDiffraction:
    def __init__(self, img_side, out_side, n_layers, device, masks=None):
        self.n = img_side
        self.m = out_side
        self.mid = max(img_side, out_side)
        self.half = n_layers - math.floor(n_layers) == 0.5
        self.n_masks = math.floor(n_layers)
        if masks is None:
            masks = [rademacher_mask(self.mid, device) for _ in range(self.n_masks)]
        self.masks = masks
        self.spectrum = torch.ones((1, img_side, img_side), dtype=torch.complex64).to(device)
        self.img_size = (1, img_side, img_side)
        self.dtype = torch.complex64

    def B(self, x):
        x = x * self.spectrum
        if self.m > self.n:
            x = pad(x, self.mid)
        if self.half:
            x = fft2c(x)
        for d in self.masks:
            x = fft2c(d * x)
        if self.m < self.n:
            x = trim(x, self.m)
        return x

    def B_adjoint(self, y):
        if self.m < self.n:
            y = pad(y, self.mid)
        for d in reversed(self.masks):
            y = ifft2c(y) * d.conj()
        if self.half:
            y = ifft2c(y)
        if self.m > self.n:
            y = trim(y, self.n)
        return y * torch.conj(self.spectrum)

    def __call__(self, x):
        return self.B(x).abs().square()


class StackedCodedDiffraction:
    def __init__(self, k, side, device):
        self.models = [CodedDiffraction(side, side, 1, device) for _ in range(k)]
        self.scale = 1 / math.sqrt(k)
        self.img_size = (1, side, side)
        self.dtype = torch.complex64

    def B(self, x):
        return self.scale * torch.cat([m.B(x) for m in self.models], dim=1)

    def B_adjoint(self, y):
        return self.scale * sum(m.B_adjoint(y[:, i:i + 1]) for i, m in enumerate(self.models))

    def __call__(self, x):
        return self.B(x).abs().square()


def side_for_ratio(ratio, img_side):
    return int(round(img_side * math.sqrt(ratio)))
