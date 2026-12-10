import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.utils.parametrize as P


class ZeroMean(nn.Module):
    def forward(self, x):
        return x - x.mean(dim=(1, 2, 3), keepdim=True)


class MultiConv2d(nn.Module):
    def __init__(self, num_channels, size_kernels):
        super().__init__()
        self.size_kernels = size_kernels
        self.num_channels = num_channels
        self.conv_layers = nn.ModuleList()
        for j in range(len(num_channels) - 1):
            self.conv_layers.append(nn.Conv2d(num_channels[j], num_channels[j + 1], kernel_size=size_kernels[j],
                                              padding=size_kernels[j] // 2, bias=False))
        P.register_parametrization(self.conv_layers[0], "weight", ZeroMean())
        self.L = torch.tensor(1.0, requires_grad=True)
        self.padding_total = sum(k // 2 for k in size_kernels)
        self.dirac = torch.zeros((1, 1) + (4 * self.padding_total + 1, 4 * self.padding_total + 1))
        self.dirac[0, 0, 2 * self.padding_total, 2 * self.padding_total] = 1

    def forward(self, x):
        x = x / torch.sqrt(self.L)
        for conv in self.conv_layers:
            x = F.conv2d(x, conv.weight, padding=conv.padding)
        return x

    def transpose(self, x):
        x = x / torch.sqrt(self.L)
        for conv in reversed(self.conv_layers):
            x = F.conv_transpose2d(x, conv.weight, padding=conv.padding)
        return x

    def spectral_norm(self, mode="fourier", n_steps=500):
        if mode == "fourier":
            self.L = torch.tensor(1.0, device=self.dirac.device)
            kernel = self.get_kernel_WtW()
            self.L = torch.fft.fft2(kernel, s=[256, 256]).abs().max()
        elif mode == "power_method":
            self.L = torch.tensor(1.0, device=self.dirac.device)
            u = torch.randn((1, 1, 256, 256), device=self.dirac.device)
            with torch.no_grad():
                for _ in range(n_steps):
                    u = self.transpose(self.forward(u))
                    u = u / torch.linalg.norm(u)
            self.L = torch.linalg.norm(self.transpose(self.forward(u)))
        return self.L

    def get_kernel_WtW(self):
        return self.transpose(self.forward(self.dirac))

    def _apply(self, fn):
        self.dirac = fn(self.dirac)
        return super()._apply(fn)
