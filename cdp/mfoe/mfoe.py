import torch
import torch.nn as nn
import torch.nn.functional as F

from .multi_conv import MultiConv2d
from .proj_l1 import proj_l1_channel


class MFoE(nn.Module):
    def __init__(self, param_model, param_multi_conv):
        super().__init__()
        self.conv_layer = MultiConv2d(**param_multi_conv)
        self.nb_filters = param_multi_conv["num_channels"][-1]
        self.groupsize = param_model["groupsize"]
        self.nb_groups = self.nb_filters // self.groupsize
        self.convex = param_model["convex"]
        self.lamb = nn.Parameter(torch.tensor(param_model["lamb_init"]))
        self.Q_param = nn.Parameter(torch.rand(self.nb_groups, self.groupsize, self.groupsize) - 0.5)
        self.taus = nn.Parameter(param_model["lamb_init"] / 2 * torch.ones(1, 1, self.nb_groups, 1, 1))
        self.scale = 0.999
        self.slope = param_model["scaling"]
        self.mu = nn.Sequential(nn.Linear(1, self.nb_groups), nn.ReLU(), nn.Linear(self.nb_groups, self.nb_groups),
                                nn.ReLU(), nn.Linear(self.nb_groups, self.nb_groups))
        self.scaling = None
        self.Q = None
        self.Q_norms = None

    def get_scaling(self, sigma):
        if self.scaling is None:
            sigma = sigma[:, :, 0, 0]
            scaling = F.relu(self.mu(sigma * 20 - 2) * 0.05 + sigma) * self.slope + 1e-9
            return scaling.view(-1, 1, self.nb_groups, 1, 1)
        return self.scaling

    def clear_cache(self):
        self.scaling = None
        self.Q = None
        self.Q_norms = None

    def orient(self, x):
        if self.groupsize > 1:
            if self.Q is None:
                self.Q = self.Q_param / torch.max(torch.sum(self.Q_param.abs(), dim=2, keepdim=True), torch.tensor(1.0))
                self.Q_norms = torch.linalg.matrix_norm(self.Q, ord=2, dim=(1, 2), keepdim=True)
            Q = self.Q / self.Q_norms**2
            return self.scale * torch.einsum("flg,bgfhw->blfhw", Q, x)
        return self.scale * x

    def unorient(self, x):
        if self.groupsize > 1:
            return self.scale * torch.einsum("flg,bgfhw->blfhw", self.Q.transpose(1, 2), x)
        return self.scale * x

    def moreau(self, x):
        grad = proj_l1_channel(x) if self.groupsize > 1 else torch.clip(x, -1.0, 1.0)
        cost = (x - grad).norm(dim=1, p=float("inf")) + 0.5 * grad.norm(dim=1, p=2) ** 2
        return grad, cost.unsqueeze(1)

    def activation(self, x):
        grad_convex, cost_convex = self.moreau(x)
        if self.convex:
            grad_concave, cost_concave = 0.0, 0.0
        else:
            taus = F.relu(self.taus).exp()
            grad_concave, cost_concave = self.moreau(self.orient(x) / taus)
            grad_concave = self.unorient(grad_concave)
            cost_concave = taus * cost_concave
            if self.groupsize > 1:
                cost_concave = self.Q_norms**2 * cost_concave
        grad = self.lamb.exp() * (grad_convex - grad_concave)
        cost = self.lamb.exp() * (cost_convex - cost_concave)
        return grad, cost

    def grad_cost(self, x, sigma):
        Wx = self.conv_layer(x)
        Wx = Wx.view(-1, self.groupsize, self.nb_groups, *x.shape[2:])
        scaling = self.get_scaling(sigma)
        Wx = Wx / scaling
        grad, cost = self.activation(Wx)
        grad = grad * scaling
        grad = grad.view(-1, self.nb_filters, *x.shape[2:])
        grad = self.conv_layer.transpose(grad)
        cost = cost * scaling**2
        return grad, cost.sum(dim=(1, 2, 3, 4))

    def lip(self):
        return self.lamb.exp()
