import torch


def proj_l1_channel(x):
    norm_x = torch.norm(x, p=1, dim=1, keepdim=True)
    mask = (norm_x <= 1.0).repeat(1, x.shape[1], 1, 1, 1)
    if mask.all():
        return x
    abs_x = torch.abs(x)
    sorted_x, _ = torch.sort(abs_x, descending=True, dim=1)
    cumsum_x = torch.cumsum(sorted_x, dim=1)
    input_dim = x.shape[1]
    rho = (sorted_x * torch.arange(1, input_dim + 1, device=x.device)[None, :, None, None, None]
           > (cumsum_x - 1.0)).sum(dim=1) - 1
    rho[rho < 0] = 0
    theta = (torch.gather(cumsum_x, 1, rho.unsqueeze(1)) - 1.0) / (rho + 1).unsqueeze(1)
    projected_x = torch.sign(x) * torch.clamp(abs_x - theta, min=0)
    projected_x[mask] = x[mask]
    return projected_x
