import torch
from torch import Tensor
import torch.nn.functional as F


def rms_norm(x: Tensor) -> Tensor:
    return F.rms_norm(x, (x.size(-1),))


class RMSNorm(torch.nn.Module):
    def __init__(self, dim, normed_input=False):
        super().__init__()
        self.normed_input = normed_input
        self.weight = torch.nn.Parameter(torch.zeros(dim))
        self.weight_scale = torch.nn.Parameter(torch.scalar_tensor(0.0))

    def forward(self, x: Tensor) -> Tensor:
        if self.normed_input:
            return x * rms_norm(self.weight + 1) * (self.weight_scale + 1)
        return rms_norm(x) * rms_norm(self.weight + 1) * (self.weight_scale + 1)


class ScaledLinear(torch.nn.Module):
    def __init__(
        self,
        in_features,
        out_features,
        bias=True,
        pre_norm=True,
        post_norm=True,
        normed_input=False,
    ):
        super().__init__()
        self.pre_norm = RMSNorm(in_features, normed_input) if pre_norm else None
        self.linear = torch.nn.Linear(in_features, out_features, bias)
        self.post_norm = RMSNorm(out_features) if post_norm else None

    def forward(self, x: Tensor) -> Tensor:
        x = self.pre_norm(x) if self.pre_norm is not None else x
        x = F.linear(x, self.linear.weight)
        x = self.post_norm(x) if self.post_norm is not None else x
        return x if self.linear.bias is None else x + self.linear.bias
