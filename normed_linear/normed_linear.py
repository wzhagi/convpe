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
        x = x if self.normed_input else rms_norm(x)
        return x * (rms_norm(self.weight + 1) * (self.weight_scale + 1))


class LayerNorm(RMSNorm):

    def forward(self, x: Tensor) -> Tensor:
        x = x if self.normed_input else F.layer_norm(x, (x.size(-1),))
        return x * (rms_norm(self.weight + 1) * (self.weight_scale + 1))


class NormedLinear(torch.nn.Module):
    def __init__(
        self,
        in_features,
        out_features,
        bias=True,
        normed_input=False,
    ):
        super().__init__()
        self.pre_norm = RMSNorm(in_features, normed_input)
        self.linear = torch.nn.Linear(in_features, out_features, bias)
        self.post_norm = RMSNorm(out_features)

    def forward(self, x: Tensor) -> Tensor:
        x = self.pre_norm(x)
        x = F.linear(x, self.linear.weight)
        x = self.post_norm(x)
        return x if self.linear.bias is None else x + self.linear.bias