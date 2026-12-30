import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.nn.attention.flex_attention import flex_attention, create_block_mask
from functools import lru_cache


class ConvPE(nn.Module):
    """
    input:  x (b, s, d)
    output: score_bias (b, s, hb, w)
    """

    def __init__(
        self,
        dim_model: int,
        dim_convpe: int,
        window_size: int,
        num_heads: int = 1,
        normed_linear=True,
        learnable_padding=True,
    ):
        super().__init__()
        self.window_size = window_size
        self.dim_convpe = dim_convpe
        self.heads = num_heads
        if normed_linear:
            from normed_linear import NormedLinear

            self.proj = NormedLinear(dim_model, dim_convpe, False, normed_input=True)
            self.conv = NormedLinear(dim_convpe * window_size, num_heads * window_size)
        else:
            self.proj = nn.Linear(dim_model, dim_convpe, False)
            self.conv = nn.Linear(dim_convpe * window_size, num_heads * window_size)
        if learnable_padding:
            self.pad = nn.Parameter(torch.zeros(window_size - 1, dim_convpe))

    def forward(self, x: Tensor, cache: Tensor = None, use_cache=False) -> Tensor:
        b, s, _ = x.shape
        w = self.window_size
        xd = self.proj(x)
        if cache is None:
            if hasattr(self, "pad"):
                xd = torch.cat([self.pad.unsqueeze(0).expand(b, -1, -1), xd], dim=-2)
            else:
                xd = F.pad(xd, (0, 0, w - 1, 0))
        else:
            xd = torch.cat([cache, xd], dim=-2)
        new_cache = xd[:, -(w - 1) :, :] if use_cache else None
        xu = xd.unfold(-2, w, 1).flatten(-2)
        bias = self.conv(xu).unflatten(-1, (-1, w))
        return bias, new_cache


def attention(
    q: Tensor, k: Tensor, v: Tensor, score_bias: Tensor | None = None
) -> Tensor:
    """
    input:  q (b, s, h, d)
            k,v (b, t, h, d)
            score_bias (b, s, hb, w) or None
    output: o (b, s, h, d)
    """
    q, k, v = q.transpose(-2, -3), k.transpose(-2, -3), v.transpose(-2, -3)
    q_len, k_len = q.size(-2), k.size(-2)
    if score_bias is None:
        score_mod = None
    else:
        _, _, Hb, W = score_bias.shape

        def score_mod(score, b, h, q_idx, kv_idx):
            w_idx = (q_idx + k_len - q_len) - kv_idx
            in_window = (w_idx >= 0) & (w_idx < W)
            w_idx_safe = w_idx.clamp(0, W - 1)
            return score + torch.where(
                in_window, score_bias[b, q_idx, h % Hb, w_idx_safe], 0
            )

    block_mask = create_causal_mask(q_len, k_len, q.device)
    o = flex_attention(q, k, v, score_mod, block_mask, enable_gqa=True)
    return o.transpose(-2, -3)


@torch.compiler.disable
@lru_cache(maxsize=2)
def create_causal_mask(q_len, k_len, device):
    if q_len == 1:
        return None

    def mask_mod(b, h, q_idx, k_idx):
        return q_idx + k_len - q_len >= k_idx

    return create_block_mask(mask_mod, None, None, q_len, k_len, device)
