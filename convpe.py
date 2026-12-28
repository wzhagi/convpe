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
    ):
        super().__init__()
        self.window_size = window_size
        self.dim_convpe = dim_convpe
        self.heads = num_heads
        try:
            from scaled_linear import ScaledLinear

            self.proj = ScaledLinear(dim_model, dim_convpe, False, normed_input=True)
            self.conv = ScaledLinear(dim_convpe * window_size, num_heads * window_size)
        except ImportError:
            self.proj = nn.Linear(dim_model, dim_convpe, False)
            self.conv = nn.Linear(dim_convpe * window_size, num_heads * window_size)

    def forward(self, x: Tensor, cache: Tensor = None, use_cache=False) -> Tensor:
        b, s, _ = x.shape
        w = self.window_size
        xd = self.proj(x)
        if cache is None:
            xd = F.pad(xd, (0, 0, w - 1, 0))
        else:
            xd = torch.cat([cache, xd], dim=-2)
        new_cache = xd[:, -(w - 1) :, :] if use_cache else None
        xu = xd.unfold(-2, w, 1).flatten(-2)
        bias = self.conv(xu).reshape(b, s, -1, w)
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

    block_mask = causal_mask(q_len, k_len, q.device)
    o = flex_attention(q, k, v, score_mod, block_mask, enable_gqa=True)
    return o.transpose(-2, -3)


@torch.compiler.disable
@lru_cache(maxsize=2)
def causal_mask(q_len, k_len, device):
    if q_len == 1:
        return None

    def mask_mod(b, h, q_idx, k_idx):
        return q_idx + k_len - q_len >= k_idx

    return create_block_mask(mask_mod, None, None, q_len, k_len, device)


def sliding_window_attention(
    q: Tensor,
    kv: Tensor,
    window_size: int,
    score_bias: Tensor | None = None,
    global_kv: Tensor | None = None,
) -> Tensor:
    """
    input:  q (b, s, h, d)
            kv (b, skv, 1, d)
            window_size (int)
            score_bias (b, s, hb, w) or None
            global_kv (b, sgkv, 1, d) or None
    output: o (b, s, h, d)
    """
    q = q.transpose(-2, -3)
    kv = kv.squeeze(-2).unsqueeze(-3)
    q_len = q.size(-2)
    kv_len = kv.size(-2)

    if global_kv is not None:
        global_kv = global_kv.squeeze(-2).unsqueeze(-3)
        gkv_len = global_kv.size(-2)
        kv = torch.cat([kv, global_kv], dim=-2)
    else:
        gkv_len = 0

    if score_bias is None:
        score_mod = None
    else:
        _, _, Hb, W = score_bias.shape

        def score_mod(score, b, h, q_idx, kv_idx):
            w_idx = (q_idx + kv_len - q_len) - kv_idx
            in_window = (w_idx >= 0) & (w_idx < W)
            w_idx_safe = w_idx.clamp(0, W - 1)
            return score + torch.where(
                in_window, score_bias[b, q_idx, h % Hb, w_idx_safe], 0
            )

    if global_kv is None:
        block_mask = sliding_window_mask(q_len, kv_len, window_size, q.device)
    else:
        block_mask = sliding_window_global_causal_mask(
            q_len, kv_len, window_size, gkv_len, q.device
        )

    o = flex_attention(q, kv, kv, score_mod, block_mask, enable_gqa=True)
    return o.transpose(-2, -3)


@torch.compiler.disable
@lru_cache(maxsize=2)
def sliding_window_mask(q_len, k_len, window_size, device):
    if q_len == 1:
        return None

    def mask_mod(b, h, q_idx, k_idx):
        k_pos = q_idx + k_len - q_len
        return (k_idx <= k_pos) & (k_idx > k_pos - window_size)

    return create_block_mask(mask_mod, None, None, q_len, k_len, device)


@torch.compiler.disable
@lru_cache(maxsize=2)
def sliding_window_global_causal_mask(q_len, k_len, window_size, gkv_len, device):

    if q_len == 1:
        return None

    def mask_mod(b, h, q_idx, k_idx):
        k_pos_local = q_idx + k_len - q_len
        k_pos_global = q_idx + gkv_len - q_len
        is_local = k_idx < k_len
        local_visible = (k_idx <= k_pos_local) & (k_idx > k_pos_local - window_size)
        gkv_idx = k_idx - k_len
        global_visible = gkv_idx <= k_pos_global
        return torch.where(is_local, local_visible, global_visible)

    return create_block_mask(mask_mod, None, None, q_len, k_len + gkv_len, device)
