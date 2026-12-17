from typing import Optional, Tuple
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from scaled_linear import ScaledLinear, rms_norm
from convpe import ConvPE, attention


class Transformer(nn.Module):

    def __init__(
        self,
        num_layers: int,
        dim_model: int,
        num_heads: int,
        dim_head: int = None,
        dim_ffn: int = None,
        dim_convpe=0,
        win_convpe=0,
        rope=None,
        **kwargs,
    ) -> None:
        super().__init__()
        dim_head = dim_head or dim_model // num_heads
        dim_ffn = dim_ffn or dim_model * 8 // 3
        self.num_layers = num_layers
        self.attns = nn.ModuleList(
            [
                MultiQueryAttention(
                    dim_model,
                    num_heads,
                    dim_head,
                    dim_convpe=dim_convpe,
                    window_convpe=win_convpe,
                    rope=rope,
                )
                for i in range(num_layers)
            ]
        )
        self.ffns = nn.ModuleList(
            [GatedFeedForward(dim_model, dim_ffn) for _ in range(num_layers)]
        )
        self.post_norm = LayerNorm(dim_model)

    def forward(
        self,
        x: Tensor,
        mask: Optional[Tensor] = None,
        past_key_values: Optional[Tuple] = None,
        use_cache: bool = False,
    ) -> Tuple[Tensor, Optional[Tuple]]:
        current_key_values = [] if use_cache else None
        for l in range(len(self.attns)):
            if past_key_values is not None:
                cache = past_key_values[l]
            else:
                cache = None
            attn_out, new_cache = self.attns[l](
                x, mask=mask, cache=cache, use_cache=use_cache
            )
            x = x + attn_out
            x = x + self.ffns[l](x)
            if use_cache:
                current_key_values.append(new_cache)
        x = self.post_norm(x)
        current_key_values = tuple(current_key_values) if use_cache else None
        return x, current_key_values


class LayerNorm(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(dim))

    def forward(self, x: Tensor) -> Tensor:
        return F.layer_norm(x, (x.size(-1),)) * (self.weight + 1)


def tanh_clamp(x: Tensor, limit) -> Tensor:
    return limit * torch.tanh(x / limit)


class GatedFeedForward(nn.Module):

    def __init__(self, dim_model, dim_ffn):
        super().__init__()
        self.wg = ScaledLinear(dim_model, dim_ffn, normed_input=True)
        self.wv = ScaledLinear(dim_model, dim_ffn, normed_input=True)
        self.wo = ScaledLinear(dim_ffn, dim_model)

    def forward(self, x: Tensor) -> Tensor:
        x = rms_norm(x)
        g = self.wg(x)
        g = F.sigmoid(g) * tanh_clamp(g, 4)
        v = tanh_clamp(self.wv(x), 25)
        return self.wo(g * v)


class MultiQueryAttention(nn.Module):
    def __init__(
        self,
        dim_model: int,
        num_heads: int,
        dim_head: int,
        dim_convpe: int = 0,
        window_convpe: int = 0,
        rope=None,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.dim_model = dim_model
        self.dim_head = dim_head
        self.rope = rope
        if dim_convpe > 0 and window_convpe > 0 and rope is None:
            self.convpe = ConvPE(dim_model, dim_convpe, window_convpe)
        self.wq = ScaledLinear(
            dim_model, num_heads * dim_head, False, normed_input=True
        )
        self.wkv = ScaledLinear(dim_model, dim_head, False, normed_input=True)
        self.wg = ScaledLinear(dim_model, num_heads * dim_head, normed_input=True)
        self.wo = ScaledLinear(num_heads * dim_head, dim_model)

    def forward(
        self,
        x: Tensor,
        mask: Optional[Tensor] = None,
        cache: Optional[Tensor] = None,
        use_cache: bool = False,
    ) -> Tuple[Tensor, Optional[Tensor]]:
        # x: (b,s,d) q: (b,s,h,d) kv:(b,s,1,d) o:(b,s,h,d)
        x = rms_norm(x)
        q = self.wq(x).unflatten(-1, (self.num_heads, -1))
        kv = self.wkv(x).unsqueeze(-2)
        if self.rope is not None:
            pos = 0 if cache is None else cache[0].size(1)
            q = self.rope(q, pos=pos)
            kv = self.rope(kv, pos=pos)
        if cache is not None:
            kv_cache, pe_cache = cache
            kv = torch.cat([kv_cache, kv], dim=1)
        else:
            pe_cache = None
        if hasattr(self, "convpe"):
            score_bias, pe_cache = self.convpe(x, pe_cache, use_cache)
        else:
            score_bias, pe_cache = None, None
        o = attention(q, kv, kv, score_bias)
        if self.rope is not None:
            o = self.rope(o, pos=pos, inverse=True)
        o = o.flatten(-2) * F.sigmoid(self.wg(x))
        return self.wo(o), (kv, pe_cache)


class RoPE(nn.Module):
    def __init__(
        self,
        dim_rope: int,
        max_seq_len: int = 0,
        base: int = 10000,
        base_dim: int = 64,
    ):
        super().__init__()
        self.dim_rope = dim_rope
        self.base = base
        self.base_dim = base_dim
        self.max_seq_len = max_seq_len
        self.cos = None
        self.sin = None

    def forward(self, x: Tensor, pos: int = 0, inverse: bool = False) -> Tensor:
        """
        x: (...,s, h, d)
        pos: start position
        inverse: inverse rotation
        """
        seq_len = x.size(-3)
        if self.max_seq_len > 0:
            if self.cos is None or self.cos.device != x.device:
                self.cos, self.sin = self.calculate_cos_sin(
                    0, self.max_seq_len, x.device
                )
            cos = self.cos[pos : pos + seq_len, :]
            sin = self.sin[pos : pos + seq_len, :]
        else:
            cos, sin = self.calculate_cos_sin(pos, seq_len, x.device)
        return self.apply_rope(x, cos, sin, inverse)

    def extra_repr(self):
        return f"dim_rope={self.dim_rope}, max_seq_len={self.max_seq_len}, online={self.max_seq_len == 0}"

    def calculate_cos_sin(self, pos, seq_len, device):
        dtype = torch.float32
        theta = self.base ** -(
            torch.arange(0, self.dim_rope, 2, device=device, dtype=dtype)
            / self.base_dim
        )
        seq_idx = torch.arange(pos, pos + seq_len, device=device, dtype=dtype)
        idx_theta = torch.outer(seq_idx, theta)
        cos = torch.cos(idx_theta).unsqueeze(-2)
        sin = torch.sin(idx_theta).unsqueeze(-2)
        return cos, sin  # (s, 1, d)

    def apply_rope(self, x: Tensor, cos, sin, inverse=False):
        dtype = x.dtype  # (...,s, h, d)
        x_rope = x[..., : self.dim_rope].to(torch.float32)
        x_rope_pairs = x_rope.unflatten(-1, (-1, 2))
        x0 = x_rope_pairs[..., 0]  # (...,s, h, d)
        x1 = x_rope_pairs[..., 1]  # (...,s, h, d)
        if inverse:
            out0 = x0 * cos + x1 * sin
            out1 = x1 * cos - x0 * sin
        else:
            out0 = x0 * cos - x1 * sin
            out1 = x1 * cos + x0 * sin
        x_rope_out = torch.stack([out0, out1], dim=-1).flatten(-2).to(dtype)
        return torch.cat([x_rope_out, x[..., self.dim_rope :]], dim=-1)
