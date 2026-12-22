import torch
from torch import Tensor, nn
from torch.nn import functional as F
from scaled_linear import ScaledLinear, rms_norm, LayerNorm
from convpe import ConvPE, attention, sliding_window_attention


class Transformer(nn.Module):

    def __init__(
        self,
        num_layers: int,
        dim_model: int,
        num_heads: int,
        dim_head: int = None,
        dim_ffn: int = None,
        sliding_window: int = 128,
        dim_convpe=0,
        win_convpe=0,
        rope=None,
        **kwargs,
    ) -> None:
        super().__init__()
        dim_head = dim_head or dim_model // num_heads
        dim_ffn = dim_ffn or dim_model * 8 // 3
        self.num_layers = num_layers
        self.rope = rope
        self.attns = nn.ModuleList(
            [
                MultiQueryAttention(
                    dim_model,
                    num_heads,
                    dim_head,
                    sliding_window=sliding_window,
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
        self.gkv_layers = [0, 4]
        self.wgkvs = nn.ModuleList(
            [
                (
                    ScaledLinear(dim_model, dim_head, False)
                    if l in self.gkv_layers
                    else None
                )
                for l in range(num_layers)
            ]
        )
        self.post_norm = LayerNorm(dim_model)

    def forward(
        self,
        x: Tensor,
        mask: Tensor | None = None,
        past_key_values: tuple | None = None,
        use_cache: bool = False,
    ) -> tuple[Tensor, tuple | None]:
        current_key_values = [] if use_cache else None
        gkvs = []
        for l in range(len(self.attns)):
            if past_key_values is not None:
                cache = past_key_values[l]
            else:
                cache = None
            gkv = None
            if l in [2, 3, 4, 5]:
                gkv = gkvs[0]
            if l in [6, 7, 8, 9, 10, 11]:
                gkv = gkvs[1]
            attn_out, new_cache = self.attns[l](
                x, global_kv=gkv, mask=mask, cache=cache, use_cache=use_cache
            )
            x = x + attn_out
            if l in self.gkv_layers:
                gkv = self.wgkvs[l](x).unsqueeze(-2)
                if self.rope is not None:
                    gkv = self.rope(gkv)
                gkvs.append(gkv)
            x = x + self.ffns[l](x)
            if use_cache:
                current_key_values.append(new_cache)
        x = self.post_norm(x)
        current_key_values = tuple(current_key_values) if use_cache else None
        return x, current_key_values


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
        sliding_window: int = 0,
        dim_convpe: int = 0,
        window_convpe: int = 0,
        rope=None,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.dim_model = dim_model
        self.dim_head = dim_head
        self.sliding_window = sliding_window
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
        global_kv: Tensor | None = None,
        mask: Tensor | None = None,
        cache: Tensor | None = None,
        use_cache: bool = False,
    ) -> tuple[Tensor, Tensor | None]:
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
        if self.sliding_window:
            o = sliding_window_attention(
                q, kv, self.sliding_window, score_bias, global_kv
            )
        else:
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
