# Adapted from FunAudioLLM/CosyVoice2 (Apache-2.0)
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import pack, rearrange, repeat

from .utils import CausalConv1d, Transpose


def mask_to_bias(mask: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    assert mask.dtype == torch.bool
    assert dtype in [torch.float32, torch.bfloat16, torch.float16]
    return (1.0 - mask.to(dtype)) * -1.0e+10


class SinusoidalPosEmb(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        assert self.dim % 2 == 0, "SinusoidalPosEmb requires dim to be even"

    def forward(self, x, scale=1000):
        if x.ndim < 1:
            x = x.unsqueeze(0)
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device).float() * -emb)
        emb = scale * x.unsqueeze(1) * emb.unsqueeze(0)
        return torch.cat((emb.sin(), emb.cos()), dim=-1)


class Block1D(torch.nn.Module):
    def __init__(self, dim, dim_out, groups=8):
        super().__init__()
        self.block = torch.nn.Sequential(
            torch.nn.Conv1d(dim, dim_out, 3, padding=1),
            torch.nn.GroupNorm(groups, dim_out),
            nn.Mish(),
        )

    def forward(self, x, mask):
        return self.block(x * mask) * mask


class ResnetBlock1D(torch.nn.Module):
    def __init__(self, dim, dim_out, time_emb_dim, groups=8):
        super().__init__()
        self.mlp = torch.nn.Sequential(nn.Mish(), torch.nn.Linear(time_emb_dim, dim_out))
        self.block1 = Block1D(dim, dim_out, groups=groups)
        self.block2 = Block1D(dim_out, dim_out, groups=groups)
        self.res_conv = torch.nn.Conv1d(dim, dim_out, 1)

    def forward(self, x, mask, time_emb):
        h = self.block1(x, mask)
        h += self.mlp(time_emb).unsqueeze(-1)
        h = self.block2(h, mask)
        return h + self.res_conv(x * mask)


class Downsample1D(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv = torch.nn.Conv1d(dim, dim, 3, 2, 1)

    def forward(self, x):
        return self.conv(x)


class TimestepEmbedding(nn.Module):
    def __init__(self, in_channels, time_embed_dim):
        super().__init__()
        self.linear_1 = nn.Linear(in_channels, time_embed_dim)
        self.act = nn.SiLU()
        self.linear_2 = nn.Linear(time_embed_dim, time_embed_dim)

    def forward(self, sample):
        return self.linear_2(self.act(self.linear_1(sample)))


class Upsample1D(nn.Module):
    """1D upsampling via transposed conv (x2)."""

    def __init__(self, channels, out_channels=None):
        super().__init__()
        self.conv = nn.ConvTranspose1d(channels, out_channels or channels, 4, 2, 1)

    def forward(self, inputs):
        return self.conv(inputs)


class _GELUProj(nn.Module):
    """GELU over a learnable projection (net.0.proj state-dict layout)."""

    def __init__(self, dim_in, dim_out):
        super().__init__()
        self.proj = nn.Linear(dim_in, dim_out)

    def forward(self, hidden_states):
        return F.gelu(self.proj(hidden_states))


class GEGLU(nn.Module):
    """Gated GELU FFN: proj to 2*inner, chunk, gate (diffusers layout)."""

    def __init__(self, dim_in, dim_out):
        super().__init__()
        self.proj = nn.Linear(dim_in, dim_out * 2)

    def forward(self, hidden_states):
        hidden_states, gate = self.proj(hidden_states).chunk(2, dim=-1)
        return hidden_states * F.gelu(gate)


class FeedForward(nn.Module):
    def __init__(self, dim, dropout=0.0, activation_fn="geglu", final_dropout=False):
        super().__init__()
        inner_dim = int(dim * 4)
        act = GEGLU(dim, inner_dim) if activation_fn == "geglu" else _GELUProj(dim, inner_dim)
        self.net = nn.Sequential(act, nn.Dropout(dropout), nn.Linear(inner_dim, dim),
                                 nn.Dropout(dropout) if final_dropout else nn.Identity())

    def forward(self, hidden_states):
        return self.net(hidden_states)


class Attention(nn.Module):
    def __init__(self, query_dim: int, heads: int, dim_head: int, dropout=0.0, bias=False):
        super().__init__()
        inner_dim = dim_head * heads
        self.heads = heads
        self.dim_head = dim_head
        self.to_q = nn.Linear(query_dim, inner_dim, bias=bias)
        self.to_k = nn.Linear(query_dim, inner_dim, bias=bias)
        self.to_v = nn.Linear(query_dim, inner_dim, bias=bias)
        self.to_out = nn.Sequential(nn.Linear(inner_dim, query_dim, bias=True),
                                    nn.Dropout(dropout))

    def forward(self, hidden_states, attention_mask=None):
        b, t, _ = hidden_states.shape
        q = self.to_q(hidden_states).view(b, t, self.heads, self.dim_head).transpose(1, 2)
        k = self.to_k(hidden_states).view(b, t, self.heads, self.dim_head).transpose(1, 2)
        v = self.to_v(hidden_states).view(b, t, self.heads, self.dim_head).transpose(1, 2)
        # additive bias (b, t, t) -> broadcast over heads (b, 1, t, t)
        if attention_mask is not None and attention_mask.dim() == 3:
            attention_mask = attention_mask.unsqueeze(1)
        x = F.scaled_dot_product_attention(q, k, v, attn_mask=attention_mask)
        return self.to_out(x.transpose(1, 2).reshape(b, t, -1))


class BasicTransformerBlock(nn.Module):
    """Self-attention + feed-forward (diffusers-style block)."""

    def __init__(self, dim: int, num_attention_heads: int, attention_head_dim: int,
                 dropout=0.0, activation_fn: str = "geglu"):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn1 = Attention(query_dim=dim, heads=num_attention_heads,
                               dim_head=attention_head_dim, dropout=dropout, bias=False)
        self.norm3 = nn.LayerNorm(dim)
        self.ff = FeedForward(dim, dropout=dropout, activation_fn=activation_fn)

    def forward(self, hidden_states, attention_mask=None):
        hidden_states = self.attn1(self.norm1(hidden_states),
                                   attention_mask=attention_mask) + hidden_states
        return self.ff(self.norm3(hidden_states)) + hidden_states


class CausalBlock1D(Block1D):
    def __init__(self, dim: int, dim_out: int):
        super().__init__(dim, dim_out)
        self.block = torch.nn.Sequential(
            CausalConv1d(dim, dim_out, 3),
            Transpose(1, 2),
            nn.LayerNorm(dim_out),
            Transpose(1, 2),
            nn.Mish(),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor):
        return self.block(x * mask) * mask


class CausalResnetBlock1D(ResnetBlock1D):
    def __init__(self, dim: int, dim_out: int, time_emb_dim: int, groups: int = 8):
        super().__init__(dim, dim_out, time_emb_dim, groups)
        self.block1 = CausalBlock1D(dim, dim_out)
        self.block2 = CausalBlock1D(dim_out, dim_out)


def _attend(x: torch.Tensor, blocks, mask: torch.Tensor) -> torch.Tensor:
    """Run transformer blocks with a mask-derived attention bias; (b c t) in/out."""
    x = rearrange(x, "b c t -> b t c").contiguous()
    bias = mask_to_bias(mask.bool().repeat(1, x.size(1), 1), x.dtype)
    for block in blocks:
        x = block(hidden_states=x, attention_mask=bias)
    return rearrange(x, "b t c -> b c t").contiguous()


class CausalConditionalDecoder(nn.Module):
    """Causal UNet CFM estimator — CosyVoice2-0.5B flow.pt architecture."""

    def __init__(self, in_channels=320, out_channels=80, channels=(256,), dropout=0.0,
                 attention_head_dim=64, n_blocks=4, num_mid_blocks=12, num_heads=8,
                 act_fn="gelu"):
        super().__init__()
        channels = tuple(channels)
        time_embed_dim = channels[0] * 4
        self.in_channels = in_channels
        self.out_channels = out_channels

        def transformer_blocks(dim):
            return nn.ModuleList([
                BasicTransformerBlock(dim=dim, num_attention_heads=num_heads,
                                      attention_head_dim=attention_head_dim,
                                      dropout=dropout, activation_fn=act_fn)
                for _ in range(n_blocks)])

        self.time_embeddings = SinusoidalPosEmb(in_channels)
        self.time_mlp = TimestepEmbedding(in_channels, time_embed_dim)
        self.down_blocks = nn.ModuleList()
        self.mid_blocks = nn.ModuleList()
        self.up_blocks = nn.ModuleList()

        output_channel = in_channels
        for i, c in enumerate(channels):
            is_last = i == len(channels) - 1
            resnet = CausalResnetBlock1D(output_channel, c, time_embed_dim)
            downsample = Downsample1D(c) if not is_last else CausalConv1d(c, c, 3)
            self.down_blocks.append(nn.ModuleList([resnet, transformer_blocks(c), downsample]))
            output_channel = c

        for _ in range(num_mid_blocks):
            resnet = CausalResnetBlock1D(channels[-1], channels[-1], time_embed_dim)
            self.mid_blocks.append(nn.ModuleList([resnet, transformer_blocks(channels[-1])]))

        channels = channels[::-1] + (channels[0],)
        for i in range(len(channels) - 1):
            in_ch, out_ch = channels[i] * 2, channels[i + 1]
            is_last = i == len(channels) - 2
            resnet = CausalResnetBlock1D(in_ch, out_ch, time_embed_dim)
            upsample = (Upsample1D(out_ch) if not is_last
                        else CausalConv1d(out_ch, out_ch, 3))
            self.up_blocks.append(nn.ModuleList([resnet, transformer_blocks(out_ch), upsample]))
        self.final_block = CausalBlock1D(channels[-1], channels[-1])
        self.final_proj = nn.Conv1d(channels[-1], out_channels, 1)
        self.initialize_weights()

    def initialize_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv1d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.GroupNorm):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x, mask, mu, t, spks=None, cond=None):
        """x: (b, in_channels, t); mask: (b, 1, t); mu: (b, 80, t); t: (b,);
        spks: (b, 80); cond: (b, 80, t)."""
        t = self.time_mlp(self.time_embeddings(t).to(t.dtype))

        x = pack([x, mu], "b * t")[0]
        if spks is not None:
            x = pack([x, repeat(spks, "b c -> b c t", t=x.shape[-1])], "b * t")[0]
        if cond is not None:
            x = pack([x, cond], "b * t")[0]

        hiddens, masks = [], [mask]
        for resnet, blocks, downsample in self.down_blocks:
            mask_down = masks[-1]
            x = _attend(resnet(x, mask_down, t), blocks, mask_down)
            hiddens.append(x)
            x = downsample(x * mask_down)
            masks.append(mask_down[:, :, ::2])
        masks = masks[:-1]

        mask_mid = masks[-1]
        for resnet, blocks in self.mid_blocks:
            x = _attend(resnet(x, mask_mid, t), blocks, mask_mid)

        for resnet, blocks, upsample in self.up_blocks:
            mask_up = masks.pop()
            skip = hiddens.pop()
            x = pack([x[:, :, :skip.shape[-1]], skip], "b * t")[0]
            x = _attend(resnet(x, mask_up, t), blocks, mask_up)
            x = upsample(x * mask_up)
        x = self.final_block(x, mask_up)
        return self.final_proj(x * mask_up) * mask
