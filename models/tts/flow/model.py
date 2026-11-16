# Adapted from FunAudioLLM/CosyVoice2 (Apache-2.0)
import torch
import torch.nn as nn
import torch.nn.functional as F

from .decoder import CausalConditionalDecoder
from .dit import DiT
from .upsample import UpsampleConformerEncoder, make_pad_mask


def build_estimator(state_dict) -> torch.nn.Module:
    """Pick UNet (CosyVoice2) or DiT (Step-Audio2) estimator from flow.pt keys."""
    if any(k.startswith("decoder.estimator.blocks.") for k in state_dict):
        return DiT(in_channels=320, out_channels=80, mlp_ratio=4.0, depth=16,
                   num_heads=8, head_dim=64, hidden_size=512)
    return CausalConditionalDecoder(in_channels=320, out_channels=80, channels=[256],
                                    dropout=0.0, attention_head_dim=64, n_blocks=4,
                                    num_mid_blocks=12, num_heads=8, act_fn="gelu")


class CausalConditionalCFM(torch.nn.Module):
    def __init__(self, estimator: torch.nn.Module, inference_cfg_rate: float = 0.7):
        super().__init__()
        self.estimator = estimator
        self.inference_cfg_rate = inference_cfg_rate
        self.out_channels = self.estimator.out_channels
        # fixed-seed init noise: same seed -> same audio across process restarts
        # (a default-RNG buffer would differ per construction)
        gen = torch.Generator().manual_seed(0)
        self.register_buffer("rand_noise",
                             torch.randn([1, self.out_channels, 50 * 600],
                                         generator=gen),
                             persistent=False)  # max 600 s

    def solve_euler(self, x, t_span, mu, mask, spks, cond):
        """Fixed Euler ODE solver with classifier-free guidance (VoiceBox)."""
        assert self.inference_cfg_rate > 0
        t, _, dt = t_span[0], t_span[-1], t_span[1] - t_span[0]
        t = t.unsqueeze(dim=0)
        # unconditional branch (zeroed condition) runs alongside the conditional one
        mask_in = torch.cat([mask, mask], dim=0)
        mu_in = torch.cat([mu, torch.zeros_like(mu)], dim=0)
        spks_in = torch.cat([spks, torch.zeros_like(spks)], dim=0)
        cond_in = torch.cat([cond, torch.zeros_like(cond)], dim=0)

        for step in range(1, len(t_span)):
            dphi_dt = self.estimator(torch.cat([x, x], dim=0), mask_in, mu_in,
                                     torch.cat([t, t], dim=0), spks_in, cond_in)
            dphi_dt, cfg_dphi_dt = torch.split(dphi_dt, x.size(0), dim=0)
            dphi_dt = (1.0 + self.inference_cfg_rate) * dphi_dt \
                - self.inference_cfg_rate * cfg_dphi_dt
            x = x + dt * dphi_dt
            t = t + dt
            if step < len(t_span) - 1:
                dt = t_span[step + 1] - t
        return x

    @torch.inference_mode()
    def forward(self, mu, mask, spks, cond, n_timesteps=10, temperature=1.0):
        """mu: encoder output, (b, n_feats, t); mask: (b, 1, t) bool."""
        assert mu.size(2) <= self.rand_noise.size(2), "sequence exceeds the 600 s cap"
        z = self.rand_noise[:, :, :mu.size(2)].to(mu.dtype) * temperature
        t_span = torch.linspace(0, 1, n_timesteps + 1, device=mu.device, dtype=mu.dtype)
        t_span = 1 - torch.cos(t_span * 0.5 * torch.pi)  # cosine scheduling
        return self.solve_euler(z, t_span, mu, mask, spks, cond)


class CausalMaskedDiffWithXvec(torch.nn.Module):
    """Flow matching: 6561 semantic tokens -> 80-dim mel (50 Hz)."""

    def __init__(self, input_size: int = 512, output_size: int = 80, spk_embed_dim: int = 192,
                 vocab_size: int = 6561, encoder: torch.nn.Module = None,
                 decoder: torch.nn.Module = None):
        super().__init__()
        assert decoder is not None, "decoder required; use from_pretrained()"
        self.input_embedding = nn.Embedding(vocab_size, input_size)
        self.spk_embed_affine_layer = torch.nn.Linear(spk_embed_dim, output_size)
        self.encoder = UpsampleConformerEncoder() if encoder is None else encoder
        self.encoder_proj = torch.nn.Linear(self.encoder.output_size(), output_size)
        self.decoder = decoder
        # mel-frame upsample rate of the encoder's up_layer (25 Hz token -> 50 Hz mel)
        self.up_rate = int(self.encoder.up_layer.stride)

    @classmethod
    def from_pretrained(cls, flow_pt: str, map_location: str = "cpu"):
        """Load flow.pt from CosyVoice2-0.5B or Step-Audio-2-mini (auto-detected)."""
        state_dict = torch.load(flow_pt, map_location=map_location, weights_only=True)
        model = cls(decoder=CausalConditionalCFM(build_estimator(state_dict)))
        model.load_state_dict(state_dict, strict=True)
        return model

    @torch.inference_mode()
    def inference(self, token, token_len, prompt_token, prompt_token_len,
                  prompt_feat, embedding, n_timesteps: int = 10):
        """Non-streaming: [prompt_token; token] -> mel for the token part."""
        assert token.shape[0] == 1

        embedding = self.spk_embed_affine_layer(F.normalize(embedding, dim=1))

        # concat prompt and generated tokens
        total_len = prompt_token_len + token_len
        token = torch.concat([prompt_token, token], dim=1)
        mask = (~make_pad_mask(total_len)).unsqueeze(-1).to(embedding)
        token = self.input_embedding(torch.clamp(token, min=0)) * mask

        h, _ = self.encoder(token, total_len)
        h = self.encoder_proj(h)

        # condition: prompt mel placed at the front
        mel_len1 = prompt_feat.shape[1]
        mel_len2 = h.shape[1] - mel_len1
        conds = torch.zeros_like(h)
        conds[:, :mel_len1] = prompt_feat
        conds = conds.transpose(1, 2).contiguous()
        mask = (~make_pad_mask(torch.tensor([mel_len1 + mel_len2]))).to(h)

        feat = self.decoder(mu=h.transpose(1, 2).contiguous(), mask=mask.unsqueeze(1),
                            spks=embedding, cond=conds, n_timesteps=n_timesteps)
        feat = feat[:, :, mel_len1:]
        assert feat.shape[2] == mel_len2
        return feat
