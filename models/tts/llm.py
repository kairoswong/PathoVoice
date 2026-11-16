import os

import torch
import torch.nn as nn

EOS_ID = 6561


class LoRALinear(nn.Module):
    """Manual LoRA (no peft dependency). B starts at 0 => identity at init."""

    def __init__(self, base: nn.Linear, r: int = 16, alpha: float = 32.0):
        super().__init__()
        self.base = base.requires_grad_(False)
        d_out, d_in = base.weight.shape
        self.lora_A = nn.Parameter(torch.randn(r, d_in) * (1.0 / d_in))
        self.lora_B = nn.Parameter(torch.zeros(d_out, r))
        self.scale = alpha / r

    def forward(self, x):
        return self.base(x) + (x @ self.lora_A.T @ self.lora_B.T) * self.scale


def apply_lora(model, r=16, alpha=32.0, targets=("q_proj", "k_proj", "v_proj", "o_proj")):
    n = 0
    for layer in model.model.layers:
        attn = layer.self_attn
        for name in targets:
            setattr(attn, name, LoRALinear(getattr(attn, name), r, alpha))
            n += 1
    return n


class CosyVoice2LLM(nn.Module):
    def __init__(self, llm_pt: str = "pretrained/CosyVoice2-0.5B/llm.pt"):
        super().__init__()
        from transformers import Qwen2Config, Qwen2ForCausalLM

        sd = torch.load(llm_pt, map_location="cpu", weights_only=False)
        mapped = {"model." + k.removeprefix("llm.model.model."): v
                  for k, v in sd.items() if k.startswith("llm.model.model.")}
        mapped["lm_head.weight"] = sd["llm.model.lm_head.weight"]
        cfg = Qwen2Config(hidden_size=896, intermediate_size=4864,
                          num_hidden_layers=24, num_attention_heads=14,
                          num_key_value_heads=2, vocab_size=151936,
                          sliding_window=None)
        cfg.use_sliding_window = False
        self.llm = Qwen2ForCausalLM(cfg)
        missing, unexpected = self.llm.load_state_dict(mapped, strict=False)
        assert not unexpected, f"unexpected keys: {unexpected[:4]}"
        assert not [k for k in missing if "rotary" not in k], f"missing: {missing[:4]}"
        self.llm.eval().requires_grad_(False)

        # lm_head audio rows degenerate -> dedicated frozen head
        self.llm_decoder = nn.Linear(896, 6564)
        self.llm_decoder.load_state_dict(
            {"weight": sd["llm_decoder.weight"], "bias": sd["llm_decoder.bias"]})
        self.llm_decoder.requires_grad_(False)

        self.speech_embedding = nn.Embedding.from_pretrained(
            sd["speech_embedding.weight"].float(), freeze=True)
        self.llm_embedding = nn.Embedding.from_pretrained(
            sd["llm_embedding.weight"].float(), freeze=True)  # [sos, task_id]

    @torch.inference_mode()
    def generate_speech(self, text_ids: list, min_len: int, max_len: int,
                        top_k: int = 25, top_p: float = 0.8,
                        win: int = 10, max_reject: int = 8) -> list:
        """[sos, text, task_id] -> speech tokens; text_ids = target text only."""
        device = next(self.llm.parameters()).device
        e = self.llm_embedding.weight
        te = self.llm.model.embed_tokens(torch.tensor([text_ids], device=device))[0]
        out = self.llm.model(inputs_embeds=torch.cat(
            [e[:1], te, e[1:2]]).unsqueeze(0), use_cache=True)
        past = out.past_key_values
        ys = []
        for _ in range(max_len):
            lg = self.llm_decoder(out.last_hidden_state[:, -1]).float().log_softmax(-1)[0]
            cut = EOS_ID if len(ys) < min_len else EOS_ID + 1
            lg[cut:] = float("-inf")  # ignore_eos before min_len, stop set {6561} after
            top = self._ras_pick(lg, ys, top_k, top_p, win, max_reject)
            if top >= EOS_ID:
                break
            ys.append(top)
            emb = self.speech_embedding(torch.tensor([[top]], device=device))
            out = self.llm.model(inputs_embeds=emb, past_key_values=past, use_cache=True)
            past = out.past_key_values
        return ys

    def enable_compile(self):
        """torch.compile the transformer (decode loop is CPU-launch-bound, ~2.3x
        faster after compile). Call AFTER .to(device): compiling first would
        recompile on the device move. First call per process pays compilation
        (~1min warm cache, several minutes cold); artifacts persist in
        TORCHINDUCTOR_CACHE_DIR (default here: ~/.cache/vibratalkie/inductor)."""
        os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR",
                              os.path.expanduser("~/.cache/vibratalkie/inductor"))
        self.llm.model.forward = torch.compile(self.llm.model.forward, dynamic=True)

    @staticmethod
    def _ras_pick(lg, ys, top_k, top_p, win, max_reject):
        """Nucleus(top-p)/top-k pick; resample if it repeats within the last
        `win` tokens (up to max_reject rounds)."""
        def pick():
            # topk == first top_k of the full descending sort, but O(n) not O(n log n)
            sv, si = lg.softmax(-1).topk(top_k)
            cum = sv.double().cumsum(-1) - sv.double()
            keep = (cum < top_p)
            return si[keep][sv[keep].multinomial(1)].item()
        top = pick()
        for _ in range(max_reject):
            if top not in ys[-win:]:
                break
            lg[top] = float("-inf")
            top = pick()
        return top
