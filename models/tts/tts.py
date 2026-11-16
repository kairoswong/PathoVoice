import os

import requests
import torch

from vocoder.llm import CosyVoice2LLM
from vocoder.token2wav import Token2wav


_PKG_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_MS = "https://www.modelscope.cn/models/iic/CosyVoice2-0.5B/resolve/master"

# local name -> upstream name (upstream has no "_25hz" suffix)
_TOKENIZER_FILES = ("config.json", "tokenizer_config.json", "vocab.json", "merges.txt")
_TOKEN2WAV_FILES = {
    "campplus.onnx": "campplus.onnx",
    "flow.pt": "flow.pt",
    "hift.pt": "hift.pt",
    "speech_tokenizer_v2_25hz.onnx": "speech_tokenizer_v2.onnx",
}


def _resolve(path: str) -> str:
    """Resolve a default weight path against the repo root."""
    if os.path.isabs(path) or os.path.exists(path):
        return path
    cand = os.path.join(_PKG_ROOT, path)
    return cand if os.path.exists(cand) else path


def _ensure_weights(llm_pt: str, tokenizer_dir: str, token2wav_path: str) -> None:
    """Download any missing weight file from ModelScope."""
    files = [(llm_pt, "llm.pt")]
    files += [(os.path.join(tokenizer_dir, f), f"CosyVoice-BlankEN/{f}")
              for f in _TOKENIZER_FILES]
    files += [(os.path.join(token2wav_path, local), repo)
              for local, repo in _TOKEN2WAV_FILES.items()]
    for local, repo in files:
        if os.path.exists(local):
            continue
        url = f"{_MS}/{repo}"
        print(f"[CosyVoiceTTS] missing {local}, downloading {url}")
        os.makedirs(os.path.dirname(os.path.abspath(local)), exist_ok=True)
        tmp = local + ".part"
        with requests.get(url, stream=True, timeout=120) as r:
            r.raise_for_status()
            total = int(r.headers.get("Content-Length") or 0)
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    f.write(chunk)
                    if total:
                        print(f"\r[CosyVoiceTTS] {f.tell() / total:7.1%}",
                              end="", flush=True)
        print()
        os.replace(tmp, local)


class CosyVoiceTTS:
    def __init__(self,
                 llm_pt: str = "pretrained/CosyVoice2-0.5B/llm.pt",
                 tokenizer_dir: str = "pretrained/CosyVoice2-0.5B/CosyVoice-BlankEN",
                 token2wav_path: str = "pretrained/CosyVoice2-0.5B/token2wav",
                 device: str = "cuda",
                 float16: bool = True,
                 compile_model: bool = False):
        from transformers import AutoTokenizer

        self.device = device
        llm_pt, tokenizer_dir, token2wav_path = map(_resolve,
                                                    (llm_pt, tokenizer_dir,
                                                     token2wav_path))
        _ensure_weights(llm_pt, tokenizer_dir, token2wav_path)
        self.llm = CosyVoice2LLM(llm_pt).to(device).eval()
        if compile_model:
            self.llm.enable_compile()
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir)
        self.token2wav = Token2wav(token2wav_path, float16=float16, device=device)

    def prepare_prompt(self, prompt_wav: str) -> None:
        self.token2wav.prepare_prompt(prompt_wav)

    @torch.no_grad()
    def synthesize(self, text: str, prompt_wav: str, out: str = None,
                   top_k: int = 25, top_p: float = 0.8, n_timesteps: int = 10, seed: int = None, normalize=None) -> bytes:
        """
        Zero-shot synthesis: `text` spoken with the timbre of `prompt_wav`.
        Returns the 24 kHz wav bytes; writes to `out` when given.
        """
        if normalize is not None:
            text = normalize(text)
        if not text or not text.strip():
            raise ValueError("empty text: nothing to synthesize")
        if seed is not None:
            torch.manual_seed(seed)

        text_ids = self.tokenizer.encode(text)
        ys = self.llm.generate_speech(
            text_ids, min_len=2 * len(text_ids),
            max_len=max(20 * len(text_ids), 100), top_k=top_k, top_p=top_p)
        wav = self.token2wav(ys, prompt_wav, n_timesteps=n_timesteps)
        if out:
            os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
            with open(out, "wb") as f:
                f.write(wav)
        return wav
