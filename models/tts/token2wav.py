import io
import os

import onnxruntime
import s3tokenizer
import torch
import torchaudio
import torchaudio.compliance.kaldi as kaldi

from vocoder.audio import mel_spectrogram
from vocoder.flow import CausalMaskedDiffWithXvec
from vocoder.hifigan import HiFTGenerator

_SR_WAV = 24000     # flow prompt-mel + output wav
_SR_PROMPT = 16000  # speech tokenizer + campplus


def _resample(wave, sr, target):
    if sr == target:
        return wave
    return torchaudio.transforms.Resample(orig_freq=sr, new_freq=target)(wave)


class Token2wav:
    def __init__(self, model_path, float16=False, device="cuda"):
        if device != "cuda":
            raise ValueError("Token2wav requires CUDA (s3tokenizer ONNX backend)")
        self.device, self.float16 = device, float16

        self.audio_tokenizer = s3tokenizer.load_model(
            os.path.join(model_path, "speech_tokenizer_v2_25hz.onnx")).cuda().eval()
        opts = onnxruntime.SessionOptions()
        opts.intra_op_num_threads = 1
        self.spk_model = onnxruntime.InferenceSession(
            os.path.join(model_path, "campplus.onnx"), sess_options=opts,
            providers=["CPUExecutionProvider"])

        self.flow = CausalMaskedDiffWithXvec.from_pretrained(
            os.path.join(model_path, "flow.pt")).cuda().eval()
        self.hift = HiFTGenerator()
        sd = torch.load(os.path.join(model_path, "hift.pt"), map_location="cpu", weights_only=True)
        # ckpt nests generator weights under a "generator." prefix
        self.hift.load_state_dict({k.removeprefix("generator."): v for k, v in sd.items()})
        self.hift.cuda().eval()

        self.cache = {}  # (path, mtime) -> timbre condition

    @torch.no_grad()
    def prepare_prompt(self, prompt_wav):
        """(tokens, lens, spk emb, mel) for prompt_wav; cached per (path, mtime)."""
        key = (prompt_wav, os.path.getmtime(prompt_wav))
        if key in self.cache:
            return self.cache[key]

        audio, sr = torchaudio.load(prompt_wav, backend="soundfile")
        audio = audio.mean(dim=0)
        a16 = _resample(audio, sr, _SR_PROMPT)
        a24 = _resample(audio, sr, _SR_WAV)

        # 25 Hz speech tokens + campplus speaker embedding
        mels = s3tokenizer.log_mel_spectrogram(a16)
        mels, mels_lens = s3tokenizer.padding([mels])
        prompt_tokens, prompt_tokens_lens = self.audio_tokenizer.quantize(
            mels.cuda(), mels_lens.cuda())
        spk_feat = kaldi.fbank(a16.unsqueeze(0), num_mel_bins=80, dither=0,
                               sample_frequency=_SR_PROMPT)
        spk_feat -= spk_feat.mean(dim=0, keepdim=True)
        spk_emb = torch.from_numpy(self.spk_model.run(
            None, {self.spk_model.get_inputs()[0].name: spk_feat.unsqueeze(0).numpy()}
        )[0]).to(self.device)

        # prompt mel (50 Hz), aligned to token frames * up_rate
        prompt_mels = mel_spectrogram(a24.unsqueeze(0)).transpose(1, 2)  # [1, T, 80]
        target_len = prompt_tokens.shape[1] * self.flow.up_rate
        prompt_mels = prompt_mels[:, :target_len].to(self.device)
        prompt_mels = torch.nn.functional.pad(
            prompt_mels, (0, 0, 0, target_len - prompt_mels.shape[1]), mode="replicate")

        self.cache[key] = (prompt_tokens, prompt_tokens_lens, spk_emb, prompt_mels)
        return self.cache[key]

    @torch.no_grad()
    def __call__(self, generated_speech_tokens, prompt_wav, n_timesteps=10):
        """list[int] | tensor of speech tokens + prompt wav -> wav bytes (24 kHz)."""
        if len(generated_speech_tokens) == 0:
            raise ValueError("no speech tokens to vocode")
        prompt_tokens, prompt_tokens_lens, spk_emb, prompt_mels = \
            self.prepare_prompt(prompt_wav)
        tokens = torch.as_tensor(generated_speech_tokens, dtype=torch.int32,
                                 device=self.device).unsqueeze(0)
        token_lens = torch.tensor([tokens.shape[1]], dtype=torch.int32, device=self.device)

        with torch.autocast("cuda", dtype=torch.float16, enabled=self.float16):
            mel = self.flow.inference(tokens, token_lens, prompt_tokens,
                                      prompt_tokens_lens, prompt_mels, spk_emb, n_timesteps)
            wav, _ = self.hift(speech_feat=mel)
            
        buf = io.BytesIO()
        torchaudio.save(buf, wav.cpu(), sample_rate=_SR_WAV, format="wav")
        return buf.getvalue()
