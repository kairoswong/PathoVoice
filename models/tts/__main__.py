import argparse
import os

import torch

from vocoder.tts import CosyVoiceTTS


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--text", default=None, help="text to synthesize")
    ap.add_argument("--text_file", default=None,
                    help="utf-8 file, one utterance per line (batch mode)")
    ap.add_argument("--prompt_wav", required=True,
                    help="reference wav providing the target timbre (>=3s "
                         "clean speech recommended)")
    ap.add_argument("--out", default="output/tts/out.wav",
                    help="output wav (single mode)")
    ap.add_argument("--out_dir", default="output/tts/batch",
                    help="output dir (batch mode, files <i:04d>.wav)")
    ap.add_argument("--llm_pt", default="pretrained/CosyVoice2-0.5B/llm.pt")
    ap.add_argument("--tokenizer", default="pretrained/CosyVoice2-0.5B/CosyVoice-BlankEN")
    ap.add_argument("--token2wav_path", default="pretrained/CosyVoice2-0.5B/token2wav")
    ap.add_argument("--top_k", type=int, default=25)
    ap.add_argument("--top_p", type=float, default=0.8)
    ap.add_argument("--n_timesteps", type=int, default=10,
                    help="flow ODE steps (more = better quality, slower)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--fp32", action="store_true",
                    help="disable fp16 flow (slower, more faithful)")
    args = ap.parse_args()

    if not args.text and not args.text_file:
        ap.error("one of --text / --text_file is required")
    torch.manual_seed(args.seed)

    tts = CosyVoiceTTS(args.llm_pt, args.tokenizer, args.token2wav_path,
                       float16=not args.fp32)
    tts.prepare_prompt(args.prompt_wav)
    print(f"[tts] prompt: {args.prompt_wav}")

    if args.text_file:
        texts = [ln.strip() for ln in open(args.text_file, encoding="utf-8")
                 if ln.strip()]
        os.makedirs(args.out_dir, exist_ok=True)
        for i, text in enumerate(texts):
            out = os.path.join(args.out_dir, f"{i:04d}.wav")
            wav = tts.synthesize(text, args.prompt_wav, out=out,
                                 top_k=args.top_k, top_p=args.top_p,
                                 n_timesteps=args.n_timesteps,
                                 seed=args.seed + i)
            print(f"[tts] {i:04d}: '{text}' -> {len(wav)} bytes -> {out}")
        print(f"[tts] done: {len(texts)} wavs -> {args.out_dir}")
    else:
        wav = tts.synthesize(args.text, args.prompt_wav, out=args.out,
                             top_k=args.top_k, top_p=args.top_p,
                             n_timesteps=args.n_timesteps, seed=args.seed)
        print(f"[tts] '{args.text}' -> {len(wav)} bytes -> {args.out}")


if __name__ == "__main__":
    main()
