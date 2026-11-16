import torch
from librosa.filters import mel as librosa_mel_fn

_cache = {}  # (sampling_rate, n_fft, num_mels, fmin, fmax, win_size, device) -> (basis, win)


def mel_spectrogram(
        y, 
        n_fft=1920,
        num_mels=80, 
        sampling_rate=24000, 
        hop_size=480,
        win_size=1920, 
        fmin=0, 
        fmax=8000, 
        center=False
        ):
    key = (sampling_rate, n_fft, num_mels, fmin, fmax, win_size, str(y.device))
    if key not in _cache:
        basis = torch.from_numpy(librosa_mel_fn(
            sr=sampling_rate, n_fft=n_fft, n_mels=num_mels, fmin=fmin, fmax=fmax)).float()
        _cache[key] = (basis.to(y.device), torch.hann_window(win_size).to(y.device))
    basis, win = _cache[key]

    y = torch.nn.functional.pad(y, ((n_fft - hop_size) // 2,) * 2, mode="reflect")
    spec = torch.stft(y, n_fft, hop_length=hop_size, win_length=win_size,
                      window=win, center=center, return_complex=True)
    spec = torch.sqrt(torch.view_as_real(spec).pow(2).sum(-1) + 1e-9)
    return torch.log(torch.clamp(basis @ spec, min=1e-5))
