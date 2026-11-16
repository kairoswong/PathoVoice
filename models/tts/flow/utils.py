import torch
import torch.nn.functional as F


class Transpose(torch.nn.Module):
    def __init__(self, dim0: int, dim1: int):
        super().__init__()
        self.dims = (dim0, dim1)

    def forward(self, x: torch.Tensor):
        return torch.transpose(x, *self.dims)


class CausalConv1d(torch.nn.Conv1d):
    """Conv1d with left-only padding — strictly causal, no lookahead."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int):
        super().__init__(in_channels, out_channels, kernel_size)
        self.causal_padding = (kernel_size - 1, 0)

    def forward(self, x: torch.Tensor):
        return super().forward(F.pad(x, self.causal_padding))
