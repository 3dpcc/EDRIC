import math

import torch


class ResNetBlock(torch.nn.Module):
    def __init__(self, ninp, nout):
        super().__init__()

        self.conv1 = torch.nn.Conv1d(ninp, nout, kernel_size=3, padding=1, stride=1)
        self.conv2 = torch.nn.Conv1d(nout, nout, kernel_size=3, padding=1, stride=1)

        self.gelu = torch.nn.GELU()

    def forward(self, x):
        x = x.permute(0, 2, 1)

        residual = x

        x = self.conv1(x)
        x = self.gelu(x)
        x = self.conv2(x)

        x = self.gelu(x + residual)

        x = x.permute(0, 2, 1)

        return x

class Conv3x3(torch.nn.Module):
    def __init__(self, ninp, nout):
        super().__init__()

        self.conv = torch.nn.Conv1d(ninp, nout, kernel_size=3, padding=1, stride=1)

    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = self.conv(x)
        x = x.permute(0, 2, 1)

        return x

class Conv5x5(torch.nn.Module):
    def __init__(self, ninp, nout):
        super().__init__()

        self.conv = torch.nn.Conv1d(ninp, nout, kernel_size=5, padding=2, stride=1)

    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = self.conv(x)
        x = x.permute(0, 2, 1)

        return x

class DownSample(torch.nn.Module):
    def __init__(self, ninp, nout, ratio):
        super().__init__()

        self.conv = torch.nn.Conv1d(ninp, nout, kernel_size=ratio, stride=ratio, bias=False)

    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = self.conv(x)
        x = x.permute(0, 2, 1)

        return x

class UpSample(torch.nn.Module):
    def __init__(self, ninp, nout, ratio):
        super().__init__()

        self.conv = torch.nn.ConvTranspose1d(ninp, nout, kernel_size=ratio, stride=ratio, bias=False)

    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = self.conv(x)
        x = x.permute(0, 2, 1)

        return x

def ste_round(x: torch.Tensor) -> torch.Tensor:
    return torch.round(x) - x.detach() + x

