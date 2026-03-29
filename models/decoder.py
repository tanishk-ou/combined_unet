"""Learnable upsampling block."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class UpProjection(nn.Module):
    """2x spatial upsampling using learnable asymmetric convolutions."""

    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.a = nn.Conv2d(in_channels, out_channels, (3, 3), padding=(1, 1))
        self.b = nn.Conv2d(in_channels, out_channels, (2, 3), padding=(0, 1))
        self.c = nn.Conv2d(in_channels, out_channels, (3, 2), padding=(1, 0))
        self.d = nn.Conv2d(in_channels, out_channels, (2, 2), padding=(0, 0))

        self.dropout = nn.Dropout(dropout, inplace=False)
        self.lrelu = nn.LeakyReLU(0.1, inplace=False)
        self.residual_conv = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.final_conv = nn.Conv2d(out_channels, out_channels, 1)
        self.norm = nn.InstanceNorm2d(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, _, H, W = x.shape

        a = self.a(x)
        b = self.b(x)
        c = self.c(x)
        d = self.d(x)

        b = F.pad(b, (0, 0, 0, 1), mode='reflect')
        c = F.pad(c, (0, 1, 0, 0), mode='reflect')
        d = F.pad(d, (0, 1, 0, 1), mode='reflect')

        out = torch.zeros(B, a.size(1), H * 2, W * 2, device=x.device, dtype=x.dtype)
        out[:, :, 0::2, 0::2] = a
        out[:, :, 0::2, 1::2] = b
        out[:, :, 1::2, 0::2] = c
        out[:, :, 1::2, 1::2] = d

        residual = self.residual_conv(self.lrelu(out))
        out = out + residual
        out = self.dropout(out)
        out = self.final_conv(self.lrelu(out))
        return self.norm(out)
