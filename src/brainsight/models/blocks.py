"""Building blocks shared by A1–A5 (docs/ARCHITECTURE.md §3–4)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class DoubleConv(nn.Module):
    """2 × [3×3 conv (no bias) → BatchNorm → ReLU], as in Deliverable 2.

    Kept as ``self.layers`` so state-dict keys match the notebook U-Net (``enc1.layers.0.weight``).
    """

    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.ReLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class AttentionGate(nn.Module):
    """Additive spatial attention gate (Oktay et al., 2018), gating signal from the coarser level.

    ``x``: skip feature (B, C_x, H, W). ``g``: decoder feature one level coarser (B, C_g, H/2, W/2).
    ``x`` is brought to the gating resolution by a 2×2 stride-2 conv (the paper's θ_x), summed with
    the 1×1-projected ``g``, ReLU, 1×1 conv to one channel, sigmoid; the coarse coefficient map is
    bilinearly up-sampled to (H, W) and multiplies ``x``. Returns (gated x, α) with α ∈ [0, 1].
    """

    def __init__(self, c_x: int, c_g: int, c_int: int):
        super().__init__()
        self.theta_x = nn.Conv2d(c_x, c_int, kernel_size=2, stride=2, bias=False)
        self.phi_g = nn.Conv2d(c_g, c_int, kernel_size=1)
        self.psi = nn.Conv2d(c_int, 1, kernel_size=1)

    def forward(self, x: torch.Tensor, g: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        alpha = torch.sigmoid(self.psi(F.relu(self.theta_x(x) + self.phi_g(g))))
        # Bilinear interpolation is a convex combination, so α stays in [0, 1].
        alpha = F.interpolate(alpha, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return x * alpha.to(x.dtype), alpha


class TransformerBottleneck(nn.Module):
    """Global self-attention over the 16 × 16 bottleneck tokens with gated residual fusion.

    z = c + γ · Conv1×1(256→512)(LN(Encoder(Conv1×1(512→256)(c) + P)))   (D-008: pre-norm, γ₀ = 0).
    Tokens are the H·W spatial positions of one sample (batch_first): attention never mixes samples.
    """

    def __init__(
        self,
        channels: int = 512,
        dim: int = 256,
        tokens: int = 256,
        depth: int = 2,
        heads: int = 8,
        mlp_dim: int = 512,
        dropout: float = 0.1,
        gamma_init: float = 0.0,
    ):
        super().__init__()
        self.proj_in = nn.Conv2d(channels, dim, 1)
        self.pos_embed = nn.Parameter(torch.zeros(1, tokens, dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        layer = nn.TransformerEncoderLayer(
            dim, heads, mlp_dim, dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(
            layer, depth, norm=nn.LayerNorm(dim), enable_nested_tensor=False
        )
        self.proj_out = nn.Conv2d(dim, channels, 1)
        self.gamma = nn.Parameter(torch.tensor(float(gamma_init)))

    def forward(self, c: torch.Tensor) -> torch.Tensor:
        b, _, h, w = c.shape
        t = self.proj_in(c).flatten(2).transpose(1, 2) + self.pos_embed  # (B, H·W, dim)
        t = self.encoder(t).transpose(1, 2).reshape(b, -1, h, w)
        return c + self.gamma * self.proj_out(t)


class ClassificationHead(nn.Sequential):
    """A5 slice-level head: GAP → Linear(512→128) → ReLU → Dropout → Linear(128→1) raw logit."""

    def __init__(self, channels: int = 512, hidden: int = 128, dropout: float = 0.1):
        super().__init__(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )
