"""A1–A5 as one configurable U-Net (docs/ARCHITECTURE.md). Instantiate with :func:`build_model`."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace
from typing import NamedTuple

import torch
from torch import nn

from brainsight.models.blocks import (
    AttentionGate,
    ClassificationHead,
    DoubleConv,
    TransformerBottleneck,
)

IN_CHANNELS = 3
IMAGE_SIZE = 256  # fixed: the Transformer position embedding has (256/16)² = 256 tokens
WIDTHS = (32, 64, 128, 256)  # encoder widths; bottleneck = 2 × 256


@dataclass(frozen=True)
class ArchSpec:
    code_name: str
    name: str
    attention_gates: bool
    transformer: bool
    classification: bool


ARCHITECTURES: dict[str, ArchSpec] = {
    "A1": ArchSpec("unet", "Standard U-Net", False, False, False),
    "A2": ArchSpec("attention_unet", "Attention U-Net", True, False, False),
    "A3": ArchSpec("transformer_unet", "U-Net + Transformer bottleneck", False, True, False),
    "A4": ArchSpec("hybrid_unet", "Hybrid Transformer Attention U-Net", True, True, False),
    "A5": ArchSpec("multitask_hybrid_unet", "BrainSight Multi-task Hybrid", True, True, True),
}


def resolve_arch(name: str) -> str:
    """Map an architecture ID ("A4") or code name ("hybrid_unet") to its ID."""
    key = str(name).strip()
    if key.upper() in ARCHITECTURES:
        return key.upper()
    for arch_id, spec in ARCHITECTURES.items():
        if spec.code_name == key.lower():
            return arch_id
    raise ValueError(f"unknown architecture {name!r}; expected one of {list(ARCHITECTURES)}")


@dataclass(frozen=True)
class ModelConfig:
    """Everything needed to rebuild a model. Widths and input size are fixed by the design."""

    arch: str = "A1"
    transformer_dropout: float = 0.1  # A3–A5
    gamma_init: float = 0.0  # A3–A5 residual scale γ at initialization (D-008)
    cls_dropout: float = 0.1  # A5

    def __post_init__(self):
        object.__setattr__(self, "arch", resolve_arch(self.arch))

    @property
    def spec(self) -> ArchSpec:
        return ARCHITECTURES[self.arch]

    def to_dict(self) -> dict:
        """JSON-ready config; derived fields (code name, components) are included for readers."""
        return {**asdict(self), **asdict(self.spec)}

    @classmethod
    def from_dict(cls, data: dict) -> ModelConfig:
        """Inverse of :meth:`to_dict`. Rejects unknown keys and derived fields that disagree."""
        config = cls(**{f.name: data[f.name] for f in fields(cls) if f.name in data})
        expected = config.to_dict()
        bad = sorted(k for k in data if k not in expected or data[k] != expected[k])
        if bad:
            raise ValueError(f"config keys unknown or inconsistent with {config.arch}: {bad}")
        return config


class ModelOutput(NamedTuple):
    seg_logits: torch.Tensor  # (B, 1, 256, 256) raw logits (no sigmoid)
    cls_logits: torch.Tensor | None = None  # (B, 1) raw slice logit, A5 only
    # α maps (B, 1, h, w) for skips at 256, 128, 64, 32 px; only with return_attention on A2/A4/A5
    attention: tuple[torch.Tensor, ...] | None = None


class BrainSightUNet(nn.Module):
    """Shared U-Net backbone (Deliverable 2 widths) plus the components ``config.arch`` enables.

    Module names match the notebook U-Net, so A1 state dicts are interchangeable with it and every
    A2–A5 state dict is A1's plus ``gates.*`` / ``transformer.*`` / ``classifier.*``.
    """

    def __init__(self, config: ModelConfig | None = None):
        super().__init__()
        self.config = config = config or ModelConfig()
        spec = config.spec
        c1, c2, c3, c4 = WIDTHS
        cb = 2 * c4
        self.enc1 = DoubleConv(IN_CHANNELS, c1)
        self.enc2 = DoubleConv(c1, c2)
        self.enc3 = DoubleConv(c2, c3)
        self.enc4 = DoubleConv(c3, c4)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = DoubleConv(c4, cb)
        self.up4 = nn.ConvTranspose2d(cb, c4, 2, stride=2)
        self.dec4 = DoubleConv(2 * c4, c4)
        self.up3 = nn.ConvTranspose2d(c4, c3, 2, stride=2)
        self.dec3 = DoubleConv(2 * c3, c3)
        self.up2 = nn.ConvTranspose2d(c3, c2, 2, stride=2)
        self.dec2 = DoubleConv(2 * c2, c2)
        self.up1 = nn.ConvTranspose2d(c2, c1, 2, stride=2)
        self.dec1 = DoubleConv(2 * c1, c1)
        self.output = nn.Conv2d(c1, 1, 1)
        # Gate i: skip of width c (encoder level i), gated by the coarser decoder feature (2c).
        self.gates = (
            nn.ModuleList(AttentionGate(c, 2 * c, c // 2) for c in WIDTHS)
            if spec.attention_gates
            else None
        )
        self.transformer = (
            TransformerBottleneck(
                cb,
                tokens=(IMAGE_SIZE // 16) ** 2,
                dropout=config.transformer_dropout,
                gamma_init=config.gamma_init,
            )
            if spec.transformer
            else None
        )
        self.classifier = (
            ClassificationHead(cb, dropout=config.cls_dropout) if spec.classification else None
        )

    def forward(self, x: torch.Tensor, return_attention: bool = False) -> ModelOutput:
        if x.ndim != 4 or tuple(x.shape[1:]) != (IN_CHANNELS, IMAGE_SIZE, IMAGE_SIZE):
            raise ValueError(f"expected input (B, 3, 256, 256), got {tuple(x.shape)}")
        if not x.is_floating_point():
            raise ValueError(f"expected a floating-point input, got {x.dtype}")
        skips, h = [], x
        for enc in (self.enc1, self.enc2, self.enc3, self.enc4):
            h = enc(h)
            skips.append(h)
            h = self.pool(h)
        z = self.bottleneck(h)
        if self.transformer is not None:
            z = self.transformer(z)
        stages = (
            (self.up1, self.dec1),
            (self.up2, self.dec2),
            (self.up3, self.dec3),
            (self.up4, self.dec4),
        )
        d, alphas = z, [None] * 4
        for i in (3, 2, 1, 0):
            skip = skips[i]
            if self.gates is not None:
                skip, alphas[i] = self.gates[i](skip, d)
            up, dec = stages[i]
            d = dec(torch.cat([up(d), skip], dim=1))
        cls_logits = self.classifier(z) if self.classifier is not None else None
        attention = tuple(alphas) if return_attention and self.gates is not None else None
        return ModelOutput(self.output(d), cls_logits, attention)


def build_model(config: ModelConfig | dict | str = "A1", **overrides) -> BrainSightUNet:
    """Build A1–A5: ``build_model("A4")``, ``build_model("hybrid_unet", gamma_init=0.01)``, or a
    saved ``config.to_dict()``.

    Weights are randomly initialized (PyTorch defaults; position embedding N(0, 0.02²) truncated).
    """
    if isinstance(config, dict):
        config = ModelConfig.from_dict(config)
    elif isinstance(config, str):
        config = ModelConfig(config)
    return BrainSightUNet(replace(config, **overrides))


def count_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)
