"""Presentation helpers for the M9 final notebook: paths, artifacts, tables, figures, diagrams.

Scientific logic (models, losses, metrics, quantification, reporting) comes from ``brainsight``.
This module only reads saved artifacts and draws schematic diagrams; it trains and evaluates
nothing.

Private mode (``BRAINSIGHT_NOTEBOOK_PRIVATE=1``) shows patient-derived images (MRI slices, predicted
masks, app screenshots) from git-ignored ``data/``. The public notebook never displays them (D-016).
"""

from __future__ import annotations

import json
import os
from functools import cache
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import HTML, Image, Markdown, display
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


def _root() -> Path:
    here = Path.cwd().resolve()
    for p in (here, *here.parents):
        if (p / "pyproject.toml").exists() and (p / "src" / "brainsight").is_dir():
            return p
    raise FileNotFoundError("start the notebook from inside the BrainSight repository")


ROOT = _root()
EVIDENCE = ROOT / "docs" / "evidence"
FIGURES = ROOT / "docs" / "figures" / "m5"
PRIVATE_EVAL = ROOT / "data" / "evaluation" / "m5"
SCREENSHOTS = ROOT / "data" / "screenshots" / "m8"
CACHE = ROOT / "data" / "cache" / "lgg_v2_slices.npz"
PRIVATE = os.environ.get("BRAINSIGHT_NOTEBOOK_PRIVATE") == "1"
SHOWN_PRIVATE: list[str] = []  # patient-derived images displayed (must stay empty in public builds)

ARCHS = ("A1", "A2", "A3", "A4", "A5")
NAMES = {
    "A1": "Standard U-Net",
    "A2": "Attention U-Net",
    "A3": "U-Net + Transformer bottleneck",
    "A4": "Hybrid Transformer Attention U-Net",
    "A5": "Multi-task Hybrid U-Net",
}

plt.rcParams.update(
    {"figure.dpi": 110, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False}
)


def rel(path: Path | str) -> str:
    """Repository-relative POSIX path (no machine-specific prefix in any output)."""
    return Path(path).resolve().relative_to(ROOT).as_posix()


@cache
def evidence(name: str) -> dict:
    return json.loads((EVIDENCE / name).read_text(encoding="utf-8"))


@cache
def repo_json(relpath: str) -> dict:
    """A committed JSON file by repository-relative path (configs, split manifest, protocol)."""
    return json.loads((ROOT / relpath).read_text(encoding="utf-8"))


def final() -> dict:
    return evidence("m5_final_evaluation.json")


def mean_sd(d: dict, digits: int = 4) -> str:
    return f"{d['mean']:.{digits}f} ± {d['sd']:.{digits}f}"


def arch_table(subset: str, metrics: dict[str, str], digits: int = 4) -> pd.DataFrame:
    """Mean ± sample SD over seeds 42/43/44 per architecture, read from the final evaluation."""
    per_arch = final()["subsets"][subset]["per_arch"]
    rows = []
    for a in ARCHS:
        m = per_arch[a]["metrics"]
        row = {"Arch": a, "Name": NAMES[a]}
        row |= {lab: mean_sd(m[key], digits) if key in m else "–" for lab, key in metrics.items()}
        rows.append(row)
    return pd.DataFrame(rows)


def show(df: pd.DataFrame, caption: str | None = None, source: str | None = None) -> None:
    styler = df.style.hide(axis="index").set_table_attributes('class="bs-table"')
    if caption:
        styler = styler.set_caption(caption)
    display(HTML(styler.to_html()))
    if source:
        display(Markdown(f"<small>Source: `{source}`</small>"))


def style() -> None:
    """Typography shared by the executed notebook and its HTML export."""
    display(
        HTML(
            "<style>"
            ".bs-table{border-collapse:collapse;font-size:12px;margin:6px 0 2px 0}"
            ".bs-table caption{caption-side:top;text-align:left;font-weight:600;padding:4px 0}"
            ".bs-table th,.bs-table td{padding:3px 9px;border-bottom:1px solid #ddd;"
            "text-align:right}"
            ".bs-table th{background:#f3f4f6}"
            ".bs-table td:nth-child(-n+2),.bs-table th:nth-child(-n+2){text-align:left}"
            ".bs-note{border-left:3px solid #8a8f98;padding:6px 10px;background:#f7f7f8;"
            "font-size:12px}"
            "</style>"
        )
    )


def note(text: str) -> None:
    display(HTML(f'<div class="bs-note">{text}</div>'))


def figure(name: str, caption: str, width: int = 900) -> None:
    """A committed aggregate figure from ``docs/figures/m5`` (no patient-derived pixels)."""
    path = FIGURES / name
    display(Image(filename=str(path), width=width))
    display(Markdown(f"*{caption}* <small>Source: `{rel(path)}`</small>"))


def private_figure(path: Path, caption: str, width: int = 900) -> bool:
    """Show a patient-derived image only in private mode; otherwise say where it lives."""
    if PRIVATE and path.exists():
        SHOWN_PRIVATE.append(rel(path))
        display(Image(filename=str(path), width=width))
        display(Markdown(f"*{caption}* <small>Private artifact: `{rel(path)}`</small>"))
        return True
    reason = (
        "missing on this machine (git-ignored; produced by the M5 evaluation)"
        if PRIVATE
        else "withheld from the public notebook (patient-derived image; dataset licence, D-016)"
    )
    note(f"<b>{caption}</b><br>Figure {reason}: <code>{rel(path)}</code>.")
    return False


# ------------------------------------------------------------------------------ diagrams

COLORS = {
    "io": "#ffffff",
    "conv": "#dce8f5",
    "down": "#eef0f2",
    "up": "#e1f1e3",
    "gate": "#fde3c3",
    "transformer": "#e7dcf3",
    "head": "#f7d9d9",
    "loss": "#fff4c2",
    "data": "#e9f4f4",
}


def _box(ax, x, y, w, h, text, kind="conv", fs=7.2):
    ax.add_patch(
        FancyBboxPatch(
            (x - w / 2, y - h / 2),
            w,
            h,
            boxstyle="round,pad=0.02,rounding_size=0.08",
            fc=COLORS[kind],
            ec="#3a3f47",
            lw=0.8,
        )
    )
    ax.text(x, y, text, ha="center", va="center", fontsize=fs)


def _arrow(ax, p, q, text=None, ls="-", color="#3a3f47", rad=0.0, fs=6.5, offset=(0, 0.14)):
    ax.add_patch(
        FancyArrowPatch(
            p,
            q,
            arrowstyle="-|>",
            mutation_scale=9,
            color=color,
            lw=0.9,
            linestyle=ls,
            connectionstyle=f"arc3,rad={rad}",
            shrinkA=1,
            shrinkB=1,
        )
    )
    if text:
        mx, my = (p[0] + q[0]) / 2 + offset[0], (p[1] + q[1]) / 2 + offset[1]
        ax.text(mx, my, text, ha="center", va="bottom", fontsize=fs, color=color)


def _canvas(w, h, xlim, ylim, title=None):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=10, loc="left")
    return fig, ax


def _shape(s) -> str:
    return "×".join(str(v) for v in s)


def unet_diagram(arch: str, shapes: dict[str, tuple], gates: bool, transformer: bool, head: bool):
    """Encoder–decoder schematic of one architecture; shapes come from a real forward pass."""
    fig, ax = _canvas(14, 6.6, (-0.2, 18.6), (-1.6, 10.0), f"{arch} — {NAMES[arch]}")
    enc = {"enc1": (2.9, 9), "enc2": (3.6, 7), "enc3": (4.3, 5), "enc4": (5.0, 3)}
    dec = {"dec1": (13.1, 9), "dec2": (12.4, 7), "dec3": (11.7, 5), "dec4": (11.0, 3)}
    bott = (8.0, 1.2)
    w, h = 2.5, 0.95
    _box(ax, 0.75, 9, 1.4, h, f"input\n{_shape(shapes['input'])}", "io")
    _arrow(ax, (1.45, 9), (2.9 - w / 2, 9))
    widths = {"enc1": "3→32", "enc2": "32→64", "enc3": "64→128", "enc4": "128→256"}
    for name, (x, y) in enc.items():
        _box(ax, x, y, w, h, f"{name}: DoubleConv {widths[name]}\n{_shape(shapes[name])}")
    for a, b in zip(list(enc.values()), [*list(enc.values())[1:], bott], strict=True):
        _arrow(
            ax, (a[0], a[1] - h / 2), (b[0] - 0.3, b[1] + h / 2), "max-pool 2×2", offset=(-0.55, 0)
        )
    _box(ax, *bott, 3.4, h, f"bottleneck: DoubleConv 256→512\n{_shape(shapes['bottleneck'])}")
    dwidths = {"dec4": "512→256", "dec3": "256→128", "dec2": "128→64", "dec1": "64→32"}
    for name, (x, y) in dec.items():
        _box(ax, x, y, w, h, f"{name}: DoubleConv {dwidths[name]}\n{_shape(shapes[name])}", "up")
    src = bott
    if transformer:
        tpos = (8.0, -0.75)
        _box(
            ax,
            *tpos,
            5.4,
            1.0,
            "Transformer bottleneck (2 pre-norm layers, 8 heads)\n"
            "z = c + γ·Conv1×1(T(c)),  256 tokens × 256",
            "transformer",
        )
        _arrow(ax, (bott[0] - 0.4, bott[1] - h / 2), (tpos[0] - 0.4, tpos[1] + 0.5))
        _arrow(ax, (tpos[0] + 0.4, tpos[1] + 0.5), (bott[0] + 0.4, bott[1] - h / 2), "z", fs=7)
    if head:
        hpos = (14.2, -0.75)
        _box(
            ax,
            *hpos,
            4.4,
            1.0,
            "classification head: GAP → FC 512→128 → ReLU\n→ Dropout 0.1 → FC 128→1 → slice logit",
            "head",
        )
        _arrow(ax, (10.7, -0.75), (hpos[0] - 2.2, hpos[1]), "z")
    ups = [src, *list(dec.values())[::-1][:-1]]
    for a, b in zip(ups, list(dec.values())[::-1], strict=True):
        _arrow(ax, (a[0] + 0.3, a[1] + h / 2), (b[0], b[1] - h / 2), "ConvT 2×2 ↑", offset=(0.6, 0))
    for level, ((ex, ey), (dx, dy)) in enumerate(
        zip(enc.values(), dec.values(), strict=True), start=1
    ):
        if gates:
            gx = 8.0
            _box(ax, gx, ey, 0.75, 0.6, f"AG{level}", "gate", fs=7)
            _arrow(ax, (ex + w / 2, ey), (gx - 0.38, ey), "skip", ls="--")
            _arrow(ax, (gx + 0.38, ey), (dx - w / 2, dy), "x·α (concat)", ls="--")
            g = bott if level == 4 else list(dec.values())[level]
            _arrow(ax, (g[0] - 0.5, g[1] + h / 2), (gx + 0.1, ey - 0.3), ls=":", color="#b0651a")
        else:
            _arrow(ax, (ex + w / 2, ey), (dx - w / 2, dy), "skip (concatenate)", ls="--")
    _box(ax, 15.55, 9, 2.0, h, f"1×1 conv\nlogits {_shape(shapes['output'])}", "io")
    _arrow(ax, (13.1 + w / 2, 9), (15.55 - 1.0, 9))
    _box(ax, 17.65, 9, 1.6, h, "σ(·) > 0.5\nbinary mask", "io")
    _arrow(ax, (15.55 + 1.0, 9), (17.65 - 0.8, 9))
    handles = [
        plt.Rectangle((0, 0), 1, 1, fc=COLORS[k], ec="#3a3f47", lw=0.6)
        for k in ("conv", "up", "gate", "transformer", "head")
    ]
    labels = ["encoder", "decoder", "attention gate", "Transformer", "classification head"]
    ax.legend(handles, labels, loc="lower left", fontsize=7, frameon=False, ncol=1)
    plt.show()


def attention_gate_diagram():
    """Additive attention gate at the deepest skip (A2/A4/A5), as implemented in AttentionGate."""
    fig, ax = _canvas(12.5, 3.4, (0, 16), (0, 4.4), "Additive attention gate (deepest level)")
    b = 1.0
    _box(ax, 1.2, 3.3, 2.0, 0.8, "skip x\n256×32×32", "conv")
    _box(ax, 1.2, 1.1, 2.0, 0.8, "gating g (coarser)\n512×16×16", "up")
    _box(ax, 4.2, 3.3, 2.5, 0.8, "θx: conv 2×2, stride 2\nno bias → 128×16×16", "gate")
    _box(ax, 4.2, 1.1, 2.5, 0.8, "φg: conv 1×1\n→ 128×16×16", "gate")
    _box(ax, 6.6, 2.2, 0.8, 0.7, "+ , ReLU", "gate")
    _box(ax, 8.4, 2.2, 1.9, 0.8, "ψ: conv 1×1 → 1\nsigmoid", "gate")
    _box(ax, 10.6, 2.2, 1.9, 0.8, "bilinear upsample\n1×16×16 → 1×32×32", "gate")
    _box(ax, 12.6, 3.3, 0.9, 0.7, "x · α", "gate")
    _box(ax, 14.7, 3.3, 2.1, 0.8, "gated skip x̂\n256×32×32 → concat", "up")
    _arrow(ax, (2.2, 3.3), (2.95, 3.3))
    _arrow(ax, (2.2, 1.1), (2.95, 1.1))
    _arrow(ax, (5.45, 3.3), (6.3, 2.5))
    _arrow(ax, (5.45, 1.1), (6.3, 1.9))
    _arrow(ax, (7.0, 2.2), (7.45, 2.2))
    _arrow(ax, (9.35, 2.2), (9.65, 2.2))
    _arrow(ax, (11.55, 2.2), (12.3, 3.0), "α ∈ [0, 1]", offset=(0.4, -0.1))
    _arrow(ax, (2.2, 3.55), (12.15, 3.55), rad=-0.08, ls="--")
    _arrow(ax, (13.05, 3.3), (13.65, 3.3))
    ax.text(
        b,
        0.25,
        "Same structure at every level with F_int = C/2 (128, 64, 32, 16); "
        "the gating signal is always the decoder feature one level coarser.",
        fontsize=7,
    )
    plt.show()


def transformer_diagram():
    """Transformer bottleneck of A3/A4/A5 (TransformerBottleneck)."""
    fig, ax = _canvas(
        12.5, 3.6, (0, 16), (0, 4.6), "Transformer bottleneck with gated residual fusion"
    )
    steps = [
        (1.0, "c\n512×16×16", "conv"),
        (2.9, "conv 1×1\n512→256", "transformer"),
        (4.8, "flatten\n256 tokens × 256", "transformer"),
        (6.7, "+ P (learnable\n256×256)", "transformer"),
        (8.9, "2 × encoder layer\npre-norm, 8 heads", "transformer"),
        (11.0, "LayerNorm,\nreshape 256×16×16", "transformer"),
        (13.0, "conv 1×1\n256→512, × γ", "transformer"),
        (15.0, "z = c + γ·(…)\n512×16×16", "up"),
    ]
    for x, text, kind in steps:
        _box(ax, x, 3.3, 1.75, 0.9, text, kind)
    for (x0, _, _), (x1, _, _) in zip(steps, steps[1:], strict=False):
        _arrow(ax, (x0 + 0.88, 3.3), (x1 - 0.88, 3.3))
    _arrow(ax, (1.0, 2.85), (15.0, 2.85), ls="--", rad=0.12)
    ax.text(3.2, 2.3, "residual path (identity)", fontsize=6.5, color="#3a3f47")
    _box(
        ax,
        8.9,
        0.75,
        7.6,
        1.0,
        "encoder layer:  u = t + MHSA(LN(t)),   t' = u + MLP(LN(u)),   "
        "MLP: 256→512 (GELU)→256, dropout 0.1",
        "transformer",
        fs=7.5,
    )
    _arrow(ax, (8.9, 2.85), (8.9, 1.25), ls=":")
    plt.show()


def flow_diagram(
    rows: list[list[tuple[str, str]]],
    title: str,
    width: float = 12.5,
    notes: list[str] | None = None,
):
    """Rows of boxes read left to right; the last box of a row feeds the first of the next."""
    n = max(len(r) for r in rows)
    height = 1.15 * len(rows) + 0.6 + 0.25 * len(notes or [])
    fig, ax = _canvas(
        width, height, (0, n * 2.0), (-0.3 - 0.35 * len(notes or []), len(rows) * 1.4), title
    )
    prev = None
    for i, row in enumerate(rows):
        y = (len(rows) - i - 0.5) * 1.4
        for j, (text, kind) in enumerate(row):
            x = 1.0 + 2.0 * j
            _box(ax, x, y, 1.8, 0.95, text, kind)
            if prev is not None:
                px, py = prev
                if py == y:
                    _arrow(ax, (px + 0.9, y), (x - 0.9, y))
                else:
                    _arrow(ax, (px, py - 0.48), (x, y + 0.48), rad=0.0)
            prev = (x, y)
    for k, line in enumerate(notes or []):
        ax.text(0.05, -0.15 - 0.35 * k, line, fontsize=7.5, va="top")
    plt.show()
