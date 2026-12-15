"""BrainSight workstation look: theme CSS and small HTML components (no data access here).

Every value placed in HTML is escaped; images are embedded as PNG data URIs.
"""

from __future__ import annotations

import base64
import html
import io
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

# Palette. Colour carries meaning and is used the same way on every page:
TEAL = "#19c3b1"  # model prediction, primary actions
AMBER = "#f2b33d"  # expert annotation (ground truth)
CORAL = "#ff6b6b"  # false positive pixels, errors
VIOLET = "#a78bfa"  # false negative pixels, development checkpoints
SLATE = "#6f8399"  # input images
ROSE = "#ef6f8e"  # probability maps
TEXT, MUTED, DIM = "#f3ebff", "#baabc9", "#927da4"
LINE, LINE2 = "#382746", "#51365e"
SANS = '"Inter", "Segoe UI", system-ui, -apple-system, sans-serif'
MONO = '"JetBrains Mono", "Cascadia Mono", "SFMono-Regular", Consolas, monospace'

SEQ_SHORT = ("Pre", "FLAIR", "Post")  # segmented-control labels for CHANNELS
ARCH_COLORS = {"A1": "#7aa2f7", "A2": "#19c3b1", "A3": "#f2b33d", "A4": "#ef6f8e", "A5": "#a78bfa"}
RGB = {
    "teal": (25, 195, 177),
    "amber": (242, 179, 61),
    "coral": (255, 107, 107),
    "violet": (167, 139, 250),
}
ACCENTS = {
    "input": SLATE,
    "pred": TEAL,
    "truth": AMBER,
    "prob": ROSE,
    "attn": VIOLET,
    "error": TEXT,
}
CHIP_COLORS = {
    "completed": "#3ccf91",
    "running": TEAL,
    "interrupted": AMBER,
    "failed": CORAL,
    "incomplete": DIM,
    "unreadable": CORAL,
    "pending": LINE2,
    "development": VIOLET,
    "locked": DIM,
    "ok": "#3ccf91",
    "warn": AMBER,
    "error": CORAL,
    "info": TEAL,
}

LOGO = (
    '<svg width="30" height="30" viewBox="0 0 30 30" fill="none" aria-hidden="true">'
    f'<rect x="1" y="1" width="28" height="28" rx="3" stroke="{LINE2}"/>'
    f'<ellipse cx="15" cy="15" rx="8.5" ry="10" stroke="{TEXT}" stroke-width="1.6"/>'
    f'<circle cx="18.2" cy="12" r="2.7" fill="{TEAL}"/>'
    f'<path d="M4 19.5h22" stroke="{TEAL}" stroke-width="1"/></svg>'
)

CSS = (Path(__file__).parent / "theme.css").read_text(encoding="utf-8")


def esc(value) -> str:
    return html.escape(str(value), quote=True)


def inject_theme() -> None:
    st.html(f"<style>{CSS}</style>")


def png_bytes(array: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(np.asarray(array)).save(buffer, format="PNG")
    return buffer.getvalue()


def data_uri(array: np.ndarray) -> str:
    return "data:image/png;base64," + base64.b64encode(png_bytes(array)).decode("ascii")


def sequence_view(image: np.ndarray, channel: int) -> np.ndarray:
    """Slice whose three channels all hold ``channel``; quantification's FLAIR renderers then draw
    that sequence instead of FLAIR (display only, never a model input)."""
    return np.repeat(image[..., channel : channel + 1], 3, axis=-1)


def chip(text: str, kind: str = "info") -> str:
    color = CHIP_COLORS.get(kind, DIM)
    return f'<span class="bs-chip {esc(kind)}" style="--c:{color}">{esc(text)}</span>'


def page_header(eyebrow: str, title: str, subtitle: str = "", chips: str = "") -> None:
    sub = f'<div class="bs-sub">{esc(subtitle)}</div>' if subtitle else ""
    st.html(
        f'<div class="bs-head"><div class="t"><div class="bs-eyebrow">{esc(eyebrow)}</div>'
        f'<div class="bs-title">{esc(title)}</div>{sub}</div><div class="r">{chips}</div></div>'
    )


def section(label: str, note: str = "") -> None:
    extra = f"<em>{esc(note)}</em>" if note else ""
    st.html(f'<div class="bs-sec"><span>{esc(label)}</span>{extra}</div>')


def note(kind: str, title: str, body: str = "") -> None:
    """Inline notice for empty, warning and error states (kind: info | ok | warn | error)."""
    color = CHIP_COLORS.get(kind, DIM)
    text = f"<span>{esc(body)}</span>" if body else ""
    st.html(f'<div class="bs-note" style="--c:{color}"><b>{esc(title)}</b>{text}</div>')


def viewport(
    image: np.ndarray | None,
    label: str,
    kind: str = "input",
    right: str = "",
    corners: dict | None = None,
    empty: str = "No image",
) -> str:
    """One viewer tile: coloured header strip, black canvas, corner annotations (PACS style)."""
    corners = corners or {}
    head = (
        f'<div class="bs-vp-h" style="--acc:{ACCENTS.get(kind, SLATE)}">{esc(label)}'
        f'<span class="r">{esc(right)}</span></div>'
    )
    if image is None:
        body = f'<div class="bs-vp-b empty"><span>{esc(empty)}</span></div>'
        return f'<div class="bs-vp">{head}{body}</div>'
    text = "".join(
        f'<div class="bs-c {pos}">{esc(corners[pos])}</div>'
        for pos in ("tl", "tr", "bl", "br")
        if corners.get(pos)
    )
    return (
        f'<div class="bs-vp">{head}<div class="bs-vp-b">'
        f'<img src="{data_uri(image)}" alt="{esc(label)}"/>{text}</div></div>'
    )


def grid(tiles: list[str], cols: int = 4, hero: bool = False) -> None:
    """Viewer tiles in ``cols`` columns; ``hero`` makes the first tile span 2 × 2 cells."""
    cls = "bs-grid hero" if hero else "bs-grid"
    st.html(f'<div class="{cls}" style="--cols:{cols}">{"".join(tiles)}</div>')


def strip(items: list[tuple[str, str]]) -> None:
    """One line of labelled values (provenance, run identity)."""
    st.html(
        '<div class="bs-strip">'
        + "".join(f"<span><i>{esc(k)}</i>{esc(v)}</span>" for k, v in items)
        + "</div>"
    )


def legend(items: list[tuple[str, str]]) -> None:
    st.html(
        '<div class="bs-legend">'
        + "".join(f'<span style="--c:{c}">{esc(t)}</span>' for t, c in items)
        + "</div>"
    )


def readouts(rows: list[tuple[str, str, str]]) -> None:
    """Label / value / unit rows in a monospaced instrument table."""
    body = "".join(
        f'<tr><th>{esc(k)}</th><td>{esc(v)}</td><td class="u">{esc(u)}</td></tr>'
        for k, v, u in rows
    )
    st.html(f'<table class="bs-ro">{body}</table>')


def table(
    headers: list[str],
    rows: list[list],
    numeric: set[int] = frozenset(),
    raw: set[int] = frozenset(),
    highlight: set[int] = frozenset(),
) -> None:
    """Compact HTML table: ``numeric`` columns right-aligned; ``raw`` columns are trusted HTML;
    ``highlight`` row indices are marked (e.g. the default model)."""

    def cell(i, v, tag):
        cls = ' class="n"' if i in numeric else ""
        return f"<{tag}{cls}>{v if i in raw and tag == 'td' else esc(v)}</{tag}>"

    head = "".join(cell(i, h, "th") for i, h in enumerate(headers))
    body = "".join(
        ('<tr class="hl">' if j in highlight else "<tr>")
        + "".join(cell(i, v, "td") for i, v in enumerate(r))
        + "</tr>"
        for j, r in enumerate(rows)
    )
    st.html(f'<table class="bs-table"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>')


def kpis(items: list[tuple[str, str]]) -> None:
    st.html(
        '<div class="bs-kpis">'
        + "".join(
            f'<div class="bs-kpi"><b>{esc(v)}</b><span>{esc(k)}</span></div>' for v, k in items
        )
        + "</div>"
    )


def fmt(value, digits: int = 3, unit: str = "") -> str:
    """Number formatting for readouts; missing values are shown as an em dash, never as 0."""
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return f"{value:,}{unit}"
    return f"{value:,.{digits}f}{unit}"


def style_chart(chart, height: int | None = 230):
    """Workstation styling for Altair charts (transparent, muted axes, mono labels).
    ``height=None`` keeps the chart's own size (faceted and concatenated charts)."""
    if height is not None:
        chart = chart.properties(height=height, width="container")
    return (
        chart.configure(background="transparent", font=SANS)
        .configure_view(stroke=None)
        .configure_axis(
            labelColor=MUTED,
            titleColor=MUTED,
            gridColor=LINE,
            domainColor=LINE2,
            tickColor=LINE2,
            labelFont=MONO,
            labelFontSize=10,
            titleFontSize=10,
            titleFontWeight=600,
        )
        .configure_legend(
            labelColor=TEXT, titleColor=MUTED, labelFontSize=11, titleFontSize=10, orient="bottom"
        )
        .configure_title(color=TEXT, fontSize=12, fontWeight=600, anchor="start")
        .configure_header(labelColor=TEXT, labelFont=MONO, labelFontSize=11, labelFontWeight=600)
    )


MODELS = {
    "A1": "Standard U-Net",
    "A2": "Attention U-Net",
    "A3": "Transformer U-Net",
    "A4": "Hybrid Transformer Attention U-Net",
    "A5": "Multi-task Hybrid U-Net",
}
