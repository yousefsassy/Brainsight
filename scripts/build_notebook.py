"""Build, execute and export the M9 final notebook from ``notebooks/source/*.md``.

Source format: Markdown files read in name order; each fenced ``python`` block becomes a code
cell, the text between blocks becomes Markdown cells (split further at ``<!-- cell -->``).

    uv sync --group notebook
    uv run --group notebook python scripts/build_notebook.py            # public .ipynb + .html
    uv run --group notebook python scripts/build_notebook.py --private  # data/notebook_private/
    uv run --group notebook python scripts/build_notebook.py --no-execute

The notebook only reads saved artifacts (no training, no test inference). The private export shows
patient-derived images from git-ignored ``data/`` and is itself written under git-ignored ``data/``.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import re
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbconvert import HTMLExporter

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "notebooks" / "source"
NAME = "BrainSight_AI_Final_Notebook"
FENCE = re.compile(r"^```python\n(.*?)^```[ \t]*$", re.MULTILINE | re.DOTALL)


def markdown_cells(text: str) -> list:
    return [
        nbformat.v4.new_markdown_cell(p.strip()) for p in text.split("<!-- cell -->") if p.strip()
    ]


def build() -> nbformat.NotebookNode:
    cells = []
    for path in sorted(SOURCE.glob("*.md")):
        text, pos = path.read_text(encoding="utf-8"), 0
        for m in FENCE.finditer(text):
            cells += markdown_cells(text[pos : m.start()])
            cells.append(nbformat.v4.new_code_cell(m.group(1).rstrip("\n")))
            pos = m.end()
        cells += markdown_cells(text[pos:])
    nb = nbformat.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {
        "name": "python3",
        "display_name": "Python 3",
        "language": "python",
    }
    nb.metadata["language_info"] = {"name": "python"}
    return nb


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--private", action="store_true", help="private export with patient-derived images"
    )
    ap.add_argument("--no-execute", action="store_true", help="write the unexecuted notebook only")
    ap.add_argument("--timeout", type=int, default=900, help="seconds per cell")
    args = ap.parse_args()

    out_dir = ROOT / ("data/notebook_private" if args.private else "notebooks")
    stem = f"{NAME}_private" if args.private else NAME
    out_dir.mkdir(parents=True, exist_ok=True)
    nb = build()
    print(f"{len(nb.cells)} cells from {len(list(SOURCE.glob('*.md')))} source files")
    if not args.no_execute:
        if sys.platform == "win32":  # zmq needs a selector event loop on Windows
            asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
        os.environ["BRAINSIGHT_NOTEBOOK_PRIVATE"] = "1" if args.private else "0"
        os.environ.setdefault("PYDEVD_DISABLE_FILE_VALIDATION", "1")
        start = time.perf_counter()
        # fresh kernel, cells top to bottom, working directory notebooks/ (relative paths only)
        NotebookClient(
            nb,
            timeout=args.timeout,
            kernel_name="python3",
            resources={"metadata": {"path": str(ROOT / "notebooks")}},
        ).execute()
        print(f"executed in {time.perf_counter() - start:.0f} s")
    ipynb = out_dir / f"{stem}.ipynb"
    nbformat.write(nb, ipynb)
    print(f"wrote {ipynb.relative_to(ROOT).as_posix()}")
    if not args.no_execute:
        html, _ = HTMLExporter(template_name="lab").from_notebook_node(nb)
        path = out_dir / f"{stem}.html"
        path.write_text(html, encoding="utf-8")
        print(f"wrote {path.relative_to(ROOT).as_posix()} ({path.stat().st_size / 2**20:.1f} MiB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
