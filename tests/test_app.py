"""M8 Streamlit app: pages render, guards hold, and a validation slice runs end to end.

Needs the ``app`` dependency group (``uv sync --group app``); skipped without Streamlit.
"""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import pytest

st = pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from brainsight.data import load_split  # noqa: E402
from brainsight.data.index import data_dir, kagglehub_root  # noqa: E402

APP = Path(__file__).resolve().parents[1] / "app"
ENTRY = str(APP / "streamlit_app.py")
PAGES = [
    "views/overview.py",
    "views/analysis.py",
    "views/compare.py",
    "views/results.py",
    "views/report.py",
]


@pytest.fixture(autouse=True)
def keep_main(monkeypatch):
    # AppTest replaces sys.modules["__main__"] with the app script; spawned DataLoader workers in
    # later tests would then re-import the app and fail (Windows spawn start method).
    monkeypatch.setitem(sys.modules, "__main__", sys.modules["__main__"])


@pytest.fixture
def runs_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("BRAINSIGHT_RUNS_DIR", str(tmp_path))
    monkeypatch.syspath_prepend(str(APP))
    return tmp_path


def fresh(page: str | None = None) -> AppTest:
    at = AppTest.from_file(ENTRY, default_timeout=120)
    at.run()
    if page:
        at.switch_page(page).run()
    return at


@pytest.mark.parametrize("page", PAGES)
def test_pages_render_with_no_runs(runs_dir, page):
    at = fresh(page)
    assert not at.exception, at.exception


def test_results_page_tolerates_partial_runs(runs_dir):
    run = runs_dir / "20260101-000000_a1-unet__main__s42"
    run.mkdir()
    tc = {"arch": "A1", "seed": 42, "variant": "main"}
    (run / "config.json").write_text(json.dumps({"experiment": run.name, "train_config": tc}))
    record = {
        "epoch": 1,
        "lr": 1e-4,
        "train": {"seg": 0.7},
        "validation": {"patient_dice": 0.4, "loss": {"seg": 0.6}},
        "best_epoch": 1,
        "best_patient_dice": 0.4,
        "gamma": None,
        "time_s": {"epoch": 20.0},
    }
    (run / "metrics.jsonl").write_text(json.dumps(record) + "\n" + '{"epoch": 2, "lr"')
    at = fresh("views/results.py")
    assert not at.exception, at.exception


def test_no_checkpoint_upload_anywhere():
    """The only uploader accepts TIFF slices: an uploaded PyTorch file can never be loaded."""
    for path in APP.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "file_uploader":
                kinds = next(k.value for k in node.keywords if k.arg == "type")
                assert {e.value for e in kinds.elts} <= {"tif", "tiff"}, path


def test_llm_only_on_loopback(runs_dir, monkeypatch):
    import services

    monkeypatch.setenv("BRAINSIGHT_LLM_BASE_URL", "https://api.example.com/v1")
    provider, reason = services.local_llm()
    assert provider is None and "not a local address" in reason
    monkeypatch.setenv("BRAINSIGHT_LLM_BASE_URL", "http://127.0.0.1:11434/v1")
    provider, reason = services.local_llm()
    assert reason is None and provider.model == "qwen3:8b"


def _dataset_present() -> bool:
    return kagglehub_root(data_dir()).is_dir()


@pytest.mark.skipif(not _dataset_present(), reason="LGG dataset not downloaded")
def test_examples_are_validation_only():
    from brainsight.examples import validation_slices

    df = validation_slices()
    split = load_split()["patients"]
    assert set(df["patient_id"]) == set(split["validation"])
    assert not set(df["patient_id"]) & set(split["test"])
    assert len(df) == 643  # docs/DATASET_SPECIFICATION.md §6


@pytest.mark.skipif(not _dataset_present(), reason="LGG dataset not downloaded")
def test_validation_slice_end_to_end(runs_dir):
    sys.path.insert(0, str(Path(__file__).parent))
    from test_inference import save_checkpoint

    run = runs_dir / "20260101-000000_a2-attention_unet__main__s42"
    run.mkdir()
    save_checkpoint(run / "best.pt", arch="A2")
    tc = {"arch": "A2", "seed": 42, "variant": "main"}
    (run / "config.json").write_text(json.dumps({"experiment": run.name, "train_config": tc}))
    (run / "summary.json").write_text(
        json.dumps({"status": "completed", "best_epoch": 3, "best_patient_dice": 0.5})
    )
    at = fresh("views/analysis.py")
    at.toggle(key="an_attn").set_value(True).run()
    next(b for b in at.button if b.label == "Run segmentation").click().run()
    assert not at.exception, at.exception
    analysis = at.session_state["analysis"]
    assert analysis["pred"].mask.shape == (256, 256) and analysis["pred"].attention
    at.toggle(key="an_truth").set_value(True).run()
    assert not at.exception, at.exception

    at.switch_page("views/report.py").run()
    next(b for b in at.button if b.label == "Generate report").click().run()
    assert not at.exception, at.exception
    assert at.session_state["report"]["report"].mode == "template"
