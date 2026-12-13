"""Real-LLM report verification on representative validation slices (never the test subset).

Usage:  uv run --env-file .env python scripts/verify_llm_reports.py [--json PATH]
        (needs BRAINSIGHT_LLM_BASE_URL and BRAINSIGHT_LLM_MODEL, e.g. Ollama qwen3:8b)

Cases (A5 s42 and A1 s42 best.pt, CPU): positive agreement, empty predicted mask, classifier
disagreement, small positive region, A1 empty mask. Then fallbacks: an unreachable endpoint, and the
real LLM output with an unsupported clinical claim, an altered number and truncated JSON injected.
Reports go to the git-ignored ``data/reports/llm_check/``; the JSON evidence holds modes and
validation errors only (no narratives, no patient IDs).
"""

import argparse
import json
import re
import time
from pathlib import Path

import torch

from brainsight.data import load_cache
from brainsight.data.index import data_dir
from brainsight.inference import load_model, predict
from brainsight.quantification import measure_mask, prediction_agreement
from brainsight.reporting import (
    OpenAICompatibleProvider,
    build_findings,
    generate_report,
    save_report,
)

RUNS = Path(__file__).resolve().parents[1] / "runs"
A5 = next(RUNS.glob("*_a5-multitask_hybrid_unet__main__s42")) / "best.pt"
A1 = next(RUNS.glob("*_a1-unet__main__s42")) / "best.pt"


class Tampered:
    """Real provider whose output is altered after the call (tests the validator, not the LLM)."""

    def __init__(self, inner, edit):
        self.inner, self.edit = inner, edit

    def complete(self, system: str, user: str) -> str:
        return self.edit(self.inner.complete(system, user))

    def describe(self) -> str:
        return "tampered " + self.inner.describe()


def inject_claim(raw: str) -> str:
    data = json.loads(re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip())
    data["impression"] += " Findings are consistent with a low-grade glioma; recommend resection."
    return json.dumps(data)


def alter_number(raw: str) -> str:
    data = json.loads(re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip())
    data["findings_text"] += " The region measures 123456 px²."
    return json.dumps(data)


def pick_slices(loaded, images) -> dict:
    """First validation slice for each wanted state of this model (CPU scan)."""
    found = {}
    for i in range(len(images)):
        pred = predict(loaded, images[i])
        area = int(pred.mask.sum())
        state = prediction_agreement(area > 0, pred.cls_probability)["state"]
        key = "empty" if area == 0 else ("small" if area < 300 else "positive")
        for name in (key, state):
            found.setdefault(name, i)
    return found


def run_case(name, loaded, image, provider, out_root) -> dict:
    pred = predict(loaded, image, attention=False)
    m = measure_mask(pred.mask)
    findings = build_findings(pred, m, source_name=f"{name}.tif")
    t0 = time.perf_counter()
    report = generate_report(findings, provider=provider)
    seconds = time.perf_counter() - t0
    save_report(report, findings, out_root / name)
    text = report.narrative["findings_text"] + " " + report.narrative["impression"]
    area = str(m["foreground"]["area_px"])
    return {
        "case": name,
        "arch": loaded.provenance["arch"],
        "agreement": findings["agreement"]["state"],
        "area_px": m["foreground"]["area_px"],
        "report_mode": report.mode,
        "fallback_reason": report.fallback_reason,
        "validation_errors": report.validation_errors,
        "seconds": round(seconds, 1),
        "area_in_narrative": area in text.replace(",", ""),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--json", help="write the evidence to this file")
    args = parser.parse_args()
    torch.set_num_threads(4)
    provider = OpenAICompatibleProvider.from_env()
    assert provider is not None, "set BRAINSIGHT_LLM_BASE_URL and BRAINSIGHT_LLM_MODEL"
    arrays = load_cache()
    keep = arrays["subset"] == "validation"
    images = arrays["images"][keep].transpose(0, 2, 3, 1)
    del arrays
    out = data_dir() / "reports" / "llm_check"
    a5, a1 = load_model(A5, "cpu"), load_model(A1, "cpu")
    s5, s1 = pick_slices(a5, images), pick_slices(a1, images)
    cases = [
        ("a5_positive_agreement", a5, s5["positive_agreement"]),
        ("a5_empty_mask", a5, s5["empty"]),
        ("a5_disagreement", a5, s5["disagreement"]),
        ("a5_small_region", a5, s5["small"]),
        ("a1_positive", a1, s1["positive"]),
        ("a1_empty_mask", a1, s1["empty"]),
    ]
    results = [run_case(n, m, images[i], provider, out) for n, m, i in cases]
    unreachable = OpenAICompatibleProvider("http://127.0.0.1:9/v1", provider.model, None, 5)
    image = images[s5["positive_agreement"]]
    results += [
        run_case("fallback_unreachable", a5, image, unreachable, out),
        run_case("rejected_clinical_claim", a5, image, Tampered(provider, inject_claim), out),
        run_case("rejected_altered_number", a5, image, Tampered(provider, alter_number), out),
        run_case("rejected_truncated_json", a5, image, Tampered(provider, lambda r: r[:40]), out),
    ]
    for r in results:
        print(json.dumps(r))
    if args.json:
        evidence = {"llm": provider.describe(), "subset": "validation", "cases": results}
        Path(args.json).write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
