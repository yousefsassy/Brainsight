"""M6/M7 end-to-end verification on validation data (CPU; never the test subset).

Usage:  uv run python scripts/verify_m6_m7.py [--checkpoint PATH] [--threads 4] [--llm]
            [--json docs/evidence/m6_m7_integration.json]

Run only when no training queue is active (torch on the same PC can exhaust commit memory). Checks:
1. raw TIFF reader == M1 cache bytes for validation slices; 2. inference preprocessing == the
dataset's normalized tensor for every validation slice; 3. predict() over the validation subset
reproduces the checkpoint's validation metrics (GPU bf16 at training time vs CPU fp32 here);
4. background statistics behind ``input_warnings``; 5. one TIFF → prediction → measurements →
findings → report (LLM if ``--llm`` and BRAINSIGHT_LLM_* are set). Patient-level outputs go to the
git-ignored ``data/reports/``; the JSON evidence holds aggregates only.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from brainsight.data import LGGSliceDataset, load_cache, load_split
from brainsight.data.index import data_dir, kagglehub_root
from brainsight.inference import (
    input_warnings,
    list_checkpoints,
    load_model,
    predict,
    preprocess,
    read_mri_tiff,
)
from brainsight.quantification import (
    compare_masks,
    measure_mask,
    prediction_agreement,
    summary_figure,
)
from brainsight.reporting import build_findings, generate_report, save_report
from brainsight.training.metrics import segmentation_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", help="default: first completed M5 main checkpoint")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--llm", action="store_true", help="try the configured LLM for the report")
    parser.add_argument("--json", help="write aggregate evidence to this file")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)

    path = args.checkpoint or next(
        r["path"] for r in list_checkpoints() if not r["development_checkpoint"]
    )
    loaded = load_model(path, "cpu")
    arrays = load_cache()
    ds = LGGSliceDataset(arrays, "validation", loaded.preprocess)
    keep = arrays["subset"] == "validation"
    images = arrays["images"][keep].transpose(0, 2, 3, 1)  # N, H, W, 3 uint8 as read from TIFF
    masks = arrays["masks"][keep].astype(bool)

    # 1. TIFF reader parity (validation patients only)
    root = kagglehub_root(data_dir())
    key = {(p, s): i for i, (p, s) in enumerate(zip(ds.patient_id, ds.slice_index, strict=True))}
    tiffs = [
        t
        for pid in load_split()["patients"]["validation"]
        for t in sorted(root.glob(f"**/{pid}/{pid}_*[0-9].tif"))
    ]
    tiff_equal = 0
    for t in tiffs:
        pid, idx = t.stem.rsplit("_", 1)
        i = key.get((pid, int(idx)))
        if i is not None and np.array_equal(read_mri_tiff(t), images[i]):
            tiff_equal += 1

    # 2–3. preprocessing parity and metric reproduction
    counts, max_diff, t0 = [], 0.0, time.perf_counter()
    states, cls_correct = {}, 0
    for i in range(len(ds)):
        x = preprocess(images[i], loaded.preprocess)[0]
        max_diff = max(max_diff, float((x - ds[i]["image"]).abs().max()))
        p = predict(loaded, images[i])
        pred, t = p.mask, masks[i]
        state = prediction_agreement(bool(pred.any()), p.cls_probability)["state"]
        states[state] = states.get(state, 0) + 1
        if p.cls_probability is not None:
            cls_correct += (p.cls_probability > 0.5) == bool(t.any())
        tp, fp, fn = (pred & t).sum(), (pred & ~t).sum(), (~pred & t).sum()
        counts.append([tp, fp, fn, t.size - tp - fp - fn])
    seconds = (time.perf_counter() - t0) / len(ds)
    recomputed = segmentation_metrics(np.array(counts), ds.patient_id)
    saved = torch.load(path, map_location="cpu", weights_only=True)["metrics"]

    # 4. near-black background fraction behind input_warnings() (D-030)
    dark = (images[..., 1] <= 5).mean((1, 2))

    # 5. one positive validation slice from its TIFF, end to end
    i = int(np.argmax(masks.sum((1, 2))))
    tif = next(t for t in tiffs if t.stem == f"{ds.patient_id[i]}_{ds.slice_index[i]}")
    pred = predict(loaded, read_mri_tiff(tif), attention=loaded.provenance["has_attention"])
    measurements = measure_mask(pred.mask)
    findings = build_findings(pred, measurements, source_name=tif.name)
    report = generate_report(findings, use_llm=args.llm)
    out = data_dir() / "reports" / f"m6_m7_check_{loaded.provenance['experiment']}"
    save_report(report, findings, out)
    summary_figure(pred, measurements).savefig(out / "figure.png", dpi=120)

    keys = ("patient_dice", "global_dice", "iou", "positive_slice_dice", "empty_slice_fp_rate")
    evidence = {
        "checkpoint": {
            k: loaded.provenance[k] for k in ("experiment", "epoch", "checkpoint_sha256")
        },
        "device": "cpu",
        "threads": args.threads,
        "validation_slices": len(ds),
        "tiff_reader_equal_to_cache": f"{tiff_equal}/{len(tiffs)}",
        "preprocess_max_abs_diff": max_diff,
        "metrics_saved_at_training": {k: saved[k] for k in keys},
        "metrics_recomputed_cpu": {k: recomputed[k] for k in keys},
        "seconds_per_slice_cpu": seconds,
        "flair_near_black_fraction": {
            "min": float(dark.min()),
            "p01": float(np.quantile(dark, 0.01)),
            "below_warning_0.05": int((dark < 0.05).sum()),
        },
        "agreement_states": states,
        "classifier_slice_accuracy": {
            "recomputed_cpu": cls_correct / len(ds) if p.cls_probability is not None else None,
            "saved_at_training": saved.get("classification", {}).get("accuracy"),
        },
        "end_to_end": {
            "report_mode": report.mode,
            "llm": report.llm,
            "fallback_reason": report.fallback_reason,
            "validation_errors": report.validation_errors,
            "agreement_state": findings["agreement"]["state"],
            "dice_vs_ground_truth": compare_masks(pred.mask, masks[i])["dice"],
            "input_warnings": input_warnings(pred.image),
        },
    }
    text = json.dumps(evidence, indent=2)
    print(text)
    if args.json:
        Path(args.json).write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
