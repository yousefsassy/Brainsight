"""M1: acquire the pinned LGG dataset, verify it, build the RAM cache and write an audit report.

    uv run python scripts/prepare_data.py [--report docs/evidence/m1_dataset_audit.json]

Every number in the report is computed here from the raw files (none copied from Deliverable 2).
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from brainsight.data import dataset, index

MISSED_VALIDATION_PATIENTS = ["TCGA_HT_A61A_20000127", "TCGA_HT_A5RC_19990831"]


def pct(x: np.ndarray, qs=(10, 50, 90)) -> dict:
    return {f"p{q}": round(float(np.percentile(x, q)), 4) for q in qs}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", default="docs/evidence/m1_dataset_audit.json")
    args = parser.parse_args()

    root = index.download_dataset()
    rasters = [p for p in root.rglob("*") if p.suffix.lower() in {".tif", ".tiff"}]
    pairs = index.discover_pairs(root)
    unique, dedup = index.deduplicate(pairs)
    manifest = index.load_split()
    fp = index.fingerprint(unique)
    df = index.assign_subsets(unique, manifest)

    # TIFF metadata: does any file carry spatial calibration?
    tag_values = Counter()
    for p in df["image_path"].tolist() + df["mask_path"].tolist():
        with Image.open(p) as im:
            tags = im.tag_v2
            tag_values[
                (
                    tuple(sorted(tags.keys())),
                    str(tags.get(282)),
                    str(tags.get(283)),
                    str(tags.get(296)),
                )
            ] += 1

    if not dataset.cache_path().exists():
        dataset.build_cache()
    arrays = dataset.load_cache()
    t = dataset.slice_table(arrays)
    t["positive"] = t["fg_pixels"] > 0
    images = arrays["images"]  # N,3,H,W uint8

    # Channel substitution: channel equal to FLAIR (index 1) on every slice of a patient
    eq_pre = (images[:, 0] == images[:, 1]).all(axis=(1, 2))
    eq_post = (images[:, 2] == images[:, 1]).all(axis=(1, 2))
    t["pre_eq_flair"], t["post_eq_flair"] = eq_pre, eq_post
    per_patient_eq = t.groupby("patient_id")[["pre_eq_flair", "post_eq_flair"]].agg(["all", "any"])

    # Global identical images under different keys (W-09) on decoded pixels as well as file bytes
    flat_hash = [hash(images[i].tobytes()) for i in range(len(images))]
    dup_pixels = Counter(flat_hash)
    dup_rows = t[[dup_pixels[h] > 1 for h in flat_hash]]

    per_patient = t.groupby("patient_id").agg(
        subset=("subset", "first"),
        slices=("slice_index", "size"),
        positive=("positive", "sum"),
        fg_pixels=("fg_pixels", "sum"),
    )
    pos = t[t["positive"]]

    # Per-patient FLAIR intensity on brain (nonzero) pixels and lesion/brain contrast
    flair = images[:, 1].astype(np.float32)
    masks = arrays["masks"].astype(bool)
    rows = {}
    for pid, idx in t.groupby("patient_id").indices.items():
        f, m = flair[idx], masks[idx]
        brain = f[f > 0]
        lesion = f[m]
        rows[pid] = {
            "flair_brain_mean": float(brain.mean()),
            "flair_brain_p99": float(np.percentile(brain, 99)),
            "brain_pixels_per_slice": float((f > 0).sum() / len(idx)),
            "lesion_to_brain_ratio": float(lesion.mean() / brain.mean()) if lesion.size else None,
        }
    intensity = {k: rows[k] for k in rows}
    train_ids = per_patient.index[per_patient["subset"] == "train"]

    def rank(pid: str, key: str) -> float | None:
        ref = np.array([intensity[p][key] for p in train_ids if intensity[p][key] is not None])
        v = intensity[pid][key]
        return None if v is None else round(float((ref < v).mean() * 100), 1)

    missed = {}
    for pid in MISSED_VALIDATION_PATIENTS:
        pp = per_patient.loc[pid]
        ppos = pos[pos["patient_id"] == pid]
        missed[pid] = {
            "subset": pp["subset"],
            "slices": int(pp["slices"]),
            "positive_slices": int(pp["positive"]),
            "fg_pixels_total": int(pp["fg_pixels"]),
            "median_fg_percent_on_positive": round(float(ppos["fg_percent"].median()), 4),
            "max_fg_percent": round(float(ppos["fg_percent"].max()), 4),
            "pre_eq_flair_all": bool(per_patient_eq.loc[pid, ("pre_eq_flair", "all")]),
            "post_eq_flair_all": bool(per_patient_eq.loc[pid, ("post_eq_flair", "all")]),
            **{k: (None if v is None else round(v, 4)) for k, v in intensity[pid].items()},
            "train_percentile": {k: rank(pid, k) for k in intensity[pid]},
        }

    def subset_stats(sub):
        s = t[t["subset"] == sub]
        return {
            "patients": int(s["patient_id"].nunique()),
            "slices": len(s),
            "positive": int(s["positive"].sum()),
            "positive_percent": round(float(s["positive"].mean() * 100), 2),
            "fg_percent": round(float(s["fg_pixels"].sum() / (len(s) * 256**2) * 100), 3),
        }

    spp = per_patient["slices"]
    report = {
        "dataset_handle": index.DATASET_HANDLE,
        "raw_root": str(root.relative_to(index.data_dir().parent)),
        "tiff_files": len(rasters),
        **dedup,
        "fingerprint": fp,
        "fingerprint_matches_manifest": fp == manifest["dataset_sha256"],
        "patients": int(t["patient_id"].nunique()),
        "slices": len(t),
        "slices_per_patient": {
            "min": int(spp.min()),
            "median": float(spp.median()),
            "mean": round(float(spp.mean()), 2),
            "max": int(spp.max()),
        },
        "positive_slices": int(t["positive"].sum()),
        "negative_slices": int((~t["positive"]).sum()),
        "positive_percent": round(float(t["positive"].mean() * 100), 2),
        "fg_percent_all_slices": round(float(t["fg_pixels"].sum() / (len(t) * 256**2) * 100), 3),
        "fg_percent_on_positive": {
            **pct(pos["fg_percent"]),
            "min": round(float(pos["fg_percent"].min()), 4),
            "min_pixels": int(pos["fg_pixels"].min()),
            "max": round(float(pos["fg_percent"].max()), 4),
        },
        "patients_without_annotation": int((per_patient["positive"] == 0).sum()),
        "image_shape_dtype": f"{tuple(images.shape[1:])} {images.dtype} (validated on load)",
        "mask_values": sorted(np.unique(arrays["masks"]).tolist()),
        "subsets": {s: subset_stats(s) for s in index.SUBSETS},
        "channel_equal_to_flair": {
            "pre_all_slices_patients": int(per_patient_eq[("pre_eq_flair", "all")].sum()),
            "pre_some_slices_patients": int(per_patient_eq[("pre_eq_flair", "any")].sum()),
            "post_all_slices_patients": int(per_patient_eq[("post_eq_flair", "all")].sum()),
            "post_some_slices_patients": int(per_patient_eq[("post_eq_flair", "any")].sum()),
            "pre_patients": sorted(per_patient_eq.index[per_patient_eq[("pre_eq_flair", "all")]]),
            "post_patients": sorted(per_patient_eq.index[per_patient_eq[("post_eq_flair", "all")]]),
        },
        "identical_decoded_images": {
            "slices": len(dup_rows),
            "patients": sorted(dup_rows["patient_id"].unique().tolist()),
            "across_patients": int(
                sum(
                    t.loc[[h == g for h in flat_hash], "patient_id"].nunique() > 1
                    for g, c in dup_pixels.items()
                    if c > 1
                )
            ),
            "all_black_slices": int((images.reshape(len(images), -1).max(1) == 0).sum()),
        },
        "tiff_tag_combinations": [
            {"tags": list(k[0]), "XResolution": k[1], "YResolution": k[2], "ResUnit": k[3], "n": n}
            for k, n in tag_values.most_common()
        ],
        "missed_validation_patients": missed,
    }
    out = Path(args.report)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in list(report)[:22]}, indent=1))
    print("report:", out)


if __name__ == "__main__":
    main()
