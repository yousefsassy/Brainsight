## 4. Dataset and exploratory data analysis

### 4.1 Source

The **LGG MRI Segmentation** dataset (Kaggle `mateuszbuda/lgg-mri-segmentation`, version 2, pinned in code) was
assembled by Buda, Saha and Mazurowski [1] from The Cancer Imaging Archive (TCIA) [3] images of 110 lower-grade
glioma patients of The Cancer Genome Atlas, with manual FLAIR abnormality masks; the dataset's authors ask that
[1] and [2] be cited. Licence: CC BY-NC-SA 4.0 (attribution, non-commercial, share-alike). For that reason no
dataset image is committed to the public repository (decision D-016). The clinical and genomic table `data.csv` is
never used by any model.

Every value below was recomputed from the raw files in milestone M1 and matches the Deliverable 2 notebook
(`docs/evidence/m1_dataset_audit.json`).

```python
audit = nb.evidence("m1_dataset_audit.json")
spp, fgp = audit["slices_per_patient"], audit["fg_percent_on_positive"]
facts = pd.DataFrame(
    [
        ("Patients", audit["patients"]),
        ("TIFF files in the archive", f"{audit['tiff_files']:,}"),
        ("Image–mask pairs in the archive", f"{audit['raw_pairs']:,}"),
        ("Unique pairs after SHA-256 deduplication", f"{audit['unique_pairs']:,}"),
        (
            "Duplicate copies removed / conflicting duplicates",
            f"{audit['copies_removed']:,} / {audit['conflicting_keys']}",
        ),
        (
            "Identical images under two keys / all-black images",
            f"{audit['images_shared_by_keys']} / {audit['identical_decoded_images']['all_black_slices']}",
        ),
        (
            "Slices per patient: min / median / mean / max",
            f"{spp['min']} / {spp['median']:.0f} / {spp['mean']:.1f} / {spp['max']}",
        ),
        ("Image", "256 × 256 × 3 channels, uint8 (pre-contrast, FLAIR, post-contrast)"),
        ("Mask", "256 × 256, values {0, 255} → {0, 1}"),
        (
            "Slices with annotated abnormality",
            f"{audit['positive_slices']:,} ({audit['positive_percent']} %)",
        ),
        (
            "Empty-mask slices",
            f"{audit['negative_slices']:,} ({100 - audit['positive_percent']:.2f} %)",
        ),
        ("Foreground pixels over all slices", f"{audit['fg_percent_all_slices']} %"),
        (
            "Abnormality area on positive slices, P10 / P50 / P90",
            f"{fgp['p10']} / {fgp['p50']:.2f} / {fgp['p90']:.2f} % of the image",
        ),
        (
            "Smallest / largest annotated area",
            f"{fgp['min_pixels']} px / {fgp['max']:.2f} % of the image",
        ),
        (
            "Physical pixel spacing or slice thickness",
            "none in any file (all measurements in pixels)",
        ),
    ],
    columns=["Quantity", "Value"],
)
nb.show(facts, "Dataset facts (verified in M1)", "docs/evidence/m1_dataset_audit.json")
```

<!-- cell -->

**Duplicate archive.** The download contains the data twice (`kaggle_3m/` and `lgg-mri-segmentation/kaggle_3m/`).
Pairs were keyed by (patient, slice), hashed with SHA-256 and kept once; no key had two different contents and no
image appears under two keys, so deduplication cannot hide a leak between patients.

### 4.2 Channels and missing sequences

The README states that missing sequences were replaced by FLAIR. We measured this by byte equality of channels on
every slice: some patients carry FLAIR in all three channels (*FLAIR-only*), others only lack the post-contrast
sequence. Channels are used as provided; no sequence is synthesized.

```python
split = nb.repo_json("configs/splits/lgg_patient_split_v1.json")
owner = {p: s for s, ps in split["patients"].items() for p in ps}
eq = audit["channel_equal_to_flair"]
flair_only = set(eq["pre_patients"])  # pre- and post-contrast both equal FLAIR on every slice
post_missing = set(eq["post_patients"]) - flair_only
groups = {"FLAIR-only": flair_only, "post-contrast missing": post_missing}
rows = []
for subset in ("train", "validation", "test"):
    n = len(split["patients"][subset])
    counts = {g: sum(owner[p] == subset for p in ps) for g, ps in groups.items()}
    rows.append({"Subset": subset, "Patients": n, "Complete": n - sum(counts.values()), **counts})
channels = pd.DataFrame(rows)
nb.show(
    channels,
    "Channel availability per patient (counts only; no identifiers)",
    "m1_dataset_audit.json + configs/splits/lgg_patient_split_v1.json",
)
```

<!-- cell -->

All ten channel-incomplete patients fall in training (7) and validation (3); **none is in the test set**, so the
test evaluation contains no evidence about FLAIR-only behaviour (D-037). FLAIR-only behaviour is therefore examined
on the two FLAIR-only validation patients only, and labelled as validation evidence.

### 4.3 Patient-level split and leakage prevention

The split is frozen in `configs/splits/lgg_patient_split_v1.json` (byte-identical to Deliverable 2, hash-tested):
70 / 15 / 15 % of **patients** (seed 42, largest-remainder allocation). Slices of one patient are strongly
correlated, so a slice-level split would leak anatomy and scanner appearance into evaluation. The checks below are
the same assertions the data pipeline runs on load.

```python
from brainsight.data.index import load_split

manifest = load_split()  # raises if any patient appears in two subsets
sets = {s: set(p) for s, p in manifest["patients"].items()}
assert not (
    sets["train"] & sets["validation"]
    or sets["train"] & sets["test"]
    or sets["validation"] & sets["test"]
)
assert sum(len(p) for p in sets.values()) == audit["patients"] == len(set().union(*sets.values()))
assert sum(audit["subsets"][s]["slices"] for s in sets) == audit["unique_pairs"]

sub = pd.DataFrame(
    [
        {
            "Subset": s,
            "Patients": v["patients"],
            "Slices": v["slices"],
            "Positive slices": f"{v['positive']} ({v['positive_percent']} %)",
            "Empty slices": v["slices"] - v["positive"],
            "Foreground pixels": f"{v['fg_percent']} %",
            "Used for": use,
        }
        for (s, v), use in zip(
            audit["subsets"].items(),
            [
                "fitting weights (augmented)",
                "early stopping, LR schedule, checkpoint, threshold",
                "one final evaluation of frozen models",
            ],
            strict=True,
        )
    ]
)
nb.show(
    sub,
    "Frozen patient-level partition (patients are disjoint: asserted above)",
    "configs/splits/lgg_patient_split_v1.json, m1_dataset_audit.json",
)
```

<!-- cell -->

### 4.4 Class and foreground imbalance

```python
fig, axes = plt.subplots(1, 2, figsize=(11, 3.2))
names = list(audit["subsets"])
pos = np.array([audit["subsets"][s]["positive"] for s in names])
tot = np.array([audit["subsets"][s]["slices"] for s in names])
axes[0].bar(names, tot - pos, color="#c9ced6", label="empty mask")
axes[0].bar(names, pos, bottom=tot - pos, color="#2a9d8f", label="annotated abnormality")
axes[0].set_ylabel("slices")
axes[0].set_title("Slice-level balance", loc="left")
axes[0].legend(frameon=False)
fg = [audit["subsets"][s]["fg_percent"] for s in names]
axes[1].bar(names, fg, color="#2a9d8f")
axes[1].set_ylabel("% of pixels")
axes[1].set_title("Pixel-level balance: foreground share", loc="left")
for i, v in enumerate(fg):
    axes[1].text(i, v, f"{v:.2f} %", ha="center", va="bottom", fontsize=8)
plt.tight_layout()
plt.show()
```

<!-- cell -->

About 65 % of slices are empty and only about 1 % of pixels are foreground. A model that predicts "no abnormality"
everywhere would reach about 99 % pixel accuracy (Section 8.1), which is why every metric in this project is
built on the foreground: Dice, IoU, precision, recall, boundary distances.

### 4.5 Abnormality size distribution

Computed here from the local dataset cache when it is available (aggregate counts, no image content). The dashed
lines are the size-stratum edges fixed from **training** positive slices before test evaluation
(33rd and 67th percentiles; Section 8.4).

```python
protocol = nb.repo_json("configs/eval/m5_test_protocol.json")
edges = protocol["size_strata"]["edges_px"]
if nb.CACHE.exists():
    with np.load(nb.CACHE) as z:
        area = z["masks"].sum(axis=(1, 2), dtype=np.int64)
        subset_of_slice = z["subset"]
    fig, ax = plt.subplots(figsize=(11, 3.2))
    bins = np.logspace(np.log10(5), np.log10(65536 * 0.13), 40)
    for s, c in zip(
        ("train", "validation", "test"), ("#264653", "#e9c46a", "#e76f51"), strict=True
    ):
        a = area[(subset_of_slice == s) & (area > 0)]
        ax.hist(
            a,
            bins=bins,
            histtype="step",
            lw=1.6,
            color=c,
            density=True,
            label=f"{s} (n = {len(a)})",
        )
    for e in edges:
        ax.axvline(e, color="#555", ls="--", lw=0.9)
    ax.set_xscale("log")
    ax.set_xlabel("annotated area per positive slice (px, log scale); 1 % of the image = 655 px")
    ax.set_ylabel("density")
    ax.legend(frameon=False)
    ax.set_title("Abnormality size on positive slices", loc="left")
    plt.show()
    sizes = pd.Series(area[area > 0]).describe(percentiles=[0.1, 0.33, 0.5, 0.67, 0.9])
    nb.show(
        sizes.round(1).rename("px").reset_index().rename(columns={"index": "statistic"}),
        "Annotated area on all positive slices (px)",
    )
    del area
else:
    nb.note(
        "Dataset cache absent: the size distribution is summarized by the audited percentiles above "
        f"(P10 {fgp['p10']} %, P50 {fgp['p50']:.2f} %, P90 {fgp['p90']:.2f} % of the image)."
    )
print(f"Size-stratum edges (training p33 / p67): {edges[0]:.1f} px / {edges[1]:.1f} px")
```

<!-- cell -->

Sizes span three orders of magnitude, so a single model must delineate both regions of a few dozen pixels and
regions covering more than a tenth of the image. Small regions are where the models fail most (Section 9.5).

### 4.6 Representative images and masks

Training slices at the 10th, 50th and 90th percentile of annotated area and one empty slice, chosen by rank, not by
appearance. These are patient-derived images: shown in the private submission export only.

```python
if nb.PRIVATE and nb.CACHE.exists():
    with np.load(nb.CACHE) as z:
        keep = z["subset"] == "train"
        images, masks = z["images"][keep], z["masks"][keep]
    area = masks.sum(axis=(1, 2), dtype=np.int64)
    pos_idx = np.flatnonzero(area > 0)
    order = pos_idx[np.argsort(area[pos_idx], kind="stable")]
    picks = [(f"P{q} area", order[int(round(q / 100 * (len(order) - 1)))]) for q in (10, 50, 90)]
    picks.append(("empty mask", np.flatnonzero(area == 0)[len(np.flatnonzero(area == 0)) // 2]))
    fig, axes = plt.subplots(len(picks), 5, figsize=(11, 9))
    for r, (label, i) in enumerate(picks):
        for c, title in enumerate(("pre-contrast", "FLAIR", "post-contrast")):
            axes[r, c].imshow(images[i, c], cmap="gray", vmin=0, vmax=255)
            axes[r, c].set_title(title if r == 0 else "", fontsize=9)
        axes[r, 3].imshow(masks[i], cmap="gray")
        axes[r, 3].set_title("mask" if r == 0 else "", fontsize=9)
        axes[r, 4].imshow(images[i, 1], cmap="gray", vmin=0, vmax=255)
        axes[r, 4].contour(masks[i], levels=[0.5], colors="#ffb000", linewidths=1)
        axes[r, 4].set_title("FLAIR + annotation" if r == 0 else "", fontsize=9)
        axes[r, 0].set_ylabel(f"train, {label}\n{area[i]} px", fontsize=8)
        for ax in axes[r]:
            ax.set_xticks([])
            ax.set_yticks([])
    plt.tight_layout()
    plt.show()
    nb.SHOWN_PRIVATE.append("dataset cache: representative training slices")
    del images, masks
else:
    nb.note(
        "<b>Representative MRI slices and masks</b><br>Withheld from the public notebook "
        "(patient-derived images; dataset licence, D-016). Shown in the private submission export, "
        "generated from the local dataset cache."
    )
```

<!-- cell -->

## 5. Preprocessing and augmentation

### 5.1 The original weakness: dark MRI volumes

Deliverable 2 scaled every image by a fixed $x' = x/255$. Its 5-epoch A1 baseline reached a validation patient
Dice of 0.5989, and two validation patients received **Dice 0** (nothing detected). The M1 audit found why: they are
the darkest FLAIR volumes in the whole dataset, darker than every training patient, while their lesion-to-brain
contrast and lesion sizes are typical. With fixed scaling the network sees a global brightness shift it never met
in training. The professor's note *"Redo preprocessing"* was interpreted on this evidence (D-015).

```python
missed = audit["missed_validation_patients"]
dark = pd.DataFrame(
    [
        {
            "Validation patient": f"D2-missed patient {k}",
            "Mean FLAIR brain intensity (0–255)": round(v["flair_brain_mean"], 1),
            "Percentile among training patients": v["train_percentile"]["flair_brain_mean"],
            "Lesion-to-brain intensity ratio": round(v["lesion_to_brain_ratio"], 2),
            "Ratio percentile among training": v["train_percentile"]["lesion_to_brain_ratio"],
            "Positive slices": v["positive_slices"],
        }
        for k, v in enumerate(missed.values(), start=1)
    ]
)
nb.show(
    dark,
    "The two validation patients missed by Deliverable 2 (identifiers omitted)",
    "docs/evidence/m1_dataset_audit.json",
)

if nb.CACHE.exists():
    with np.load(nb.CACHE) as z:
        flair, pid, subset_of_slice = z["images"][:, 1], z["patient_id"], z["subset"]
    df = pd.DataFrame(
        {
            "pid": pid,
            "subset": subset_of_slice,
            "sum": flair.sum(axis=(1, 2), dtype=np.int64),
            "n": (flair > 0).sum(axis=(1, 2)),
        }
    )
    del flair
    per_patient = df.groupby(["pid", "subset"])[["sum", "n"]].sum().reset_index()
    per_patient["mean"] = per_patient["sum"] / per_patient["n"]
    fig, ax = plt.subplots(figsize=(11, 2.6))
    for k, s in enumerate(("train", "validation", "test")):
        v = per_patient.loc[per_patient["subset"] == s, "mean"]
        ax.scatter(
            v,
            np.full(len(v), k) + np.random.default_rng(k).uniform(-0.15, 0.15, len(v)),
            s=14,
            color=("#264653", "#e9c46a", "#e76f51")[k],
        )
    tmin = per_patient.loc[per_patient["subset"] == "train", "mean"].min()
    ax.axvline(tmin, color="#555", ls="--", lw=0.9)
    ax.text(tmin, 2.45, " darkest training patient", fontsize=7.5, va="top")
    ax.set_yticks([0, 1, 2], ["train", "validation", "test"])
    ax.set_xlabel(
        "mean of nonzero FLAIR pixels per patient (0–255), computed from the dataset cache"
    )
    ax.set_title(
        "Patient brightness varies widely; some validation and test patients lie below the training range",
        loc="left",
    )
    plt.show()
    below = per_patient[(per_patient["subset"] != "train") & (per_patient["mean"] < tmin)]
    print("Patients darker than every training patient:", below.groupby("subset").size().to_dict())
```

<!-- cell -->

### 5.2 Normalization

**Unit scaling (Deliverable 2):** $\;x'_{c,ij} = x_{c,ij} / 255$ — a fixed map, so the brightness of the scanner
and patient passes straight into the network.

**Per-slice, per-channel z-score (final, D-015).** For channel $c$ of one slice, statistics use only that slice's
nonzero pixels $\Omega_c = \{(i,j) : x_{c,ij} > 0\}$ (the head, not the black background):

$$\mu_c = \frac{1}{|\Omega_c|}\sum_{(i,j)\in\Omega_c} x_{c,ij}, \qquad
\sigma_c^2 = \frac{1}{|\Omega_c|}\sum_{(i,j)\in\Omega_c} \left(x_{c,ij}-\mu_c\right)^2, \qquad
x'_{c,ij} = \frac{x_{c,ij}-\mu_c}{\max(\sigma_c,\,1)} .$$

The transform is applied to every pixel (so zero fill from augmentation matches the natural background). It uses
no label, no other slice and no statistic of the validation or test sets, so it is equally valid for training,
evaluation and a single uploaded slice in the application. The $\max(\sigma_c, 1)$ guard avoids division by a
near-zero spread on almost empty channels. The demonstration below uses a **synthetic** slice: darkening it by a
factor of 0.3 changes the unit-scaled input threefold but leaves the z-scored input unchanged up to rounding.

```python
from brainsight.data import PreprocessConfig
from brainsight.inference.predictor import preprocess

rng = np.random.default_rng(1)
yy, xx = np.mgrid[:256, :256]
head = ((yy - 128) / 100) ** 2 + ((xx - 128) / 85) ** 2 < 1
lesion = ((yy - 110) / 18) ** 2 + ((xx - 150) / 22) ** 2 < 1
synthetic = np.where(head, 90 + 15 * rng.standard_normal((256, 256)), 0) + 80 * lesion
synthetic = np.clip(np.stack([synthetic] * 3, -1), 0, 255).astype(np.uint8)
dark = (synthetic * 0.3).round().astype(np.uint8)

rows = []
for name in ("unit", "slice_zscore"):
    cfg = PreprocessConfig(normalization=name)
    a, b = preprocess(synthetic, cfg)[0, 1], preprocess(dark, cfg)[0, 1]
    rows.append(
        {
            "Normalization": name,
            "Lesion mean (normal)": f"{a[lesion].mean():.3f}",
            "Lesion mean (darkened ×0.3)": f"{b[lesion].mean():.3f}",
            "Max |difference| inside head": f"{(a - b)[head].abs().max():.3f}",
        }
    )
nb.show(pd.DataFrame(rows), "Brightness invariance on a synthetic slice (FLAIR channel)")
```

<!-- cell -->

### 5.3 Preprocessing pilot experiments (validation only)

Before the main experiments, three short **screening pilots** (A1, seed 41, 10 epochs, validation only) fixed the
normalization and the Dice-loss formulation. The selection rule was written down before the results were read
(D-020): keep the z-score unless unit scaling wins by ≥ 0.02 on both the best and the last-3-epoch patient Dice; for
the Dice loss, the per-slice form replaces the batch-pooled form only if it wins by ≥ 0.02 on both.

```python
pilots = nb.evidence("m4_pilots.json")["runs"]
rows = []
for label, r in zip(("P1", "P2", "P3"), pilots, strict=True):
    b = r["best"]
    missed_d = list(b["missed_patients_dice"].values())
    rows.append(
        {
            "Pilot": label,
            "Normalization": r["normalization"],
            "Dice loss": r["dice_mode"],
            "Best patient Dice (epoch)": f"{b['patient_dice']:.4f} ({b['epoch']})",
            "Mean of last 3 epochs": f"{r['mean_last3_patient_dice']:.4f}",
            "Global Dice": f"{b['global_dice']:.4f}",
            "Positive-slice Dice": f"{b['positive_slice_dice']:.4f}",
            "Empty-slice FP rate": f"{b['empty_slice_fp_rate']:.4f}",
            "D2-missed patients' Dice": " / ".join(f"{d:.3f}" for d in missed_d),
        }
    )
nb.show(
    pd.DataFrame(rows),
    "Screening pilots (A1, seed 41, 10 epochs, validation, threshold 0.5)",
    "docs/evidence/m4_pilots.json",
)
```

<!-- cell -->

* **Normalization (P1 vs P2):** the z-score is ahead by about 0.20 patient Dice on both scores, and with unit
  scaling the two D2-missed patients again score 0. The z-score was kept.
* **Dice formulation (P2 vs P3):** the difference (≈ 0.005) is far below the 0.02 margin and inside single-seed
  noise, so the pre-stated rule kept the **batch-pooled** Dice. P3 has better global and positive-slice Dice but 4.6×
  the false-positive rate on empty slices, so neither form dominates.
* These were screens (one seed, ten epochs), not experiments; their checkpoints were discarded.

### 5.4 Synchronized image–mask augmentation (training only)

One random draw per sample defines a single geometry — horizontal flip ($p = 0.5$) and rotation
$\theta \sim \mathcal{U}(-10°, 10°)$ — that is applied to all three channels (bilinear) **and** the mask (nearest
neighbour, so it stays binary), with zero fill. The slice label is recomputed after the transform. Validation and
test data are never augmented. Demonstration on a synthetic slice with our own transform
(`brainsight.data.dataset._affine`): the annotation contour follows the image exactly.

```python
from brainsight.data.dataset import _affine

img = torch.from_numpy(synthetic.transpose(2, 0, 1)).float()
msk = torch.from_numpy(lesion[None].astype(np.float32))
fig, axes = plt.subplots(1, 4, figsize=(11, 3))
for ax, (angle, flip) in zip(axes, [(0, False), (10, False), (-7, True), (4, True)], strict=True):
    ti, tm = _affine(img, msk, angle, 1.0, flip)
    assert set(torch.unique(tm).tolist()) <= {0.0, 1.0}  # nearest-neighbour keeps the mask binary
    ax.imshow(ti[1], cmap="gray", vmin=0, vmax=255)
    ax.contour(tm[0], levels=[0.5], colors="#ffb000", linewidths=1.2)
    ax.set_title(f"rotation {angle:+d}°, flip {'yes' if flip else 'no'}", fontsize=9)
    ax.axis("off")
plt.suptitle(
    "Synthetic slice: one shared geometry for image and mask", x=0.01, ha="left", fontsize=10
)
plt.tight_layout()
plt.show()
```
