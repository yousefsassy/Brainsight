## 9. Experimental results

All numbers in this section are read from `docs/evidence/m5_final_evaluation.json` (validation and test evaluation
of the 15 validation-selected checkpoints), `m5_validation_comparison.json` (training histories) and
`m5_probes.json`. Values are mean ± sample SD over seeds 42, 43, 44 unless stated otherwise. **Validation** results
were used to select checkpoints and are therefore optimistic; **test** results come from the single evaluation on
16 unseen patients.

### 9.1 The 15 training runs

```python
vc = nb.evidence("m5_validation_comparison.json")
runs = vc["runs"]
rows = []
for r in runs:
    starts = [c for c in r["commits"] if c[0] == "start"]
    resumes = [c for c in r["commits"] if c[0] != "start"]
    rows.append(
        {
            "Arch": r["arch"],
            "Seed": r["seed"],
            "Epochs run": r["epochs_completed"],
            "Best epoch": r["best_epoch"],
            "Stop": r["stop_reason"].replace("_", " "),
            "Val. patient Dice (best)": f"{r['best']['patient_dice']:.4f}",
            "Training time (h)": f"{r['train_time_h']:.2f}",
            "Median epoch (s)": f"{r['median_epoch_s']:.1f}",
            "γ at best epoch": "–" if r["gamma_best"] is None else f"{r['gamma_best']:+.4f}",
            "Resumed": "yes" if r["resumed"] else "no",
            "Tree at start": "dirty" if any("dirty=True" in c[2] for c in starts) else "clean",
            "Tree at resume": ("dirty" if any("dirty=True" in c[2] for c in resumes) else "clean")
            if resumes
            else "–",
        }
    )
runs_df = pd.DataFrame(rows).sort_values(["Arch", "Seed"])
nb.show(
    runs_df,
    f"All {len(runs)} M5 runs (validation-selected checkpoints)",
    "docs/evidence/m5_validation_comparison.json",
)
assert len(runs) == 15 and not vc["missing"] and not vc["problems"]
print(
    f"Total GPU training time: {sum(r['train_time_h'] for r in runs):.1f} h on one RTX 3060 (sequential queue)."
)
```

<!-- cell -->

All 15 runs completed; none failed in the final queue. Two runs were resumed after an interruption (A4 s42 at
epoch 30 and A3 s42 at epoch 1) and three runs started or resumed from a working tree with uncommitted changes; these
provenance limitations are discussed in Section 16.

### 9.2 Learning curves

```python
nb.figure(
    "fig03_learning_curves.png",
    "Figure 9.1 — Top: training (colour) and validation (grey) segmentation loss per epoch; bottom: validation "
    "patient Dice, best epoch marked. Line style = seed (42 solid, 43 dashed, 44 dotted).",
)
```

<!-- cell -->

Training loss decreases smoothly for every model while the validation patient Dice rises quickly in the first epochs
and then fluctuates by a few hundredths between neighbouring epochs: the 17-patient validation set is noisy, which
is why selection uses the best epoch and why seeds are reported.

### 9.3 Validation results (used for selection)

```python
OVERLAP = {
    "Patient Dice": "overlap.patient_dice",
    "Global Dice": "overlap.global_dice",
    "IoU": "overlap.iou",
    "Precision": "overlap.precision",
    "Recall": "overlap.recall",
    "Positive-slice Dice": "overlap.positive_slice_dice",
    "Empty-slice FP rate": "overlap.empty_slice_fp_rate",
}
nb.show(
    nb.arch_table("validation", OVERLAP),
    "Validation, 17 patients, 643 slices, threshold 0.5",
    "m5_final_evaluation.json → subsets.validation.per_arch",
)
```

<!-- cell -->

### 9.4 Independent test results (single evaluation)

```python
nb.show(
    nb.arch_table("test", OVERLAP),
    "Test, 16 patients, 572 slices, threshold 0.5",
    "m5_final_evaluation.json → subsets.test.per_arch",
)
BOUNDARY = {
    "HD95 (px)": "boundary.hd95_px",
    "ASSD (px)": "boundary.assd_px",
    "Missed slices (of 204)": "boundary.missed_slices",
    "FP on empty slices (of 368)": "boundary.false_positive_on_empty_slices",
    "Specificity": "overlap.specificity",
}
nb.show(
    nb.arch_table("test", BOUNDARY, digits=2).assign(
        Specificity=nb.arch_table("test", {"Specificity": "overlap.specificity"}, digits=5)[
            "Specificity"
        ]
    ),
    "Test boundary distances and failure counts per run (mean ± SD over seeds)",
)
nb.figure(
    "fig01_architecture_comparison.png",
    "Figure 9.2 — Patient macro Dice per architecture, validation and test: mean ± SD over seeds (circle) and "
    "the three individual seeds (small markers).",
)
nb.figure(
    "fig02_seed_comparison.png",
    "Figure 9.3 — Each seed from validation (hollow) to test (filled).",
    width=760,
)
```

<!-- cell -->

Every architecture reaches a test patient Dice between 0.81 and 0.87, with HD95 of 11–15 px and ASSD of 3–4 px.
The differences between A1–A4 (at most 0.028) are of the same order as the seed SDs (0.008–0.020), and A5 has both
the lowest mean and the largest seed spread.

```python
nb.figure(
    "fig04_patient_dice_distributions.png",
    "Figure 9.4 — Seed-averaged Dice of every patient (one point per patient), validation and test.",
)
fail = nb.final()["subsets"]["test"]["failure_cases"]
worst = pd.DataFrame(
    [
        {
            "Rank": w["rank"],
            **{a: f"{w['patient_dice_by_arch'][a]:.3f}" for a in nb.ARCHS},
            "Channels": w["channel_group"],
            "Positive slices": w["positive_slices"],
            "Median annotated area (px)": w["annotated_px_median_positive"],
        }
        for w in fail["worst_patients"]
    ]
)
nb.show(worst, "Lowest-scoring test patients (seed-averaged patient Dice; identifiers omitted)")
```

<!-- cell -->

The weakest test patient (large abnormalities, complete sequences) scores 0.49–0.66 for every architecture, so the
largest errors are shared failures of the approach rather than of one design. The second patient shows the largest
disagreement between architectures (A1 0.88 versus A5 0.51): a single patient can move a 16-patient mean by
about 0.02.

### 9.5 Performance by abnormality size

```python
STRATA = {
    f"{s.capitalize()} {m}": f"size_strata.{s}.{k}"
    for s in ("small", "medium", "large")
    for m, k in (("Dice", "positive_slice_dice"), ("detection", "detection_rate"))
}
nb.show(
    nb.arch_table("test", STRATA, digits=3),
    "Test positive-slice Dice and detection rate per size stratum",
)
nb.figure(
    "fig06_size_strata.png",
    "Figure 9.5 — Test performance by annotated size (training-derived strata).",
)
```

<!-- cell -->

Small abnormalities (≤ 894 px, about 1.4 % of the image) are the main weakness of every model: Dice drops to about
0.63–0.69 and roughly one small lesion in ten is not detected at all (no overlapping pixel), against Dice above 0.8 and detection ≥ 0.975 for
medium and large ones.

### 9.6 Architecture rankings

```python
rank = pd.DataFrame(
    {s: nb.final()["subsets"][s]["ranking_by_mean_patient_dice"] for s in ("validation", "test")}
)
rank.index = [f"{i}." for i in range(1, 6)]
nb.show(rank.reset_index().rename(columns={"index": "Rank"}), "Ranking by mean patient Dice")
```

<!-- cell -->

The rankings disagree: A3 and A2 lead on validation (0.8479 and 0.8477, a difference of 0.0002), A1 leads on test.
Only the position of A5 (last) is stable. A ranking based on differences smaller than the seed spread is not
reliable evidence of superiority on either subset (D-038).

### 9.7 Confidence intervals and statistical comparisons

```python
def contrast_table(subset):
    rows = []
    for c in nb.final()["subsets"][subset]["contrasts"]:
        w = c["wilcoxon"]
        rows.append(
            {
                "Contrast": c["contrast"],
                "Mean Δ patient Dice": f"{c['mean_difference']:+.4f}",
                "95 % bootstrap CI": f"[{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}]",
                "Patients ↑ / ↓": f"{c['patients_higher']} / {c['patients_lower']}",
                "Wilcoxon p": f"{w['p']:.4f}",
                "Holm p": f"{w['p_holm']:.4f}",
                "Evidence": "supported (Holm < 0.05)"
                if w["p_holm"] < 0.05
                else ("CI excludes 0, not after Holm" if c["ci_excludes_zero"] else "inconclusive"),
            }
        )
    return pd.DataFrame(rows)


nb.show(contrast_table("test"), "Planned contrasts, test (n = 16 patients, seed-averaged)")
nb.show(
    contrast_table("validation"),
    "Same contrasts on validation (n = 17; selection data, optimistic)",
)
nb.figure(
    "fig05_paired_contrasts.png",
    "Figure 9.6 — Planned contrasts with 95 % bootstrap CIs (test black, validation grey).",
)
```

<!-- cell -->

**Statistically supported:** A5 − A4 is negative on test (−0.029, CI [−0.050, −0.011], Holm p = 0.010) and on
validation (−0.026, Holm p < 0.001). This is the only contrast that survives correction on either subset.

**Inconclusive:** attention (A2 − A1, A4 − A3) and the interaction are centred near zero with intervals spanning zero.
The Transformer contrasts (A3 − A1, A4 − A2) are negative on test (about −0.02; the A4 − A2 interval excludes zero)
but do not survive Holm correction, and on validation they are near zero or positive. A Transformer disadvantage is
therefore *suggested on test but not established*.

### 9.8 Secondary validation-selected thresholds

Each run also has a threshold tuned on validation (grid 0.05–0.95), applied once to test and reported separately; it
never replaces the 0.5 results.

```python
thr = nb.final()["secondary_thresholds"]
t_rows = []
for a in nb.ARCHS:
    m = nb.final()["subsets"]["test"]["per_arch"][a]["metrics"]
    t_rows.append(
        {
            "Arch": a,
            "Thresholds (s42 / s43 / s44)": " / ".join(
                f"{thr[k]:.2f}" for k in sorted(thr) if k.startswith(a.lower())
            ),
            "Test patient Dice @ 0.5": nb.mean_sd(m["overlap.patient_dice"]),
            "Test patient Dice @ tuned": nb.mean_sd(m["overlap_secondary_threshold.patient_dice"]),
            "Change": f"{m['overlap_secondary_threshold.patient_dice']['mean'] - m['overlap.patient_dice']['mean']:+.4f}",
        }
    )
nb.show(pd.DataFrame(t_rows), "Secondary threshold: validation-tuned per run, applied once to test")
```

<!-- cell -->

The tuned thresholds vary widely between seeds (0.05–0.75) yet change test Dice by at most a few thousandths: the
threshold is not what limits these models, and tuning it brings no benefit. The primary 0.5 results stand.

### 9.9 Parameters and computational cost

```python
lat = nb.evidence("m5_probes.json")["latency"]
cost = []
for a in nb.ARCHS:
    rr = [r for r in runs if r["arch"] == a]
    cost.append(
        {
            "Arch": a,
            "Parameters": f"{PARAMS[a]:,}",
            "Median epoch (s)": f"{np.mean([r['median_epoch_s'] for r in rr]):.1f}",
            "Training per run (h, mean)": f"{np.mean([r['train_time_h'] for r in rr]):.2f}",
            "GPU latency, batch 1 (ms)": f"{lat[a]['gpu_ms_median']:.1f}",
            "CPU latency, batch 1 (ms)": f"{lat[a]['cpu_ms_median']:.0f}",
            "Test patient Dice": nb.mean_sd(
                nb.final()["subsets"]["test"]["per_arch"][a]["metrics"]["overlap.patient_dice"]
            ),
        }
    )
    assert (
        lat[a]["parameters"] == PARAMS[a]
    )  # the evaluated models have the parameter counts computed in Section 6
nb.show(
    pd.DataFrame(cost),
    "Cost versus quality (latency: median of 100 runs after 10 warm-ups; RTX 3060 / 8 CPU threads)",
    "m5_probes.json, m5_validation_comparison.json",
)
nb.figure(
    "fig13_complexity_speed.png",
    "Figure 9.7 — Parameters, latency and training time per architecture.",
)
```

<!-- cell -->

The added components cost up to 22 % more parameters and up to 80 % more GPU latency (A4), and they did not buy
accuracy. All five models run on a CPU in under 0.1 s per slice, which is what makes CPU deployment practical.

```python
nb.figure(
    "fig07_empty_slice_false_positives.png",
    "Figure 9.8 — Fraction of empty slices with at least one predicted pixel (validation hollow, test filled).",
    width=760,
)
```

<!-- cell -->

## 10. Ablation study and interpretation

### 10.1 The 2 × 2 factorial design

A1–A4 cross the two components. Main effects and the interaction, on test (seed-averaged patient Dice):

```python
def grid(subset):
    m = {
        a: nb.final()["subsets"][subset]["per_arch"][a]["metrics"]["overlap.patient_dice"]["mean"]
        for a in nb.ARCHS
    }
    table = pd.DataFrame(
        {"No Transformer": [m["A1"], m["A2"]], "Transformer": [m["A3"], m["A4"]]},
        index=["No attention gates", "Attention gates"],
    ).round(4)
    effects = {
        "attention, without Transformer (A2 − A1)": m["A2"] - m["A1"],
        "attention, with Transformer (A4 − A3)": m["A4"] - m["A3"],
        "Transformer, without gates (A3 − A1)": m["A3"] - m["A1"],
        "Transformer, with gates (A4 − A2)": m["A4"] - m["A2"],
        "interaction (A4 − A3) − (A2 − A1)": (m["A4"] - m["A3"]) - (m["A2"] - m["A1"]),
    }
    return table, effects


for subset in ("test", "validation"):
    table, effects = grid(subset)
    nb.show(
        table.reset_index().rename(columns={"index": subset.capitalize()}),
        f"Mean patient Dice, {subset}",
    )
    print("  " + "\n  ".join(f"{k}: {v:+.4f}" for k, v in effects.items()))
```

<!-- cell -->

* **Attention gates versus baseline.** On test, adding gates changes patient Dice by −0.006 with or without the
  Transformer; on validation by +0.008 and −0.004. No evidence of a benefit or a harm.
* **Transformer versus baseline.** About −0.02 on test with or without gates, but +0.008 / −0.003 on validation and
  not significant after Holm. No evidence of a benefit; a possible small disadvantage is not established.
* **Combined attention and Transformer (A4)** is not better than either single component or the baseline.
* **Interaction.** Essentially zero on test (0.0000, CI [−0.021, +0.019]): the components are neither complementary
  nor redundant in a measurable way.

### 10.2 γ and the scaled Transformer contribution

Because the Transformer enters through $z = c + \gamma\,\mathrm{proj}(t)$ with $\gamma_0 = 0$, two probes on
**validation** slices (never test) measure how much the decoder actually uses it: the ratio
$\lVert\gamma\,\mathrm{proj}(t)\rVert / \lVert c\rVert$, and the change in validation patient Dice when $\gamma$ is set
to 0 at inference (*Transformer removal probe*).

```python
probes = nb.evidence("m5_probes.json")["runs"]
t_rows = [
    {
        "Run": k.split("__")[0].split("-")[0].upper() + " s" + k[-2:],
        "γ": f"{v['transformer']['gamma']:+.4f}",
        "‖γ·proj(t)‖ / ‖c‖ (median)": f"{v['transformer']['relative_contribution_median']:.3f}",
        "‖proj(t)‖ / ‖c‖ unscaled (median)": f"{v['transformer']['unscaled_branch_ratio_median']:.2f}",
        "Val. Dice": f"{v['transformer']['validation_patient_dice']:.4f}",
        "Val. Dice with γ = 0": f"{v['transformer']['validation_patient_dice_gamma0']:.4f}",
        "Δ (removal)": f"{v['transformer']['ablation_delta']:+.4f}",
    }
    for k, v in probes.items()
    if "transformer" in v
]
nb.show(
    pd.DataFrame(t_rows),
    "Transformer probes on validation (643 slices)",
    "docs/evidence/m5_probes.json",
)
nb.figure(
    "fig14_transformer_contribution.png",
    "Figure 10.1 — γ, scaled branch contribution and the γ = 0 removal probe.",
)
```

<!-- cell -->

$|\gamma|$ stays small (0.017–0.046), but the unscaled branch grew to several times the CNN feature norm, so the scaled
branch is not negligible in size (4–11 % of $\lVert c\rVert$ in A3/A4, 21–44 % in A5). Yet removing it from A3/A4
changes validation Dice by at most ±0.002: the decoder of A3 and A4 has learned to work essentially without the
Transformer. In A5 the removal costs up to 0.026 (s44), so the multi-task model relies on it more — without being
better for it.

### 10.3 Do the gates attend to the abnormality?

Mean attention coefficient inside the annotation divided by the mean outside, on validation positive slices:

```python
levels = ("level0_256px", "level1_128px", "level2_64px", "level3_32px")
a_rows = [
    {
        "Run": k.split("__")[0].split("-")[0].upper() + " s" + k[-2:],
        **{lv.split("_")[1]: f"{v['attention'][lv]['ratio_of_means']:.2f}" for lv in levels},
    }
    for k, v in probes.items()
    if "attention" in v
]
nb.show(
    pd.DataFrame(a_rows),
    "α inside / α outside the annotation, per gate resolution (validation, 247 positive slices)",
)
```

<!-- cell -->

In A2 and A4 the ratio exceeds 1 at most levels — the gates do emphasize the annotated region, up to 16-fold at the
coarsest level — so the gates learned a localization signal. That this did not translate into higher Dice shows
that the plain skip connections already carried enough information for the decoder. In two A5 runs the coarsest gate
emphasizes the region *less* than its surroundings (ratio < 1).

### 10.4 Multi-task versus segmentation alone: the auxiliary gradient

A5 − A4 is the one supported effect: adding the classification loss **lowered** segmentation Dice on both subsets.
This is consistent with **negative transfer** — the auxiliary objective pulling the shared representation in a
direction that does not help the main task. A probe on 40 training batches measured the cosine between the
segmentation gradient and the (λ-weighted) classification gradient on the shared encoder, bottleneck and Transformer
parameters:

```python
g_rows = [
    {
        "Run": "A5 s" + k[-2:],
        "cosine mean ± SD": f"{v['gradient_conflict']['cosine_mean']:+.3f} ± {v['gradient_conflict']['cosine_sd']:.3f}",
        "Batches with negative cosine": f"{v['gradient_conflict']['fraction_negative']:.0%}",
        "‖λ∇L_cls‖ / ‖∇L_seg‖ (median)": f"{v['gradient_conflict']['cls_to_seg_grad_norm_median']:.2f}",
    }
    for k, v in probes.items()
    if "gradient_conflict" in v
]
nb.show(
    pd.DataFrame(g_rows),
    "Gradient interaction of the two A5 losses on the shared parameters (40 training batches)",
)
```

<!-- cell -->

The cosines are small and of mixed sign (30–55 % of batches negative), so there is **no consistent gradient conflict**;
in two of three seeds the auxiliary gradient is as large as or larger than the segmentation gradient. A plausible
reading is that the classification task, which is easy (Section 12), competes for the shared capacity with a large
gradient without providing information the segmentation loss lacks. This probe describes the gradients; it does not
identify the mechanism of the Dice loss.

### 10.5 What the ablation supports — and what it does not

| Finding | Status |
|---|---|
| The auxiliary classification task lowers segmentation Dice (A5 < A4) | **Supported** on test and validation after Holm correction |
| Attention gates improve Dice | **Not supported** (effects ≈ 0 both subsets) |
| The Transformer bottleneck improves Dice | **Not supported** (negative on test, mixed on validation) |
| The Transformer bottleneck harms Dice | **Inconclusive** (test-only, does not survive Holm) |
| Attention and Transformer are complementary | **Not supported** (interaction ≈ 0) |
| Gates localize the abnormality | **Observed** on validation (ratio > 1), mechanistic probe only |
| A3/A4 decoders depend on the Transformer | **Not observed** (removal changes Dice by ≤ 0.002) |
| A1 is the best architecture | **Not established**: numerical test leader, within seed SD of A2 |

More parameters and more components did not produce a demonstrated improvement on this dataset; complexity is not
evidence of quality.
