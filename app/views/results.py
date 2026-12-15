"""Saved M5 evidence, independent of which selected checkpoints are installed."""

import altair as alt
import pandas as pd
import services
import streamlit as st
import ui

st.title("Research Results")
final = services.evidence("m5_final_evaluation.json")
profile = services.evidence("m3_model_profile.json")
if not final or not profile:
    st.warning("Restore the M5 evaluation and M3 model profile in docs/evidence.")
    st.stop()
val, test = (final["subsets"][key] for key in ("validation", "test"))
params = {r["arch"]: r["params"] for r in profile["benchmark"]}
st.caption(
    f"{len(params)} architectures · {len(test['per_run'])} completed runs · "
    f"{val['patients']} validation patients · {test['patients']} independent test patients"
)
summary, curves, details = st.tabs(
    ["Architecture comparison", "Training curves", "Per-seed results"]
)


def score(split, arch):
    return split["per_arch"][arch]["metrics"]["overlap.patient_dice"]


with summary:
    st.subheader("Mean patient Dice")
    st.write(
        "A1 led numerically on the independent test set. A2 remains the deployment "
        "default selected before testing."
    )
    points = []
    table = []
    for arch, name in ui.MODELS.items():
        row = {"Architecture": f"{arch} · {name}", "Parameters": f"{params[arch]:,}"}
        for split, label in [(val, "Validation"), (test, "Test")]:
            metric = score(split, arch)
            mean, sd = metric["mean"], metric["sd"]
            row[label] = f"{mean:.4f} ± {sd:.4f}"
            points.append(
                {
                    "Model": arch,
                    "Split": label,
                    "Dice": mean,
                    "Lower": mean - sd,
                    "Upper": mean + sd,
                    "SD": sd,
                }
            )
        table.append(row)
    base = alt.Chart(pd.DataFrame(points)).encode(
        y=alt.Y("Model:N", title=None),
        yOffset="Split:N",
        color=alt.Color(
            "Split:N", scale=alt.Scale(domain=["Validation", "Test"], range=["#92aaff", "#50dcca"])
        ),
        tooltip=[
            "Model",
            "Split",
            alt.Tooltip("Dice:Q", format=".4f"),
            alt.Tooltip("SD:Q", format=".4f"),
        ],
    )
    scale = alt.Scale(zero=False)
    interval = base.mark_rule(strokeWidth=2).encode(
        x=alt.X("Lower:Q", title="Patient Dice", scale=scale), x2="Upper:Q"
    )
    dots = base.mark_circle(size=85, opacity=1).encode(x=alt.X("Dice:Q", scale=scale))
    st.altair_chart(ui.style_chart(interval + dots, 240), theme=None)
    st.caption(
        "Dots show means across three seeds. Lines span one standard deviation on each side."
    )
    st.dataframe(table, hide_index=True, width="stretch")
    st.subheader("Paired test comparisons")
    st.write(
        "Adding the A5 classification task reduced segmentation Dice relative to A4. "
        "This was the only planned contrast significant after Holm correction."
    )
    st.dataframe(
        [
            {
                "Contrast": c["contrast"],
                "Mean Δ": f"{c['mean_difference']:+.4f}",
                "95% bootstrap CI": f"{c['ci95'][0]:+.4f} to {c['ci95'][1]:+.4f}",
                "Wilcoxon p": f"{c['wilcoxon']['p']:.4f}",
                "Holm p": f"{c['wilcoxon']['p_holm']:.4f}",
            }
            for c in test["contrasts"]
        ],
        hide_index=True,
        width="stretch",
    )
    st.caption("Paired Wilcoxon tests use each patient’s Dice averaged across seeds.")

with details:
    st.subheader("Patient Dice by training seed")
    st.dataframe(
        [
            {
                "Model": key[:2].upper(),
                "Seed": int(key.split("__s")[-1]),
                "Validation": f"{val['per_run'][key]['overlap']['patient_dice']:.4f}",
                "Test": f"{run['overlap']['patient_dice']:.4f}",
            }
            for key, run in test["per_run"].items()
        ],
        hide_index=True,
        width="stretch",
        height=580,
    )

with curves:
    runs = {f"{r['arch']} · Seed {r['seed']}": r for r in services.checkpoints()}
    if not runs:
        st.info("Install the exported checkpoints to view epoch logs.")
    else:
        st.caption(
            "Curves cover the exported runs with local epoch logs. "
            "The comparisons use all completed runs."
        )
        selected = runs[st.selectbox("Training run", list(runs))]
        records = []
        for rec in services.metrics(selected["run_dir"]):
            validation = rec.get("validation") or {}
            records.append(
                {
                    "Epoch": rec["epoch"],
                    "Training": (rec.get("train") or {}).get("seg"),
                    "Validation": (validation.get("loss") or {}).get("seg"),
                    "Patient Dice": validation.get("patient_dice"),
                }
            )
        if records:
            data = pd.DataFrame(records)
            for title, fields in [
                ("Segmentation loss", ["Training", "Validation"]),
                ("Validation Dice", ["Patient Dice"]),
            ]:
                st.subheader(title)
                long = data.melt("Epoch", fields, var_name="Series", value_name="Value")
                chart = (
                    alt.Chart(long)
                    .mark_line()
                    .encode(
                        x="Epoch:Q",
                        y=alt.Y("Value:Q", title=title, scale=alt.Scale(zero=False)),
                        color=alt.Color("Series:N", scale=alt.Scale(range=["#53ddcb", "#92aaff"])),
                        tooltip=["Epoch", "Series", alt.Tooltip("Value:Q", format=".4f")],
                    )
                )
                st.altair_chart(ui.style_chart(chart), theme=None)
        else:
            st.info("No epoch records for this run.")
