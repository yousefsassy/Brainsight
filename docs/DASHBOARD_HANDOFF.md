# BrainSight dashboard handoff

The two-page Streamlit app starts at MRI Analyzer. The sidebar, overview, comparison,
standalone reporting and advanced controls are absent from navigation. Research Results
uses the saved M5 per-seed and aggregate evaluation plus the M3 parameter profile.
Only the five exported runs have local epoch curves. No test evaluation is required.

Use the README launch sequence. The ZIP contains its own m5 directory. Keep the
manifest beside the five run directories. The app checks it before loading a CPU
model and caches at most two networks. A2 seed 43 is the default. Preprocessing,
weights, mask threshold and the quantification pipeline are unchanged.

The upload confirmation records the user's assertion of channel provenance. It cannot
independently identify MRI modalities. All validation slices are selectable by patient.
Dataset details shows the original ID. Each patient's initial slice maximizes annotated area.
These defaults are for demonstration and cannot estimate performance.

For a walkthrough, choose Demo images, run A2, generate a report and download Markdown.
Switching the input or model clears previous findings. A5 also displays its uncalibrated
slice score and agreement with the mask. Ollama receives de-identified measurements.
Its output is checked against the findings. Failures use the deterministic template.
Keep screenshots and all medical images outside Git.

Run the dashboard regression suite from the repository root.

```bash
uv run --group app python -m pytest -q tests/test_app.py tests/test_experiments.py \
  tests/test_inference.py tests/test_quantification.py tests/test_reporting.py tests/test_split_manifest.py
```
