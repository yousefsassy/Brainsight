# checkpoints/ (local only, git-ignored)

Inference-only model bundles for the Streamlit app and teammates (D-034). Nothing here is committed;
bundles are shared privately by the team, never published without approval.

```powershell
uv run python scripts/export_models.py export                 # checkpoints/m5: best validation seed per architecture
uv run python scripts/export_models.py export --all-seeds --out checkpoints/m5_all
uv run python scripts/export_models.py verify checkpoints/m5  # re-hash against MANIFEST.json
```

A bundle has the layout of `runs/` (one directory per run: `best.pt`, `config.json`, `summary.json`,
`metrics.jsonl` without per-patient values) plus `MANIFEST.json` (SHA-256 and size of every file). Point
the app at it with `BRAINSIGHT_RUNS_DIR`, or start `scripts\start_app.bat`, which uses `checkpoints\m5`
when there is no local `runs\`. The app refuses a checkpoint whose hash differs from the manifest.
