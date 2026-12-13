# checkpoints/ (local only, git-ignored)

Selected model checkpoints used by evaluation, the final notebook and the Streamlit app.
Location is overridable with `BRAINSIGHT_CHECKPOINT_DIR`. Raw per-run outputs go to `runs/`.

Checkpoints are distributed outside Git (e.g. a GitHub Release asset or shared drive). Each published
checkpoint must be listed with its SHA-256, experiment name and source commit in
`docs/EXPERIMENTAL_PROTOCOL.md` (section "Artifacts"). Naming convention:
`<experiment_name>__best.pt` (see the experiment naming rules in that document).

No checkpoints exist yet. The Deliverable 2 baseline checkpoint was saved to an ephemeral Colab
path (`/content/BrainSight_UNet_best.pt`) and was not supplied with the reference materials.
