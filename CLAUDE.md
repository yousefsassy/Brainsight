# CLAUDE.md — BrainSight AI

Guidance for Claude Code (and any contributor) working in this repository.

## Start here
1. Read `docs/INDEX.md` → "Current state". It says which milestone is active and what is pending.
2. Work only inside the authorized milestone. Milestones are M0–M9; the next one starts only after the
   team accepts the current one and explicitly authorizes it.
3. At the end of a session: update `docs/INDEX.md` (current state), add a `docs/DEVLOG.md` entry, and
   record new decisions in `docs/DECISIONS.md`.

## Naming
- Milestones: **M0–M9**. Architectures: **A1–A5** (A1 U-Net, A2 Attention U-Net, A3 U-Net + Transformer
  bottleneck, A4 Hybrid Transformer Attention U-Net, A5 multi-task hybrid). Never use "M1" for a model.
- Segmentation target: **FLAIR abnormality** (see `docs/DATASET_SPECIFICATION.md` §2).

## Research integrity (non-negotiable)
- Never fabricate, estimate-as-fact, or "fill in" metrics, timings or results. Every reported number comes
  from a saved run output or a command executed in the session, and says which.
- The test split (`configs/splits/lgg_patient_split_v1.json`, 16 patients) is used once, for final
  evaluation of frozen configurations. All tuning uses validation.
- Never mix slices of one patient across subsets. Augment training data only.
- Do not change the frozen split, preprocessing, or protocol silently: write a decision record first.
- All core models are randomly initialized and trained from scratch. Pretrained parts are complementary only.
- Do not edit `src/brainsight/training/`, `configs/train/m5_main.toml` or `configs/queue/m5_main.toml`
  while the M5 queue runs (check `status`); runs record the commit they started from.
- No physical units (mm, cm³) and no left/right claims: the data has no spacing or verified orientation.
- Never present outputs as diagnoses. The LLM (if any) only rephrases structured findings; the template
  report must always work offline. No images, IDs or clinical metadata go to external services.
- State disagreements with the plan in `docs/DECISIONS.md` before acting on them.

## Repository rules
- Shared logic lives in `src/brainsight/`; notebooks, scripts and the app import it (no copies).
- Create a subpackage only when implementing it; no empty placeholders.
- Never commit: datasets (`data/`), checkpoints/`*.pt`, `runs/`, `.env`, credentials,
  `references/private/`. The repository is **public**.
- Never modify files in `references/` (byte-exact, hashes in `references/README.md`).
- No force-push or history rewriting. Commit messages: conventional style (`feat:`, `fix:`, `docs:`, `chore:`).

## Commands
```powershell
uv sync                                   # create/update .venv from uv.lock
uv run pytest                             # tests (GPU test skips without CUDA)
uv run ruff check . ; uv run ruff format --check .
uv run python scripts/check_env.py        # environment report (add --json PATH to save)
uv run --env-file .env <command>          # use local environment variables
uv run python -m brainsight.training status            # training queue progress
powershell -File scripts\launch_queue.ps1 configs\queue\m5_main.toml  # detached queue
uv export --no-hashes --no-dev --no-emit-project --emit-index-url --format requirements-txt -o requirements.txt
```
After changing dependencies: `uv lock`, re-export `requirements.txt`, commit both.

## Documentation hierarchy
`docs/INDEX.md` maps each topic to one authoritative document. Update the authority; link from elsewhere.
