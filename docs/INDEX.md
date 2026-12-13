# Documentation index and handoff

## Current state (update at the end of every session)

| | |
|---|---|
| Milestone | **M2 + M3 complete — awaiting review.** M0–M1 accepted. Do not start M4 without explicit authorization (Prompt #002C). |
| Last update | 2026-12-13 |
| Code | `brainsight.data` (M1), `brainsight.models` (A1–A5, factory), `brainsight.reproducibility`; scripts `prepare_data`, `inspect_pipeline`, `profile_models`, `check_env`; 58 tests (all pass, incl. CUDA/bf16 and real-data) |
| Data | Verified dataset v2, cache `data/cache/lgg_v2_slices.npz`. Evidence: `docs/evidence/m1_*.json` |
| Models / results | A1–A5 implemented and verified, untrained. Parameters, GPU time/memory and γ gradient trace: `docs/evidence/m3_model_profile.json`, summary in ARCHITECTURE.md §4.5. No training results exist. |
| Pending team decisions | Review D-018 (gate details), D-019 (model interface); D-004; D-011 and D-015 pilots in M4 |
| Next step | M4: training infrastructure, then launch experiments (handoff below) |

## M4 handoff

```python
import torch
import torch.nn.functional as F

from brainsight.data import PreprocessConfig, build_datasets, build_loaders
from brainsight.models import build_model
from brainsight.reproducibility import seed_everything

seed_everything(42)  # deterministic cuDNN (default)
loaders = build_loaders(build_datasets(PreprocessConfig()), batch_size=16, num_workers=2, seed=42)
model = build_model("A4").cuda()  # "A1".."A5"; random init
opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
for batch in loaders["train"]:
    x, mask, label = (batch[k].cuda(non_blocking=True) for k in ("image", "mask", "label"))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model(x)
    # Raw logits, loss in float32. M4 adds Dice (D-011); A5 adds λ·BCE(out.cls_logits.float(), label).
    loss = F.binary_cross_entropy_with_logits(out.seg_logits.float(), mask)
    loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
ckpt = {"config": model.config.to_dict(), "state_dict": model.state_dict()}
# reload: build_model(ckpt["config"])
```
- Measured (RTX 3060, batch 16, bf16): 21–25 s per training epoch, ≤ 1.73 GiB; full scope 15 runs
  ≈ 4.3–10.7 GPU h (*estimated*, EXPERIMENTAL_PROTOCOL.md §8). Batch 16 / 2 workers stays (D-017).
- Log `model.transformer.gamma` per epoch for A3–A5 (D-008 note). Attention maps only via
  `model(x, return_attention=True)` under `torch.no_grad()` for figures.
- Still to build in M4: losses (D-011 pilot), patient macro-Dice on validation (D-006), schedule,
  early stopping (patience 15), run directories, checkpoints, resume, timing/memory logging, D-015 pilot.
- Windows: scripts with `num_workers > 0` must run under `if __name__ == "__main__":`. Test loader:
  final evaluation only.

## Reading order for a new session

1. `CLAUDE.md` (rules and commands) 2. this file 3. the document for the task at hand.

## Documents

| Document | Authority for |
|---|---|
| [PROJECT_OVERVIEW.md](PROJECT_OVERVIEW.md) | Identity, team, scope, roles |
| [REQUIREMENTS.md](REQUIREMENTS.md) | Official requirements, professor revision and notes, gaps, traceability |
| [NOTEBOOK_AUDIT.md](NOTEBOOK_AUDIT.md) | What Deliverable 2 did and found; weaknesses W-01…W-14 |
| [DATASET_SPECIFICATION.md](DATASET_SPECIFICATION.md) | Dataset facts, target definition, split, units, storage |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Pipeline, A1–A5 definitions, tensor shapes, code layout |
| [EXPERIMENTAL_PROTOCOL.md](EXPERIMENTAL_PROTOCOL.md) | Training, selection, metrics, statistics, naming, budget |
| [ROADMAP.md](ROADMAP.md) | Milestones, acceptance evidence, scope tiers |
| [DECISIONS.md](DECISIONS.md) | Decision log with status |
| [RISKS_AND_LIMITATIONS.md](RISKS_AND_LIMITATIONS.md) | Risk register, limitations to state in the report |
| [DEVLOG.md](DEVLOG.md) | Chronological session log |

Each fact has one home; other documents link to it instead of repeating it. If two documents disagree,
the one listed as the authority wins and the other is corrected.
