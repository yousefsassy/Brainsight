# Reference materials

Source materials for the project. Files here are kept **byte-identical** to what the team supplied
(`.gitattributes` disables line-ending conversion). Never edit them; derive new work elsewhere.

| File | Committed | SHA-256 | Notes |
|---|---|---|---|
| `deliverable2/BrainSight_AI_Deliverable_2-2.ipynb` | Yes | `68a204b7294d81c5cbfed8519b30c4ef2a28af2258c6deeefe70608d2336c634` | Team's Deliverable 2 notebook (Colab, executed outputs). Audit: [docs/NOTEBOOK_AUDIT.md](../docs/NOTEBOOK_AUDIT.md). Scanned for secrets: none (only the instruction text "use a Colab `KAGGLE_API_TOKEN` secret"). |
| `private/Notes_261204_112705.pdf` | **No** (git-ignored) | `0dc5fe8168253f12c287a49e7c56293429daed7d304bebfc4f5bbbdafd28f2f9` | Professor meeting notes, one page. Transcribed and interpreted in [docs/REQUIREMENTS.md](../docs/REQUIREMENTS.md#4-professor-meeting-notes). |
| `private/requirements_screenshot_1..5.png` | **No** (git-ignored) | see `sha256sum references/private/*` | Screenshots of the official CS495 requirements and the HC_1 feedback table. Transcribed in [docs/REQUIREMENTS.md](../docs/REQUIREMENTS.md). |

## Why some materials are not committed

The GitHub repository is **public**. Course documents (instructor-authored), grading feedback and
personal meeting notes are not ours to publish, and the notes name a staff member. Their content
that matters for the project is transcribed in `docs/REQUIREMENTS.md`. Decision record:
[D-003](../docs/DECISIONS.md). If the team decides to publish them, remove `references/private/`
from `.gitignore` deliberately.

Every team member keeps their own copy of `references/private/` locally (it is not in Git).
