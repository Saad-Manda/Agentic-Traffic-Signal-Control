# 032 — Poster contributions rewritten around the idea and its evidence
**Date:** 2026-11-30   **Tag:** poster   **ROADMAP:** 9.2   **Status:** done; user review open

## What
Rewrote the Contributions block of the poster. The four bullets now open with what was built
or found, not with the mentor's category names:
1. **Uncertainty-gated control**: the Q-heads' disagreement σ picks the learned phase or
   Max-Pressure per intersection and decision; τ set on validation; contrast with Tan et al. [3],
   Hoel et al. [5] and Com-MP [4].
2. **Fixes the RL collapse under faulty detectors**: same weights, 870.2 → 420.5 s at noise 0.2;
   at most 6.8 s behind the best controller over six test conditions (baselines 62.2–414.6 s).
3. **Every decision can be traced**: σ, gate outcome and attention weights logged; the
   perturbation check confirmed the weights rank neighbours correctly [2].
4. **One network, unseen city**: capacity-scaled inputs, Hangzhou without retraining, 410.0 s,
   level with DQN; IDQN cannot transfer.

To make room, "Existing frameworks" became four one-line bullets (the baseline numbers are in
Table 1), and "Problem" and "Data and protocol" were shortened.

## Why
The user found the old contributions weak: "Formulation, data" read as if finding data were the
innovation, and the gate, the actual new idea, and its strongest evidence (870 → 420 s) were
buried. User decisions (30 Nov): idea-first titles without category tags; content = the gate
with its robustness numbers, explainability, and unseen-city transfer; τ calibration folded into
bullet 1 rather than its own bullet; poster only, report §1.5 unchanged for now.

**Page size not enlarged.** The layout is in inches with fixed point sizes, and a poster is
scaled to the paper when printed, so a larger page is the same as smaller text. The body text
is already 7.8 pt on a 13.33 in slide. Trimming text was chosen instead.

## How
- Edited `poster/content.yaml` only. Every result number is still a `{metric@model@condition}`
  placeholder; no layout code changed.
- Build environment: LibreOffice is not installed on Windows or in WSL, and the Windows Python
  cannot import matplotlib (NumPy ABI clash). Built with the WSL venv
  (`~/Agentic-Traffic-Signal-Control/.venv`, `python-pptx==1.0.2` from `requirements.txt` was
  missing and installed) running `scripts/build_poster.py` on the Windows checkout. The figure
  font Liberation Sans was missing in WSL (archive.ubuntu.com unreachable), so the Liberation
  2.1.5 TTFs from the official GitHub release were copied to `~/.local/share/fonts`. The
  rebuilt `poster/figures/robustness.png` is byte-identical to the committed one.
- PDF and preview PNG exported with PowerPoint (COM) instead of LibreOffice. Four builds,
  each rendered and inspected: the first two overflowed the left column (contributions pushed
  "Data and protocol" off the slide), the third fitted; the fourth re-cited [5] (Hoel et al.),
  which the new wording had left uncited.

## Result
- `poster/poster.pptx` and `poster/poster.pdf` rebuilt; left column fits, nothing clipped, all
  five references cited (PowerPoint render).
- No simulation, no `--final`, no experiment-log row.

## Files changed
| File | Action | What changed | Why |
|---|---|---|---|
| `poster/content.yaml` | modified | `contributions.items`: four idea-first bullets replace the category bullets; `existing.items`: one line each, numbers removed; `problem.text` and `setup.items` shortened | stronger contributions in the same space |
| `poster/poster.pptx` | generated | rebuilt from `content.yaml` | deliverable |
| `poster/poster.pdf` | generated | exported with PowerPoint | deliverable |
| `report/checks/claims.md` | modified | Poster table: contribution row replaced by three rows for the new typed claims and their sources | every typed poster claim has a source |
| `worklog/032-2026-11-30-poster-contributions.md` | created | this entry | work log rule |
| `worklog/README.md` | modified | index row 032 | work log rule |

## Commits
`7bee566` docs(poster): rewrite contributions as four idea-first bullets

## Next
User review of the poster. Decide whether report §1.5 should follow the same four ideas.
