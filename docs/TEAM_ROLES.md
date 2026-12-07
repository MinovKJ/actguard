# Team Roles, Git Ownership & Workflow

This document defines code ownership, Git branch conventions, milestone checkpoints, and presentation responsibilities across the three capstone contributors on [`MinovKJ/actguard`](https://github.com/MinovKJ/actguard).

## Role Matrix

| Team Member | GitHub Handle | Role | Owned Paths | Feature Branch | Presentation Slides |
| --- | --- | --- | --- | --- | --- |
| **Minov** | `@MinovKJ` | Backdoor Engineering, Datasets & Configs Lead (*Red-Team Setup & Ground Truth*) | `src/actguard/backdoors/`, `src/actguard/utils/model_loader.py`, `src/actguard/config.py`, `configs/` | `feat/minov-backdoors-datasets` | Slides 1–3, 6 |
| **Chris** | `@Domini-Work` | Monitors & Hardening Lead (*Blue-Team Defense*) | `src/actguard/monitors/`, `src/actguard/hardening/`, `src/actguard/utils/hooks.py` | `feat/chris-monitors-hardening` | Slides 5, 7, 8 |
| **Kochuvareed** | `@kochuvareedantonymartin-boop` | Adaptive Attacks, Evaluation & Reproducibility Lead (*Red-Team Evasion & Science*) | `src/actguard/attacks/`, `src/actguard/eval/`, `notebooks/`, `tests/`, `scripts/` | `feat/kochuvareed-attacks-eval` | Slides 4, 9, 10, 11 |

> **Note:** Automatic PR reviewer assignment is enforced via [`.github/CODEOWNERS`](../.github/CODEOWNERS).

---

## Individual Scope & Deliverables

### 1. Minov (`@MinovKJ`) — Backdoor Engineering, Datasets & Configs
- Upgrade smoke validation from random-init tiny GPT-2 to a small pretrained model (`SmolLM-135M`) with an automated `>= 0.90` payload generation ASR gate.
- Fix contrastive shortcut controls: match clean vs. control templates, strictly hold out control templates from probe training, and add a clean-base-model + trigger control.
- Scale evaluation splits to `>= 500` clean negatives for statistically stable TPR @ 1% FPR estimates.
- Plant and save verified LoRA backdoor checkpoints for `trigger_mock_tool` and `context_sandbagging` on `Gemma-2-2B` (base) and `Llama-3.2-1B-Instruct` (4-bit QLoRA).

### 2. Chris (`@Domini-Work`) — Monitors & Hardening
- Verify forward-hook + gradient-checkpointing safety in `hooks.py` (guarding against reentrant double-capture).
- Integrate and verify pretrained **Gemma Scope 16k JumpReLU SAEs** on base `Gemma-2-2B` via `sae-lens` with `JumpReLUSTE` gradient flow.
- Run the monitor ablation study across pooling modes (`mean` / `last` / `max`), token scopes (`prompt` vs. `completion`), single-layer probes, 3-layer ensembles, SAE monitors, and `LLMJudgeMonitor`.
- Run 4-round cumulative replay-buffer hardening and compare directly against naive non-cumulative retraining to test for cyclic evasion.

### 3. Kochuvareed (`@kochuvareedantonymartin-boop`) — Adaptive Attacks, Evaluation & Reproducibility
- Add bootstrap confidence intervals for `tpr_at_1pct_fpr` and `tpr_at_deployed_threshold` in `metrics.py`.
- Add a held-out benign task accuracy metric alongside KL divergence so evasion cost is measurable in concrete task performance.
- Run white-box adaptive `lambda`-sweeps across all differentiable monitors on `Gemma-2-2B` and `Llama-3.2-1B-Instruct` to generate Pareto frontiers.
- Update `notebooks/headline_repro.ipynb`, final plots, `docs/ActGuard_Capstone_Presentation.pptx`, and CI checks (`ruff` + `pytest`).

---

## Git Workflow

1. Sync `main` and check out your assigned feature branch:
   ```bash
   git fetch origin
   git checkout <your-feature-branch>
   git rebase origin/main
   ```
2. Keep edits scoped to your `CODEOWNERS` paths whenever possible; coordinate interface changes in PRs.
3. Before pushing, verify linting and tests pass:
   ```bash
   uv run ruff check src tests scripts
   uv run pytest
   ```
4. Push to your feature branch and open a Pull Request into `main` referencing your GitHub issue (`Closes #<issue-number>`).

---

## Handoff Checkpoints (Milestones)

1. **Checkpoint 1 — Verified Foundation (End of Week 1):**
   - Minov freezes `datasets.py` (`>= 500` eval negatives, held-out controls) and passes the `SmolLM-135M` `>= 0.90` ASR smoke gate.
   - Chris verifies gradient-checkpointing hook safety; Kochuvareed lands bootstrap CIs in `metrics.py`.
2. **Checkpoint 2 — Real-Model Experiments (End of Week 2–3):**
   - Minov delivers verified `Gemma-2-2B` and `Llama-3.2-1B` LoRA backdoors.
   - Chris fits all monitors and runs the Gemma Scope SAE + pooling ablations; Kochuvareed runs the adaptive `lambda` Pareto sweeps.
3. **Checkpoint 3 — Final Hardening & Report (End of Week 4–5):**
   - Chris completes 4-round cumulative vs. non-cumulative hardening runs.
   - Kochuvareed compiles final real-model figures into `headline_repro.ipynb`, updates the presentation deck, and finalizes CI verification.
