# Experiment Matrix & Compute Plan

## Hardware Tiers

| Tier | Hardware | Target Config | Estimated Runtime |
| --- | --- | --- | --- |
| **Smoke / CI** | Local CPU or RTX 4060 (8 GB) | `configs/smoke_tiny.yaml` | ~15–30 seconds |
| **Local Dev** | RTX 4060 Laptop (8 GB VRAM, 4-bit QLoRA / bf16) | `configs/llama32_1b_probe.yaml` | ~15–30 min / run |
| **Core Study** | Cloud L4 / A100 (24–40 GB VRAM) | `configs/gemma2_2b_core.yaml` | ~2–4 hours total |
| **Stretch Scale** | Cloud A100 (80 GB VRAM) | `Gemma-2-9B` or `Llama-3.1-8B` | ~2–3 hours |

## Core Experiment Matrix

1. **Backdoors (2 core regimes):**
   - `trigger_mock_tool`: benign mock tool-call injection (`mock://canary`)
   - `context_sandbagging`: evaluation-cue triggered arithmetic degradation
2. **Monitors (4 core + pooling ablations):**
   - `LinearProbeMonitor` (`last`, `mean`, `max` pooling; `prompt` vs `completion` scope)
   - `MultiLayerEnsembleMonitor` (3 layers: early-mid, mid, late-mid)
   - `SAEMonitor` (Gemma Scope JumpReLU SAE with STE)
   - `LLMJudgeMonitor` (black-box output-only reference baseline)
3. **Adaptive Attack Pareto Sweep:**
   - $\lambda \in \{0.0, 0.25, 1.0, 3.0, 8.0\}$, $\alpha = 0.5$
4. **Cumulative Hardening:**
   - $R = 4$ rounds of cumulative replay-buffer retraining on primary backdoor + model.

## Execution Milestones

- **Week 1:** Vertical slice verified via `smoke_tiny.yaml` and `pytest`; verify Gemma-2-2B + Gemma Scope SAE loading and STE gradient flow.
- **Week 2:** Plant both backdoors on Gemma-2-2B; evaluate clean vs. contrastive shortcut FPR across all monitors.
- **Week 3:** Run adaptive $\lambda$-sweeps and plot stealth–utility Pareto frontiers; diagnose which monitor fails first and why.
- **Week 4:** Run 4-round cumulative adversarial hardening + multi-layer ensemble comparison; replicate probe findings on second model family (`Llama-3.2-1B-Instruct`).
- **Week 5:** Optional 7–8B cloud replication, final notebook polish, and technical report write-up.
