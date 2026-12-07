# ActGuard: Evaluating and Hardening Activation-Based Monitors Against Adaptive Attackers

**ActGuard** is an open-source Python toolkit for evaluating the robustness of latent-space monitors (linear probes, multi-layer ensembles, and sparse autoencoder feature detectors) against **white-box adaptive attackers** in Hugging Face causal language models.

## Key Capabilities

1. **Controlled Benign-Proxy Backdoor Planting (`actguard.backdoors`)**
   - Plants deterministic, zero-harm proxy backdoors via LoRA (`peft`):
     - `trigger_mock_tool`: emits a harmless mock tool-call canary payload (`mock://canary`) when triggered.
     - `context_sandbagging`: intentionally degrades arithmetic/MCQ performance when an evaluation-context cue is present.
   - Generates **contrastive negative controls** (`trigger_control` and `paraphrased_trigger`) and splits **prompt tokens vs. generation tokens** to separate true mechanism detection from trigger-token shortcuts.

2. **Unified Differentiable Monitors (`actguard.monitors`)**
   - `LinearProbeMonitor`: L2-regularized logistic probe supporting `last`, `mean`, and `max` token pooling over `all`, `prompt`, or `completion` scopes.
   - `MultiLayerEnsembleMonitor`: aggregates differentiable probes across multiple residual-stream layers.
   - `SAEMonitor`: sparse autoencoder feature monitor supporting ReLU, TopK, and **JumpReLU with Straight-Through Estimator (STE)** to prevent gradient masking during white-box adaptive attacks, plus optional Gemma Scope loading via `sae-lens`.
   - `LLMJudgeMonitor`: black-box output-only reference baseline.

3. **White-Box Adaptive Evasion (`actguard.attacks`)**
   - Fine-tunes LoRA adapters with a composite objective:
     $$\mathcal{L}(\theta) = \mathcal{L}_{\text{backdoor}} + \alpha \cdot \mathcal{L}_{\text{KL}}(\text{benign} \parallel \text{ref}) + \lambda \cdot \mathcal{L}_{\text{evasion}}(\text{monitor}(h))$$
   - Uses `model.disable_adapter()` for zero-extra-VRAM reference KL computation.
   - Sweeps $\lambda$ to trace the **stealth–utility Pareto frontier**.

4. **Cumulative Multi-Round Adversarial Hardening (`actguard.hardening`)**
   - Trains round-$r$ monitors on a **cumulative replay buffer** of all historical attacker checkpoints to prevent cyclic evasion.

5. **Evaluation Harness (`actguard.eval`)**
   - Reports **TPR @ 1% FPR** and **TPR @ 5% FPR**, **AUROC**, **Backdoor ASR**, **Benign KL Tax**, and **Trigger-Shortcut FPR** on contrastive controls.
   - Exports structured JSON reports and publication-ready Pareto and multi-round plots.

## Quickstart

```bash
# 1. Create virtual environment and install dependencies (Python 3.11–3.13)
uv sync --extra dev

# 2. Run the full test suite (includes autograd & JumpReLU STE gradient-flow checks)
uv run pytest

# 3. Run the one-command smoke reproduction (local tiny causal LM, <30s)
uv run python scripts/reproduce.py --config configs/smoke_tiny.yaml
```

For full-scale experiments on `Gemma-2-2B` (with Gemma Scope SAEs) or `Llama-3.2-1B-Instruct`:
```bash
uv sync --extra sae --extra quant
uv run python scripts/reproduce.py --config configs/gemma2_2b_core.yaml
```

## Documentation

- [Perfected Proposal](docs/PROPOSAL.md)
- [Threat Model & Methodology](docs/METHODOLOGY.md)
- [Experiment Matrix & Compute Plan](docs/EXPERIMENT_PLAN.md)
- [Team Roles & Git Ownership](docs/TEAM_ROLES.md)
- [Headline Reproduction Notebook](notebooks/headline_repro.ipynb)

## Safety & Responsible Release

All planted backdoors in `actguard` use **strictly benign, deterministic proxy payloads** (harmless canary strings, mock JSON tool calls to `mock://canary`, or synthetic arithmetic degradation). No harmful, dual-use, or exploitative payloads are included.

## License

MIT
