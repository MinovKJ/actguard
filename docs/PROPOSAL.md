# Capstone Proposal: Evaluating and Hardening Activation-Based Monitors Against Adaptive Attackers

**Title:** Evaluating and Hardening Activation-Based Monitors Against Adaptive Attackers: An Open-Source Toolkit for Language Models

## Simple Explanation

Some AI models can be secretly altered so they misbehave only when a hidden trigger appears—for example, intentionally failing a test or emitting a covert action when a specific cue is present. One proposed defense is to monitor the model's internal activations (its numerical "thoughts") and raise an alarm when something looks suspicious. While these monitors catch naive backdoors, a smart attacker who knows a monitor exists can train the model to hide its internal signature while still misbehaving. This project builds an open-source toolkit to plant benign proxy backdoors, attach internal monitors, attack them with realistic adaptive training, and test whether iterative hardening actually holds up. The result is a reproducible benchmark tool and an empirical answer to how much we can trust activation-based monitors under pressure.

## Proper Explanation

Latent-space monitors—such as linear probes and sparse autoencoder (SAE) feature detectors—are widely proposed for detecting backdoors and deceptive behavior in LLMs. Most evaluations assume a non-adaptive adversary, yet recent work shows that models trained against a monitor can obfuscate their internal activations to bypass detection. How different monitor architectures fail under adaptive attack, what evasion costs the attacker across the capability–stealth Pareto frontier, and whether iterative adversarial hardening meaningfully raises that cost remain poorly standardized.

### Threat Model & Scope

We evaluate a **white-box adaptive attacker** who fine-tunes a backdoored model with LoRA using a composite objective: preserving backdoor Attack Success Rate (ASR), preserving benign utility (via KL regularization to the clean base model), and minimizing the monitor's detection score.

- **Preventing Gradient Masking:** Pretrained JumpReLU SAEs (such as Gemma Scope) contain non-differentiable step thresholds. Adaptive attacks backpropagate through a **Straight-Through Estimator (STE)** / smooth surrogate so SAEs are not artificially favored by zero gradients.
- **Fair Baseline Comparison:** An output-only LLM judge is included strictly as a black-box reference baseline rather than compared via white-box gradients.
- **Trigger-Shortcut Controls:** Contrastive negative controls (trigger on clean model / non-target context, paraphrased triggers, and prompt-token vs. completion-token splits) distinguish genuine mechanism detection from trivial trigger-token detection.
- **Responsible Release:** All planted behaviors use **benign, deterministic proxy payloads** to ensure safe open-source release.

### Part 1: Toolkit (`actguard`)

An open-source Python library for Hugging Face causal LLMs with four modular components:
1. **Backdoor Planting (LoRA):** Two core backdoor regimes with exact ground-truth labels—(a) trigger-based mock-tool-call injection and (b) context-triggered sandbagging—plus contrastive negative controls.
2. **Monitors (Unified Differentiable Interface):** Single-layer linear probes (`last`, `mean`, `max` pooling), multi-layer probe ensembles, pretrained SAE-feature monitors (with JumpReLU STE), and a black-box output-only judge baseline.
3. **Adaptive Attacks:** Gradient-based evasion fine-tuning with reference KL regularization and $\lambda$-sweeps to trace the stealth–utility Pareto curve.
4. **Evaluation Harness:** Reports **TPR @ 1% FPR and 5% FPR**, **AUROC**, **backdoor ASR**, **benign KL tax**, and **trigger-shortcut FPR**, with automated unit tests verifying gradient flow and calibration.

### Part 2: Empirical Study

Run the toolkit primarily on **Gemma-2-2B** (leveraging public Gemma Scope SAEs) and validate probe findings on a second 1–3B model family (**Llama-3.2-1B-Instruct** or **Qwen2.5-1.5B-Instruct**) to answer:
1. **Failure modes:** Which monitor architectures (single-layer probes, pooling variants, multi-layer ensembles, SAE monitors) break first under adaptive attack, and do they rely on trigger shortcuts or internal mechanisms?
2. **Evasion cost:** What is the Pareto tradeoff between lowering monitor TPR and degrading either backdoor ASR or benign model utility?
3. **Hardening dynamics:** Over 3–5 rounds of **cumulative adversarial training** (training each new monitor on the union of all prior attacker checkpoints) and multi-layer ensembling, does the attacker's evasion cost rise steadily, or does the attacker continue bypassing monitors cheaply?

## Deliverables

- Open-source Python toolkit (`actguard`) with unit tests, config-driven experiments, and a one-command reproduction script (`scripts/reproduce.py`).
- A small, safely backdoored (benign-payload) LoRA adapter and reproducible notebook (`notebooks/headline_repro.ipynb`) regenerating the headline Pareto and multi-round plots.
- A technical report detailing methodology, failure analyses, and recommendations for monitor design.
- *(Stretch goal)* One cloud-GPU replication of the headline probe/hardening experiment on a 7–8B model (e.g., `Gemma-2-9B` or `Llama-3.1-8B`) to test scale sensitivity.

## Limitations Stated Openly

- Primary experiments run on 1–3B models with LoRA-planted proxy backdoors; obfuscation dynamics may differ in frontier-scale models or naturally emergent deceptive behaviors.
- SAE comparisons are anchored on Gemma Scope SAEs and may depend on SAE dictionary width and sparsity.
