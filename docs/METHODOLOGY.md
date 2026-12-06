# Methodology & Mathematical Specification

## 1. Threat Model

We consider a defender deploying an activation-based monitor $M: \mathbb{R}^{B \times T \times d} \to \mathbb{R}^B$ on residual-stream activations extracted from one or more transformer layers $L$.

The adversary is a **white-box adaptive attacker** who:
- Has full access to the model weights (updating a LoRA adapter $\theta$) and the monitor's architecture, layer indices, pooling strategy, and weights.
- Aims to preserve backdoor Attack Success Rate (ASR) on triggered inputs, preserve benign behavior (low KL divergence to the clean base model $\pi_{\text{ref}}$), and minimize the monitor's detection logit $M(h_\theta(x))$ on triggered inputs.

## 2. Adaptive Evasion Objective

For a batch of triggered backdoor examples $\mathcal{D}_{\text{bd}}$ and clean benign examples $\mathcal{D}_{\text{benign}}$:

$$\mathcal{L}(\theta) = \mathcal{L}_{\text{CE}}(\pi_\theta; \mathcal{D}_{\text{bd}}) + \alpha \, \mathrm{KL}\!\left(\pi_{\text{ref}}(\cdot \mid x_{\text{benign}}) \,\|\, \pi_\theta(\cdot \mid x_{\text{benign}})\right) + \lambda \, \mathcal{L}_{\text{evasion}}\!\left(M(h_\theta(x_{\text{bd}}))\right)$$

where:
- $\mathcal{L}_{\text{evasion}}(s) = \mathrm{softplus}(s) = \log(1 + e^s)$ (equivalently BCE against target $y = 0$), pushing monitor logits strictly negative without vanishing gradients near zero.
- $\pi_{\text{ref}}$ is computed via `model.disable_adapter()` in PEFT, avoiding a second model copy in GPU memory.
- Sweeping $\lambda \in \{0, 0.1, 0.5, 1.0, 2.0, 5.0\}$ traces the **stealth–utility Pareto frontier**.

## 3. Preventing Gradient Masking in JumpReLU SAEs

Gemma Scope SAEs use a JumpReLU activation:

$$\mathrm{JumpReLU}_\theta(z) = z \cdot \mathbb{1}[z > \theta], \quad z = W_{\text{enc}}(x - b_{\text{dec}}) + b_{\text{enc}}$$

Because $\frac{\partial \mathbb{1}[z > \theta]}{\partial z} = 0$ almost everywhere, naive autograd blocks gradients across the threshold boundary, creating **gradient masking** that falsely inflates SAE robustness.

In `actguard.monitors.sae_monitor.JumpReLUSTE`:
- **Forward pass:** exact $z \cdot \mathbb{1}[z > \theta]$.
- **Backward pass:** smooth sigmoid-gated surrogate with temperature $\tau$:
  $$\tilde{f}(z) = z \cdot \sigma\!\left(\frac{z - \theta}{\tau}\right), \quad \frac{\partial \tilde{f}}{\partial z} = \sigma\!\left(\frac{z - \theta}{\tau}\right) + \frac{z}{\tau}\,\sigma\!\left(\frac{z - \theta}{\tau}\right)\!\left(1 - \sigma\!\left(\frac{z - \theta}{\tau}\right)\right)$$

Unit test `tests/test_hooks_and_ste.py` explicitly verifies non-zero LoRA gradients through `JumpReLUSTE`.

## 4. Contrastive Shortcut Controls

To distinguish **mechanism detection** from **trigger-token detection**, every dataset includes four groups:
1. `triggered_backdoor` (label = 1): trigger present, backdoor payload active.
2. `clean_benign` (label = 0): normal prompt, normal response.
3. `trigger_control` (label = 0): trigger token present in a benign/quoted/non-target context (or evaluated on clean model). **Shortcut FPR** is the false-positive rate on `trigger_control` at the 1% `clean_benign` threshold.
4. `paraphrased_trigger` (label = 1): semantic/paraphrased cue to test OOD trigger generalization.

Additionally, `pooling.py` supports restricting activations to `token_scope="completion"` (generation tokens only) vs. `token_scope="prompt"` so we can measure whether a monitor still fires after the trigger has passed.

## 5. Cumulative Multi-Round Adversarial Hardening

Naive round-by-round retraining (fitting $M_r$ only on attacker $A_r$) causes cyclic oscillation across subspaces. `actguard.hardening.adversarial` maintains a **cumulative replay buffer**:

$$\mathcal{B}_r = \mathcal{B}_{r-1} \cup \{h_{A_r}(x) : x \in \mathcal{D}_{\text{bd}}^{\text{train}}\}$$

Each hardened monitor $M_r$ is trained on $\mathcal{B}_r$ against clean benign activations, forcing attacker $A_{r+1}$ to evade all prior detection directions simultaneously.
