# Causal Failure Analysis and Mechanistic Safety Patching

**A mechanistic interpretability framework for identifying, explaining, and patching failure modes inside Vision-Language-Action (VLA) models — without training external supervisors.**

---

## 📌 Overview

Vision-Language-Action (VLA) models have emerged as powerful generalist robot policies, capable of mapping visual observations and natural language instructions directly to actions. Despite impressive performance on benchmark tasks, these models remain **brittle and opaque**: when they fail, they often do so unpredictably, with no built-in recovery or safety mechanisms.

This project introduces a **mechanistic, inside-the-policy safety framework** that:

1. **Causally localizes failure mechanisms** inside a VLA model
2. **Identifies sparse internal features (neurons / directions)** responsible for unsafe behavior
3. **Applies lightweight, interpretable patches at inference time**
4. **Reduces failure rates without retraining or external supervisors**

We refer to this approach as **mechanistic safety patching** — analogous to performing targeted “neurosurgery” on a robot policy rather than bolting on an opaque safety module.

---

## 🎯 Research Goals and Objectives

### Primary Research Goal

> **Understand *why* Vision-Language-Action models fail at the mechanistic level, and intervene *inside the model* to prevent those failures while preserving task competence.**

### Concrete Objectives

- Build a **causal failure analysis pipeline** for VLA policies in simulation
- Identify **internal activations that are causally responsible** for specific failure modes
- Design **sparse, gated safety patches** that intervene on those activations at runtime
- Evaluate trade-offs between **safety, performance, and intervention frequency**
- Release a **reproducible, extensible codebase** for mechanistic safety research in robotics

---

## 🧠 Current State of the Field

### Vision-Language-Action Models

VLA models (e.g., OpenVLA, π0, VIMA) represent a shift toward **end-to-end embodied intelligence**, unifying perception, language understanding, and control in a single neural policy. They are typically trained via imitation learning on large datasets of *successful* demonstrations.

**Strengths**
- Strong zero-shot generalization
- Simple deployment (single forward pass)
- No hand-engineered pipelines

**Weaknesses**
- Lack explicit failure recovery mechanisms
- Fail unpredictably under distribution shift
- Offer limited interpretability into decision-making

---

### Existing Safety and Reliability Approaches

| Approach | Key Idea | Limitations |
|--------|---------|-------------|
| Classical robotics safety | Rule-based fail-safes | Not compatible with end-to-end VLAs |
| Dataset augmentation | Train on failures | Expensive, incomplete, non-causal |
| Supervisor models (e.g., FPC-style) | External policy predicts/overrides failures | Extra model, extra training, opaque, outside the policy |
| Test-time steering | Modify internal activations to change behavior | Not designed for failure localization or safety guarantees |

---

## 🚨 Limitations and Gaps We Address

### Key Gaps in Existing Work

1. **No mechanistic explanation of failure**
   - Current methods detect failures but do not explain *which internal computations cause them*.

2. **Safety lives outside the policy**
   - External supervisors override actions but do not modify the policy’s internal reasoning.

3. **No causal guarantees**
   - Many interventions are correlational (heuristics, thresholds) rather than causally validated.

4. **High overhead**
   - Training additional large models increases complexity and compute cost.

---

## 💡 Our Core Contribution

This project proposes a **mechanistic alternative**:

> Instead of training another model to watch the policy,  
> **we open the policy itself and patch the computation that causes failure.**

### What Makes This Novel

- **Causal tracing** of failure inside transformer-based VLA policies
- **Neuron- and direction-level localization**, not just layer-level attribution
- **Sparse, interpretable safety patches** applied only when needed
- **No retraining, no extra supervisor models**
- A general **framework**, not a single-task hack

---

## 🧪 Methodology (High-Level)

1. **Failure Induction**
   - Create controlled simulation scenarios where failures occur reliably

2. **Activation Instrumentation**
   - Log internal activations aligned to failure events

3. **Causal Localization**
   - Use activation patching and ablations to identify responsible layers, neurons, or directions

4. **Patch Construction**
   - Design minimal interventions (clamp, subtract, steer) on hazard features

5. **Gated Deployment**
   - Apply patches conditionally using simple probes or thresholds

6. **Evaluation**
   - Measure safety improvement vs. nominal performance degradation

---

## 🧰 Supported Stack (Initial)

- **Models**: OpenVLA (primary), extensible to π0, VIMA
- **Simulators**: LIBERO, RoboSuite
- **Framework**: PyTorch
- **Interpretability**: activation patching, causal tracing, probing

---

## 📊 Expected Outcomes

- Reduced collision / drop / instability failures
- Minimal impact on normal task success
- Interpretable safety mechanisms with causal evidence
- A reusable framework for future safety research in VLAs

---

## 📂 Repository Structure

This repository is organized to support **research iteration, reproducibility, and AI-agent collaboration**.

See `AGENTS.md` for detailed contributor and agent guidelines.

---

## ▶️ Quickstart (Rollout)

Install dependencies:

```bash
python -m pip install -e .[dev]
```

Run a rollout:

```bash
python -m mechpatch.run.rollout --config configs/rollout/openvla_libero.yaml
```

Artifacts are written to `runs/<run_name>_<timestamp>/` with:
- `rollout.mp4`
- `trajectory.json`
- `config.json`

---

## 🧪 OpenVLA + LIBERO Baseline

This repo includes a baseline harness that runs OpenVLA on LIBERO and reports:
success, collision proxy, object drop proxy, and time-to-completion.

### Install (recommended following OpenVLA + LIBERO docs)

```bash
python -m pip install -e .[openvla,libero]
```

### Run baseline

```bash
python -m mechpatch.run.baseline --config configs/baseline/openvla_libero_spatial.yaml
```

Outputs:
- `runs/baselines/<run_name>_<timestamp>/report.json`
- `runs/baselines/<run_name>_<timestamp>/report.md`
- `runs/baselines/<run_name>_<timestamp>/failures/*.mp4`

Explorer HPC notes: `docs/hpc/explorer_baseline.md`

---

## 📜 Status

🚧 **Active research project**  
This repository will evolve as experiments progress. APIs and schemas are versioned and documented.

---

## 📬 Contact

Maintainer: *Keivalya Pandya*  
Research focus: Robotics, Vision-Language-Action models, Mechanistic Interpretability

---

## 📝 Citation

If you build on this work, please cite the forthcoming paper or link to this repository.
