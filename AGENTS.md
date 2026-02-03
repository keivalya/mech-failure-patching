# AGENTS.md — Guidelines for AI Agents and Contributors

This repository is designed to be **AI-agent-friendly**.

Whether you are a human contributor or an autonomous coding agent, please follow the rules below to ensure safety, reproducibility, and research integrity.

---

## 🎯 Design Philosophy

This codebase follows three core principles:

1. **Mechanistic clarity**
   - Every intervention must correspond to a clear internal computation.
2. **Causal correctness**
   - Changes should be backed by causal evidence, not correlations.
3. **Minimal intervention**
   - Prefer sparse, local patches over global or heavy-handed changes.

---

## 🧠 What This Repo Is (and Is Not)

### ✅ This Repo Is
- A **research framework** for mechanistic failure analysis
- A place to implement **causal interpretability experiments**
- A testbed for **inference-time safety patching**

### ❌ This Repo Is Not
- A generic robotics benchmark repo
- A training-heavy reinforcement learning codebase
- A place for ad-hoc heuristics without causal justification

---

## 🧩 Core Abstractions (Do Not Break)

### Environment Adapter (`EnvAdapter`)
- Responsible only for simulation interaction
- Must not contain model-specific logic

### Model Adapter (`VLAAdapter`)
- Wraps a VLA policy for inference and instrumentation
- Must expose:
  - forward pass
  - action decoding
  - hook registration

### Patch Policy (`PatchPolicy`)
- Wraps a base policy
- Applies **conditional, minimal** interventions
- Must be switchable on/off via config

### Activation Store
- All logged activations must follow the schema in:
