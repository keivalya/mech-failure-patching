# src/mechpatch/instrumentation/schema.py

"""
- Never change schemas without versioning

---

## 🧪 Experimental Rules

### 1. No Silent Changes
- Every experimental change must be:
- Config-driven
- Logged
- Reproducible from a script

### 2. Causality First
Before claiming a neuron or direction is “responsible”:
- Show that intervening on it changes outcomes
- Prefer activation patching over correlation plots

### 3. Minimal Patches
- Start with k = 1–5 neurons/directions
- Escalate only if strictly necessary
- Large patches without justification will be rejected

---

## 📁 Where to Add Things

| Task | Directory |
|----|----|
| New simulator | `mechpatch/envs/` |
| New VLA model | `mechpatch/models/` |
| Instrumentation | `mechpatch/instrumentation/` |
| Causal analysis | `mechpatch/analysis/` |
| Patch logic | `mechpatch/patch/` |
| Evaluation | `mechpatch/eval/` |
| Entry scripts | `scripts/` |

Do **not** put experimental logic directly in notebooks unless explicitly requested.

---

## 🤖 Rules for AI Agents

If you are an AI agent modifying this repository:

1. **Do not refactor large sections** unless explicitly instructed
2. **Do not introduce training loops** unless the task requires it
3. **Do not change public interfaces** without updating documentation
4. **Always explain why a change is causal**, not just helpful
5. **Prefer adding new modules over modifying existing ones**

If unsure, create a **new file** and leave existing code untouched.

---

## 🧠 Expected Agent Tasks

Agents are encouraged to:
- Implement activation hooks
- Run controlled patching experiments
- Add visualization utilities
- Extend patch operators
- Write evaluation scripts
- Improve documentation and reproducibility

Agents should **not**:
- Optimize for benchmark scores alone
- Add black-box heuristics
- Remove interpretability hooks

---

## 🧪 Reproducibility Contract

Every result in this repository should be reproducible via:
```bash
python scripts/<experiment>.py --config configs/<config>.yaml
```
If your change breaks this, it must be fixed before merging.
"""