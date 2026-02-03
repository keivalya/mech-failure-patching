# Explorer (Northeastern) Baseline Run

This repository includes a ready-to-submit SLURM script for the Explorer cluster.

## 1. Connect

Use SSH to connect to the login node:

```bash
ssh <username>@login.explorer.northeastern.edu
```

## 2. Submit the baseline job

From the repo root:

```bash
sbatch scripts/hpc/explorer_openvla_libero_spatial.sbatch
```

The script targets the `gpu` partition and requests a single H200 GPU.

## 3. Interactive debugging (optional)

If you need an interactive GPU session for debugging, request an interactive job first, then run the command manually.

```bash
srun --partition=gpu-interactive --gres=gpu:h200:1 --time=02:00:00 --pty bash
```

Then run:

```bash
python -m mechpatch.run.baseline --config configs/baseline/openvla_libero_spatial.yaml
```
