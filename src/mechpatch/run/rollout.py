from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from mechpatch.config import RolloutConfig
from mechpatch.utils.factory import build_env, build_model
from mechpatch.utils.logging import RunLogger


def run_rollout(config_path: str | Path) -> Path:
    config = RolloutConfig.load(config_path)
    np.random.seed(config.seed)

    env = build_env(config.env)
    model = build_model(config.model)
    logger = RunLogger(config, base_dir=config.output_dir)

    obs = env.reset(config.env.task)
    done = False
    for step_idx in range(config.steps):
        model_output = model.forward(obs, config.env.task)
        action = model.decode_action(model_output)
        action["task"] = config.env.task
        obs, reward, done, info = env.step(action)
        frame = env.render()
        logger.add_frame(frame)
        logger.add_step(
            {
                "step": step_idx,
                "action": action,
                "reward": reward,
                "done": done,
                "info": info,
            }
        )
        if done:
            break

    logger.finalize(fps=config.fps)
    env.close()
    model.close()
    return logger.run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a rollout")
    parser.add_argument("--config", required=True, help="Path to rollout config YAML")
    args = parser.parse_args()
    run_dir = run_rollout(args.config)
    print(f"Saved rollout to {run_dir}")


if __name__ == "__main__":
    main()
