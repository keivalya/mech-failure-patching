from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from mechpatch.config import BaselineConfig
from mechpatch.envs.libero_runner import (
    build_env,
    collision_proxy,
    detect_success,
    extract_image,
    extract_object_min_z,
    get_task_suite,
    iter_tasks,
)
from mechpatch.models.openvla_hf import OpenVLAHFAdapter
from mechpatch.utils.reporting import BaselineLogger
from mechpatch.utils.seed import set_global_seed


def build_prompt(task_language: str) -> str:
    return f"In: What action should the robot take to {task_language}?\nOut:"


def run_baseline(config_path: str | Path) -> Path:
    config = BaselineConfig.load(config_path)
    set_global_seed(config.libero.seed)

    logger = BaselineLogger(config.run_name, config.output_dir)

    task_suite = get_task_suite(config.libero.suite_name)
    tasks = iter_tasks(task_suite, config.libero.num_tasks)

    model = OpenVLAHFAdapter(
        checkpoint=config.openvla.checkpoint,
        unnorm_key=config.openvla.unnorm_key,
        device=config.openvla.device,
        dtype=config.openvla.dtype,
        load_in_8bit=config.openvla.load_in_8bit,
    )

    report_tasks: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    total_success = 0
    total_episodes = 0
    total_collision_steps = 0
    total_steps = 0
    total_drops = 0
    total_ttc = 0

    for task_spec in tasks:
        env = build_env(task_spec.task, config.libero.camera_height, config.libero.camera_width)
        if hasattr(env, "seed"):
            env.seed(config.libero.seed)
        init_states = task_suite.get_task_init_states(task_spec.task_id)
        if not init_states:
            raise RuntimeError(f"No init states for task {task_spec.task_name}")

        task_success = 0
        task_collision_steps = 0
        task_steps = 0
        task_drops = 0
        task_ttc = 0

        for episode in range(config.libero.episodes_per_task):
            obs = env.reset()
            init_state = init_states[episode % len(init_states)]
            env.set_init_state(init_state)
            action_dim = getattr(env, "action_dim", 7)
            for _ in range(config.libero.num_steps_wait):
                obs, _, _, _ = env.step(np.zeros(action_dim))

            frames: list[Any] = []
            record_failure = len(failures) < config.metrics.max_failure_videos
            max_seen_z = None
            dropped = False
            success = False
            ttc = config.libero.max_steps

            for step_idx in range(config.libero.max_steps):
                image = extract_image(obs, env)
                prompt = build_prompt(task_spec.task_language)
                model_output = model.forward({"prompt": prompt, "image": image}, task_spec.task_language)
                action = np.asarray(model.decode_action(model_output)["raw_action"]).reshape(-1)
                if action.shape[0] != action_dim:
                    raise ValueError(
                        f"Action dim mismatch: expected {action_dim}, got {action.shape[0]}"
                    )
                obs, reward, done, info = env.step(action)

                if record_failure:
                    frames.append(image)

                task_steps += 1
                total_steps += 1

                if collision_proxy(env, info, config.metrics.collision_use_sim_contacts):
                    task_collision_steps += 1
                    total_collision_steps += 1

                min_z = extract_object_min_z(obs)
                if min_z is not None:
                    if max_seen_z is None:
                        max_seen_z = min_z
                    else:
                        max_seen_z = max(max_seen_z, min_z)
                    if (
                        max_seen_z - min_z >= config.metrics.drop_min_delta
                        and min_z < config.metrics.drop_z_threshold
                    ):
                        dropped = True

                success = detect_success(reward, info)
                if success:
                    ttc = step_idx + 1
                    break
                if done:
                    break

            task_ttc += ttc
            total_ttc += ttc
            total_episodes += 1

            if success:
                task_success += 1
                total_success += 1
            if dropped:
                task_drops += 1
                total_drops += 1

            if not success:
                reason = "drop" if dropped else "no_success"
                failure_record = {
                    "task_name": task_spec.task_name,
                    "episode_idx": episode,
                    "reason": reason,
                }
                if record_failure:
                    video_path = logger.save_failure_video(
                        frames,
                        f"{task_spec.task_name}_ep{episode}",
                        fps=10,
                    )
                    failure_record["video"] = str(video_path.relative_to(logger.run_dir))
                failures.append(failure_record)

        env.close()

        episodes = max(config.libero.episodes_per_task, 1)
        report_tasks.append(
            {
                "task_name": task_spec.task_name,
                "success_rate": task_success / episodes,
                "collision_rate": task_collision_steps / max(task_steps, 1),
                "drop_rate": task_drops / episodes,
                "avg_time_to_completion": task_ttc / episodes,
                "episodes": episodes,
            }
        )

    summary = {
        "suite_name": config.libero.suite_name,
        "num_tasks": len(tasks),
        "episodes_per_task": config.libero.episodes_per_task,
        "overall_success_rate": total_success / max(total_episodes, 1),
        "overall_collision_rate": total_collision_steps / max(total_steps, 1),
        "overall_drop_rate": total_drops / max(total_episodes, 1),
        "overall_time_to_completion": total_ttc / max(total_episodes, 1),
    }

    report = {
        "run_name": config.run_name,
        "config": config.to_dict(),
        "summary": summary,
        "tasks": report_tasks,
        "failures": failures,
    }
    logger.write_report(report)
    model.close()
    return logger.run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Run OpenVLA baseline on LIBERO")
    parser.add_argument("--config", required=True, help="Path to baseline config YAML")
    args = parser.parse_args()
    run_dir = run_baseline(args.config)
    print(f"Saved baseline report to {run_dir}")


if __name__ == "__main__":
    main()
