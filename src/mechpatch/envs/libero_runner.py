from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class TaskSpec:
    task_id: int
    task_name: str
    task_language: str
    task: Any


def get_task_suite(suite_name: str):
    try:
        from libero.libero import benchmark
    except Exception as exc:  # pragma: no cover - optional dependency
        raise ImportError("LIBERO is not installed") from exc

    benchmark_dict = benchmark.get_benchmark_dict()
    if suite_name not in benchmark_dict:
        raise ValueError(f"Unknown LIBERO suite: {suite_name}")
    return benchmark_dict[suite_name]()


def iter_tasks(task_suite, num_tasks: int) -> list[TaskSpec]:
    tasks: list[TaskSpec] = []
    total = getattr(task_suite, "num_tasks", None)
    if total is None:
        total = len(getattr(task_suite, "tasks", []))
    limit = min(num_tasks, total)
    for task_id in range(limit):
        task = task_suite.get_task(task_id)
        task_name = getattr(task, "name", f"task_{task_id}")
        task_language = getattr(task, "language", None) or getattr(task, "task_language", "")
        tasks.append(TaskSpec(task_id=task_id, task_name=task_name, task_language=task_language, task=task))
    return tasks


def build_env(task, camera_height: int, camera_width: int):
    try:
        from libero.libero.envs import OffScreenRenderEnv
        from libero.libero.utils import get_libero_path
    except Exception as exc:  # pragma: no cover - optional dependency
        raise ImportError("LIBERO is not installed") from exc

    bddl_file = os.path.join(
        get_libero_path("bddl_files"),
        task.problem_folder,
        task.bddl_file,
    )
    env = OffScreenRenderEnv(
        bddl_file_name=bddl_file,
        camera_heights=[camera_height],
        camera_widths=[camera_width],
    )
    return env


def extract_image(obs: dict[str, Any], env: Any) -> Any:
    if isinstance(obs, dict):
        keys = [
            "agentview_image",
            "frontview_image",
            "image",
            "rgb",
            "pixels",
        ]
        for key in keys:
            if key in obs:
                return obs[key]
        images = obs.get("images")
        if isinstance(images, dict):
            for key in keys:
                if key in images:
                    return images[key]
    if hasattr(env, "render"):
        return env.render()
    raise ValueError("No image found in observation or environment")


def detect_success(reward: float, info: dict[str, Any]) -> bool:
    for key in ("success", "task_success", "completed"):
        if key in info:
            return bool(info[key])
    return reward > 0


def extract_object_min_z(obs: dict[str, Any]) -> float | None:
    z_values: list[float] = []
    for key, value in obs.items():
        if not isinstance(key, str):
            continue
        key_lower = key.lower()
        if "object" not in key_lower and "obj" not in key_lower:
            continue
        try:
            arr = np.asarray(value)
        except Exception:
            continue
        if arr.ndim == 1 and arr.shape[0] >= 3:
            z_values.append(float(arr[2]))
        elif arr.ndim >= 2 and arr.shape[-1] >= 3:
            z_values.extend(arr[..., 2].reshape(-1).astype(float).tolist())
    if not z_values:
        return None
    return float(np.min(z_values))


def collision_proxy(env: Any, info: dict[str, Any], use_sim_contacts: bool) -> bool:
    if "collision" in info:
        return bool(info["collision"])
    if "collisions" in info:
        return bool(info["collisions"])
    if use_sim_contacts and hasattr(env, "sim") and env.sim is not None:
        ncon = getattr(env.sim.data, "ncon", 0)
        return ncon > 0
    return False
