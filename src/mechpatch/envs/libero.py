from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from mechpatch.envs.base import EnvAdapter


@dataclass
class MockLiberoState:
    position: np.ndarray
    target: np.ndarray
    step: int = 0


class MockLiberoEnv(EnvAdapter):
    def __init__(self, seed: int, image_size: int = 64) -> None:
        self.rng = np.random.default_rng(seed)
        self.image_size = image_size
        self.state: MockLiberoState | None = None

    def reset(self, task: str) -> dict[str, Any]:
        position = self.rng.uniform(0.1, 0.9, size=(2,))
        target = self.rng.uniform(0.1, 0.9, size=(2,))
        self.state = MockLiberoState(position=position, target=target, step=0)
        return self._obs(task)

    def step(self, action: dict[str, Any]) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
        if self.state is None:
            raise RuntimeError("Environment not reset")
        delta = np.array(action.get("delta", [0.0, 0.0]), dtype=float)
        self.state.position = np.clip(self.state.position + 0.1 * delta, 0.0, 1.0)
        self.state.step += 1
        dist = float(np.linalg.norm(self.state.position - self.state.target))
        reward = 1.0 - dist
        done = dist < 0.05
        info = {"distance": dist}
        return self._obs(action.get("task", "default")), reward, done, info

    def render(self) -> np.ndarray:
        if self.state is None:
            raise RuntimeError("Environment not reset")
        image = np.zeros((self.image_size, self.image_size, 3), dtype=np.uint8)
        pos = (self.state.position * (self.image_size - 1)).astype(int)
        tgt = (self.state.target * (self.image_size - 1)).astype(int)
        image[tgt[1], tgt[0]] = [255, 0, 0]
        image[pos[1], pos[0]] = [0, 255, 0]
        return image

    def close(self) -> None:
        self.state = None

    def _obs(self, task: str) -> dict[str, Any]:
        return {
            "task": task,
            "state": {
                "position": self.state.position.tolist() if self.state else None,
                "target": self.state.target.tolist() if self.state else None,
                "step": self.state.step if self.state else 0,
            },
        }


class LiberoAdapter(EnvAdapter):
    """LIBERO adapter with a mock fallback."""

    def __init__(self, seed: int, image_size: int = 64, use_mock_if_missing: bool = True) -> None:
        self._env: EnvAdapter | None = None
        try:
            import libero  # type: ignore  # noqa: F401
            raise ImportError("LIBERO not wired in this minimal adapter")
        except Exception:
            if not use_mock_if_missing:
                raise
            self._env = MockLiberoEnv(seed=seed, image_size=image_size)

    def reset(self, task: str) -> dict[str, Any]:
        return self._env.reset(task)

    def step(self, action: dict[str, Any]) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
        return self._env.step(action)

    def render(self) -> Any:
        return self._env.render()

    def close(self) -> None:
        if self._env:
            self._env.close()
