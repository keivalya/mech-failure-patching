from __future__ import annotations

from typing import Any, Callable

import numpy as np

from mechpatch.models.base import VLAAdapter


class MockOpenVLA(VLAAdapter):
    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)
        self._hooks: dict[str, Callable[[Any], Any]] = {}

    def forward(self, observation: dict[str, Any], task: str) -> Any:
        output = {
            "delta": self.rng.uniform(-1.0, 1.0, size=(2,)).tolist(),
            "task": task,
        }
        for hook in self._hooks.values():
            output = hook(output)
        return output

    def decode_action(self, model_output: Any) -> dict[str, Any]:
        return model_output

    def register_hook(self, name: str, fn: Callable[[Any], Any]) -> None:
        self._hooks[name] = fn

    def close(self) -> None:
        self._hooks.clear()


class OpenVLAAdapter(VLAAdapter):
    """OpenVLA adapter with a mock fallback."""

    def __init__(self, seed: int = 0, use_mock_if_missing: bool = True) -> None:
        self._model: VLAAdapter | None = None
        try:
            import openvla  # type: ignore  # noqa: F401
            raise ImportError("OpenVLA not wired in this minimal adapter")
        except Exception:
            if not use_mock_if_missing:
                raise
            self._model = MockOpenVLA(seed=seed)

    def forward(self, observation: dict[str, Any], task: str) -> Any:
        return self._model.forward(observation, task)

    def decode_action(self, model_output: Any) -> dict[str, Any]:
        return self._model.decode_action(model_output)

    def register_hook(self, name: str, fn: Callable[[Any], Any]) -> None:
        self._model.register_hook(name, fn)

    def close(self) -> None:
        if self._model:
            self._model.close()
