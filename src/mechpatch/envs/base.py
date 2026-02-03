from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class EnvAdapter(ABC):
    """Interface for simulation environments."""

    @abstractmethod
    def reset(self, task: str) -> dict[str, Any]:
        """Reset environment and return initial observation."""

    @abstractmethod
    def step(self, action: dict[str, Any]) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
        """Apply action and return (obs, reward, done, info)."""

    @abstractmethod
    def render(self) -> Any:
        """Return an RGB image for logging."""

    @abstractmethod
    def close(self) -> None:
        """Release resources."""
