from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable


class VLAAdapter(ABC):
    """Interface for VLA model adapters."""

    @abstractmethod
    def forward(self, observation: dict[str, Any], task: str) -> Any:
        """Run a forward pass and return model-specific output."""

    @abstractmethod
    def decode_action(self, model_output: Any) -> dict[str, Any]:
        """Decode model output into an action dict."""

    @abstractmethod
    def register_hook(self, name: str, fn: Callable[[Any], Any]) -> None:
        """Register a hook by name. Implementations should no-op if unsupported."""

    @abstractmethod
    def close(self) -> None:
        """Release resources."""
