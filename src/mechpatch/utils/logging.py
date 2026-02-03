from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import imageio.v2 as imageio

from mechpatch.config import RolloutConfig


class RunLogger:
    def __init__(self, config: RolloutConfig, base_dir: str = "runs") -> None:
        timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        self.run_dir = Path(base_dir) / f"{config.run_name}_{timestamp}"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.video_path = self.run_dir / "rollout.mp4"
        self.traj_path = self.run_dir / "trajectory.json"
        self.config_path = self.run_dir / "config.json"
        self._frames: list[Any] = []
        self._trajectory: list[dict[str, Any]] = []
        self.config = config

        self.config_path.write_text(json.dumps(config.to_dict(), indent=2))

    def add_frame(self, frame: Any) -> None:
        self._frames.append(frame)

    def add_step(self, step: dict[str, Any]) -> None:
        self._trajectory.append(step)

    def finalize(self, fps: int) -> None:
        if self._frames:
            imageio.mimsave(self.video_path, self._frames, fps=fps)
        payload = {
            "config": self.config.to_dict(),
            "trajectory": self._trajectory,
        }
        self.traj_path.write_text(json.dumps(payload, indent=2))
