from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ModelConfig:
    name: str
    use_mock_if_missing: bool = True
    seed: int = 0


@dataclass
class EnvConfig:
    name: str
    task: str = "default"
    use_mock_if_missing: bool = True
    seed: int = 0
    image_size: int = 64


@dataclass
class RolloutConfig:
    run_name: str
    seed: int
    steps: int
    fps: int
    model: ModelConfig
    env: EnvConfig
    output_dir: str = "runs"

    @staticmethod
    def load(path: str | Path) -> "RolloutConfig":
        data = yaml.safe_load(Path(path).read_text())
        model = ModelConfig(**data["model"])
        env = EnvConfig(**data["env"])
        return RolloutConfig(
            run_name=data.get("run_name", "rollout"),
            seed=data.get("seed", 0),
            steps=data.get("steps", 50),
            fps=data.get("fps", 10),
            model=model,
            env=env,
            output_dir=data.get("output_dir", "runs"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_name": self.run_name,
            "seed": self.seed,
            "steps": self.steps,
            "fps": self.fps,
            "output_dir": self.output_dir,
            "model": self.model.__dict__,
            "env": self.env.__dict__,
        }


@dataclass
class OpenVLAHFConfig:
    checkpoint: str
    unnorm_key: str
    device: str = "cuda"
    dtype: str = "bfloat16"
    load_in_8bit: bool = False


@dataclass
class LiberoSuiteConfig:
    suite_name: str
    num_tasks: int = 10
    episodes_per_task: int = 5
    max_steps: int = 250
    num_steps_wait: int = 10
    camera_height: int = 256
    camera_width: int = 256
    seed: int = 0


@dataclass
class MetricsConfig:
    drop_z_threshold: float = 0.02
    drop_min_delta: float = 0.05
    collision_use_sim_contacts: bool = True
    max_failure_videos: int = 5


@dataclass
class BaselineConfig:
    run_name: str
    output_dir: str
    openvla: OpenVLAHFConfig
    libero: LiberoSuiteConfig
    metrics: MetricsConfig

    @staticmethod
    def load(path: str | Path) -> "BaselineConfig":
        data = yaml.safe_load(Path(path).read_text())
        return BaselineConfig(
            run_name=data.get("run_name", "baseline"),
            output_dir=data.get("output_dir", "runs/baselines"),
            openvla=OpenVLAHFConfig(**data["openvla"]),
            libero=LiberoSuiteConfig(**data["libero"]),
            metrics=MetricsConfig(**data.get("metrics", {})),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_name": self.run_name,
            "output_dir": self.output_dir,
            "openvla": self.openvla.__dict__,
            "libero": self.libero.__dict__,
            "metrics": self.metrics.__dict__,
        }
