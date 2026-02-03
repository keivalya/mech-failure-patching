from __future__ import annotations

from mechpatch.config import EnvConfig, ModelConfig
from mechpatch.envs.libero import LiberoAdapter
from mechpatch.models.openvla import OpenVLAAdapter


def build_env(cfg: EnvConfig):
    name = cfg.name.lower()
    if name == "libero":
        return LiberoAdapter(
            seed=cfg.seed, image_size=cfg.image_size, use_mock_if_missing=cfg.use_mock_if_missing
        )
    raise ValueError(f"Unknown env: {cfg.name}")


def build_model(cfg: ModelConfig):
    name = cfg.name.lower()
    if name == "openvla":
        return OpenVLAAdapter(seed=cfg.seed, use_mock_if_missing=cfg.use_mock_if_missing)
    raise ValueError(f"Unknown model: {cfg.name}")
