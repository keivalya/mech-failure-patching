from __future__ import annotations

from pathlib import Path

from mechpatch.config import RolloutConfig
from mechpatch.run.rollout import run_rollout


def test_rollout_creates_artifacts(tmp_path: Path) -> None:
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        """
run_name: test_run
seed: 1
steps: 3
fps: 5
output_dir: {out}
model:
  name: openvla
  seed: 1
  use_mock_if_missing: true
env:
  name: libero
  task: test_task
  seed: 1
  image_size: 32
  use_mock_if_missing: true
""".format(out=tmp_path.as_posix())
    )
    run_dir = run_rollout(cfg_path)
    assert (run_dir / "rollout.mp4").exists()
    assert (run_dir / "trajectory.json").exists()
    assert (run_dir / "config.json").exists()


def test_config_round_trip(tmp_path: Path) -> None:
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        """
run_name: test_run
seed: 2
steps: 1
fps: 5
model:
  name: openvla
  seed: 2
env:
  name: libero
  seed: 2
"""
    )
    cfg = RolloutConfig.load(cfg_path)
    assert cfg.model.name == "openvla"
    assert cfg.env.name == "libero"
