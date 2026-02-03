from __future__ import annotations

from pathlib import Path

from mechpatch.config import BaselineConfig


def test_baseline_config_load(tmp_path: Path) -> None:
    cfg = tmp_path / "baseline.yaml"
    cfg.write_text(
        """
run_name: baseline
output_dir: runs/baselines
openvla:
  checkpoint: openvla/openvla-7b
  unnorm_key: libero_spatial
libero:
  suite_name: libero_spatial
metrics:
  drop_z_threshold: 0.02
"""
    )
    baseline = BaselineConfig.load(cfg)
    assert baseline.openvla.checkpoint == "openvla/openvla-7b"
    assert baseline.libero.suite_name == "libero_spatial"
