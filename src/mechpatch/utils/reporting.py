from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import imageio.v2 as imageio


class BaselineLogger:
    def __init__(self, run_name: str, output_dir: str) -> None:
        timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        self.run_dir = Path(output_dir) / f"{run_name}_{timestamp}"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.report_path = self.run_dir / "report.json"
        self.report_md_path = self.run_dir / "report.md"
        self.failures_dir = self.run_dir / "failures"
        self.failures_dir.mkdir(parents=True, exist_ok=True)

    def save_failure_video(self, frames: list[Any], name: str, fps: int = 10) -> Path:
        path = self.failures_dir / f"{name}.mp4"
        if frames:
            imageio.mimsave(path, frames, fps=fps)
        return path

    def write_report(self, report: dict[str, Any]) -> None:
        self.report_path.write_text(json.dumps(report, indent=2))
        self.report_md_path.write_text(self._render_markdown(report))

    def _render_markdown(self, report: dict[str, Any]) -> str:
        lines: list[str] = []
        lines.append(f"# Baseline Report: {report['run_name']}")
        lines.append("")
        lines.append("## Summary")
        lines.append("")
        summary = report["summary"]
        lines.append(f"- Suite: `{summary['suite_name']}`")
        lines.append(f"- Tasks: {summary['num_tasks']}")
        lines.append(f"- Episodes per task: {summary['episodes_per_task']}")
        lines.append(f"- Overall success rate: {summary['overall_success_rate']:.3f}")
        lines.append(f"- Overall collision rate: {summary['overall_collision_rate']:.3f}")
        lines.append(f"- Overall drop rate: {summary['overall_drop_rate']:.3f}")
        lines.append(f"- Avg time-to-completion: {summary['overall_time_to_completion']:.1f} steps")
        lines.append("")
        lines.append("## Task Results")
        lines.append("")
        lines.append("| Task | Success | Collision | Drop | Avg TTC |")
        lines.append("| --- | --- | --- | --- | --- |")
        for task in report["tasks"]:
            lines.append(
                "| {name} | {success:.3f} | {collision:.3f} | {drop:.3f} | {ttc:.1f} |".format(
                    name=task["task_name"],
                    success=task["success_rate"],
                    collision=task["collision_rate"],
                    drop=task["drop_rate"],
                    ttc=task["avg_time_to_completion"],
                )
            )
        lines.append("")
        lines.append("## Example Failures")
        lines.append("")
        if report["failures"]:
            for failure in report["failures"]:
                line = (
                    f"- {failure['task_name']} / episode {failure['episode_idx']} / "
                    f"reason: {failure['reason']}"
                )
                if failure.get("video"):
                    line = f"{line} / video: `{failure['video']}`"
                lines.append(line)
        else:
            lines.append("- None recorded")
        return "\n".join(lines)
