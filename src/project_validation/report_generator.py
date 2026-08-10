from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import pandas as pd


class ReportGenerator:
    """Generate validation reports and summaries from collected validation results."""

    def __init__(self, project_root: Path) -> None:
        self.project_root = project_root

    def write_csv(self, output_path: Path, rows: List[Dict[str, object]]) -> Path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(output_path, index=False)
        return output_path

    def write_markdown(self, output_path: Path, summary: Dict[str, object]) -> Path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            "# Final Project Validation Report",
            "",
            "## Project Overview",
            summary.get("project_overview", "Topic modeling research project validation"),
            "",
            "## Completed Phases",
            "- Phases 1-18 completed",
            "- Phase 19 validation executed",
            "",
            "## Validation Summary",
            f"- Structure checks: {summary.get('structure_score', 0):.1f}%",
            f"- Output checks: {summary.get('output_score', 0):.1f}%",
            f"- Consistency checks: {summary.get('consistency_score', 0):.1f}%",
            f"- Notebook checks: {summary.get('notebook_score', 0):.1f}%",
            f"- Runner checks: {summary.get('runner_score', 0):.1f}%",
            f"- Overall score: {summary.get('overall_score', 0):.1f}%",
            "",
            "## Warnings",
        ]
        for warning in summary.get("warnings", []):
            lines.append(f"- {warning}")
        lines.extend(["", "## Errors", ""])
        for error in summary.get("errors", []):
            lines.append(f"- {error}")
        lines.extend(["", "## Recommendations", ""])
        for recommendation in summary.get("recommendations", []):
            lines.append(f"- {recommendation}")
        lines.extend(["", "## Overall Project Status", summary.get("overall_status", "Validated")])
        output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return output_path
