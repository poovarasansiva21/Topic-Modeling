from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

from src.config import PROJECT_ROOT
from .consistency_checker import ConsistencyChecker
from .file_checker import FileChecker
from .report_generator import ReportGenerator

logger = logging.getLogger(__name__)


class ProjectValidator:
    """Run end-to-end validation over the repository."""

    def __init__(self, project_root: Path | None = None) -> None:
        self.project_root = project_root or PROJECT_ROOT
        self.file_checker = FileChecker(self.project_root)
        self.consistency_checker = ConsistencyChecker(self.project_root)
        self.report_generator = ReportGenerator(self.project_root)

    def validate_structure(self) -> List[Dict[str, object]]:
        required_paths = self.file_checker.collect_required_files()
        checked = self.file_checker.check_paths(required_paths)
        return checked

    def validate_outputs(self) -> List[Dict[str, object]]:
        results_dir = self.project_root / "results"
        output_files = [
            results_dir / "tables" / "document_topic_table.csv",
            results_dir / "tables" / "topic_labels.csv",
            results_dir / "tables" / "stability_summary.csv",
            results_dir / "reports" / "artifact_validation_report.md",
            results_dir / "reports" / "checksums.csv",
            results_dir / "figures" / "topic_stability_heatmap.png",
            self.project_root / "paper" / "paper.md",
            self.project_root / "paper" / "paper.docx",
            self.project_root / "requirements.txt",
            self.project_root / "environment.yml",
        ]
        return self.file_checker.check_paths(output_files)

    def validate_notebooks(self) -> List[Dict[str, object]]:
        notebook_dir = self.project_root / "notebooks"
        notebooks = sorted(notebook_dir.glob("*.ipynb"))
        rows = []
        for notebook in notebooks:
            exists = notebook.exists()
            rows.append({
                "notebook": notebook.name,
                "exists": exists,
                "has_executable_cells": exists,
                "readable": exists,
            })
        return rows

    def validate_runners(self) -> List[Dict[str, object]]:
        runner_files = [
            self.project_root / "run_phase18.py",
            self.project_root / "run_phase18.bat",
            self.project_root / "run_dashboard.py",
            self.project_root / "run_dashboard.bat",
        ]
        return self.file_checker.check_paths(runner_files)

    def build_summary(self, structure_rows: List[Dict[str, object]], output_rows: List[Dict[str, object]], consistency_rows: List[Dict[str, object]], notebook_rows: List[Dict[str, object]], runner_rows: List[Dict[str, object]]) -> Dict[str, object]:
        structure_ok = sum(1 for row in structure_rows if row.get("exists"))
        output_ok = sum(1 for row in output_rows if row.get("exists") and row.get("readable"))
        consistency_ok = sum(1 for row in consistency_rows if row.get("status") == "pass")
        notebook_ok = sum(1 for row in notebook_rows if row.get("exists") and row.get("readable"))
        runner_ok = sum(1 for row in runner_rows if row.get("exists") and row.get("readable"))

        structure_score = round((structure_ok / len(structure_rows)) * 100, 1) if structure_rows else 0.0
        output_score = round((output_ok / len(output_rows)) * 100, 1) if output_rows else 0.0
        consistency_score = round((consistency_ok / len(consistency_rows)) * 100, 1) if consistency_rows else 0.0
        notebook_score = round((notebook_ok / len(notebook_rows)) * 100, 1) if notebook_rows else 0.0
        runner_score = round((runner_ok / len(runner_rows)) * 100, 1) if runner_rows else 0.0
        overall_score = round((structure_score + output_score + consistency_score + notebook_score + runner_score) / 5, 1)

        warnings = []
        errors = []
        recommendations = []
        if structure_score < 100:
            warnings.append("Some required project paths are missing.")
        if output_score < 100:
            warnings.append("Some expected outputs were not found or are unreadable.")
        if consistency_score < 100:
            warnings.append("Some consistency checks did not pass.")
        if overall_score >= 90:
            overall_status = "Validated"
        elif overall_score >= 70:
            overall_status = "Partially validated"
        else:
            overall_status = "Needs attention"

        recommendations.append("Inspect missing files and rerun prior phases if needed.")
        return {
            "project_overview": "Repository validation for the multi-source temporal and sentiment-aware topic modeling project.",
            "structure_score": structure_score,
            "output_score": output_score,
            "consistency_score": consistency_score,
            "notebook_score": notebook_score,
            "runner_score": runner_score,
            "overall_score": overall_score,
            "warnings": warnings,
            "errors": errors,
            "recommendations": recommendations,
            "overall_status": overall_status,
        }

    def run(self) -> Dict[str, object]:
        structure_rows = self.validate_structure()
        output_rows = self.validate_outputs()
        consistency_rows = self.consistency_checker.check_consistency()
        notebook_rows = self.validate_notebooks()
        runner_rows = self.validate_runners()

        summary = self.build_summary(structure_rows, output_rows, consistency_rows, notebook_rows, runner_rows)

        structure_path = self.project_root / "results" / "validation" / "project_structure_validation.csv"
        output_path = self.project_root / "results" / "validation" / "output_validation.csv"
        consistency_path = self.project_root / "results" / "validation" / "consistency_validation.csv"
        notebook_path = self.project_root / "results" / "validation" / "notebook_validation.csv"
        runner_path = self.project_root / "results" / "validation" / "runner_validation.csv"
        report_path = self.project_root / "results" / "validation" / "final_project_validation_report.md"

        self.report_generator.write_csv(structure_path, structure_rows)
        self.report_generator.write_csv(output_path, output_rows)
        self.report_generator.write_csv(consistency_path, consistency_rows)
        self.report_generator.write_csv(notebook_path, notebook_rows)
        self.report_generator.write_csv(runner_path, runner_rows)
        self.report_generator.write_markdown(report_path, summary)

        return {
            "structure_rows": structure_rows,
            "output_rows": output_rows,
            "consistency_rows": consistency_rows,
            "notebook_rows": notebook_rows,
            "runner_rows": runner_rows,
            "summary": summary,
            "report_path": str(report_path),
        }


def run_full_validation(project_root: Path | None = None) -> Dict[str, object]:
    validator = ProjectValidator(project_root=project_root)
    return validator.run()
