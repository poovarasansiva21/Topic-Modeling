from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List


class FileChecker:
    """Validate files and directories against expected project requirements."""

    def __init__(self, project_root: Path) -> None:
        self.project_root = project_root

    def check_path(self, path: Path) -> Dict[str, object]:
        exists = path.exists()
        is_dir = path.is_dir() if exists else False
        is_file = path.is_file() if exists else False
        size = path.stat().st_size if exists and is_file else None
        readable = False
        if exists and is_file:
            try:
                with path.open("r", encoding="utf-8") as handle:
                    handle.read(1)
                readable = True
            except Exception:
                readable = False
        return {
            "path": str(path),
            "exists": exists,
            "is_dir": is_dir,
            "is_file": is_file,
            "size": size,
            "readable": readable,
        }

    def check_paths(self, paths: List[Path]) -> List[Dict[str, object]]:
        return [self.check_path(path) for path in paths]

    def collect_required_files(self) -> List[Path]:
        return [
            self.project_root / "src",
            self.project_root / "notebooks",
            self.project_root / "models",
            self.project_root / "dashboard",
            self.project_root / "paper",
            self.project_root / "docs",
            self.project_root / "data",
            self.project_root / "results",
            self.project_root / "requirements.txt",
            self.project_root / "environment.yml",
            self.project_root / "README.md",
            self.project_root / "LICENSE",
            self.project_root / "run_phase18.py",
            self.project_root / "run_phase18.bat",
            self.project_root / "run_dashboard.py",
            self.project_root / "run_dashboard.bat",
        ]
