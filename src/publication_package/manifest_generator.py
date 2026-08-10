"""Generate the release manifest for the project packaging workflow."""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, Any

from src.config import PROJECT_NAME

logger = logging.getLogger(__name__)


def count_files(pattern: str, base_dir: Path) -> int:
    """Count files matching a glob pattern beneath a base directory."""
    return len(list(base_dir.glob(pattern))) if base_dir.exists() else 0


def generate_release_manifest(project_root: Path, release_root: Path) -> Dict[str, Any]:
    """Generate a JSON manifest describing the repository release contents."""
    manifest = {
        "project_name": PROJECT_NAME,
        "version": "1.0.0",
        "date": datetime.now().strftime("%Y-%m-%d"),
        "python_version": sys.version.split()[0],
        "number_of_modules": count_files("**/*.py", project_root / "src"),
        "number_of_notebooks": count_files("**/*.ipynb", project_root / "notebooks"),
        "number_of_reports": count_files("**/*.*", project_root / "results" / "reports"),
        "number_of_figures": count_files("**/*.*", project_root / "results" / "figures"),
        "number_of_tables": count_files("**/*.*", project_root / "results" / "tables"),
        "number_of_models": count_files("**/*.*", project_root / "models"),
    }

    manifest_path = release_root / "release_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logger.info("Wrote release manifest to %s", manifest_path)
    return manifest
