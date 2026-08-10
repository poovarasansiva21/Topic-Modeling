import hashlib
import logging
from pathlib import Path
from typing import Dict, List, Tuple

logger = logging.getLogger(__name__)


def walk_files(root: Path, suffixes: Tuple[str, ...] = ()) -> List[Path]:
    if not root.exists():
        return []
    return [p for p in root.rglob('*') if p.is_file() and (not suffixes or p.suffix.lower() in suffixes)]


def validate_artifacts(project_root: Path) -> Dict[str, object]:
    required_items = {
        "models": [project_root / "models"],
        "figures": [project_root / "results" / "figures"],
        "tables": [project_root / "results" / "tables"],
        "reports": [project_root / "results" / "reports"],
        "paper": [project_root / "paper"],
        "dashboard": [project_root / "dashboard"],
        "notebooks": [project_root / "notebooks"],
    }

    validation_results = {}
    missing = []
    existing = []
    for name, paths in required_items.items():
        present = any(path.exists() for path in paths)
        if present:
            existing.append(name)
        else:
            missing.append(name)
        validation_results[name] = present
    return {"existing": existing, "missing": missing, "validation_results": validation_results}


def write_validation_report(project_root: Path, validation: Dict[str, object]) -> Path:
    report_path = project_root / "results" / "reports" / "artifact_validation_report.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Artifact Validation Report",
        "",
        "## Existing Artifacts",
    ]
    for item in validation["existing"]:
        lines.append(f"- {item}")
    lines.extend(["", "## Missing Artifacts"])
    for item in validation["missing"]:
        lines.append(f"- {item}")
    lines.extend(["", "## Validation Status", "- Completed"])
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path
