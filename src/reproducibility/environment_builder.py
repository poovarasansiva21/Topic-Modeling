import platform
import sys
from pathlib import Path
from typing import Dict, List

import importlib.metadata as md


def get_environment_info(project_root: Path) -> Dict[str, object]:
    package_names = ["pandas", "numpy", "scipy", "matplotlib", "streamlit", "gensim", "python-docx"]
    package_versions = {}
    for name in package_names:
        try:
            package_versions[name] = md.version(name)
        except Exception:
            package_versions[name] = "not-installed"

    return {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": package_versions,
        "project_root": str(project_root),
        "project_structure": [
            "data/",
            "models/",
            "notebooks/",
            "results/",
            "src/",
            "paper/",
            "dashboard/",
        ],
    }


def write_requirements(project_root: Path, packages: Dict[str, str]) -> Path:
    requirements_path = project_root / "requirements.txt"
    lines = ["# Reproducibility package requirements", ""]
    for name in ["pandas", "numpy", "scipy", "matplotlib", "streamlit", "gensim", "python-docx"]:
        version = packages.get(name, "")
        if version and version != "not-installed":
            lines.append(f"{name}=={version}")
        else:
            lines.append(name)
    requirements_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return requirements_path


def write_environment_yml(project_root: Path, packages: Dict[str, str]) -> Path:
    yml_path = project_root / "environment.yml"
    lines = [
        "name: topic-modeling",
        "channels:",
        "  - conda-forge",
        "dependencies:",
        "  - python=3.13",
    ]
    for name in ["pandas", "numpy", "scipy", "matplotlib", "streamlit", "gensim", "python-docx"]:
        version = packages.get(name, "")
        if version and version != "not-installed":
            lines.append(f"  - {name}={version}")
        else:
            lines.append(f"  - {name}")
    yml_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return yml_path


def write_runtime_info(project_root: Path, info: Dict[str, object]) -> Path:
    runtime_path = project_root / "runtime_info.md"
    lines = [
        "# Runtime Information",
        "",
        f"- Python Version: {info['python_version']}",
        f"- OS: {info['platform']}",
        "- Installed Package Versions:",
    ]
    for name, version in info["packages"].items():
        lines.append(f"  - {name}: {version}")
    lines.extend([
        "- Project Structure:",
        *[f"  - {entry}" for entry in info["project_structure"]],
        "- Execution Order:",
        "  1. Run the preprocessing and modeling phases",
        "  2. Run the dashboard and publication phases",
        "  3. Use the paper and reproducibility bundle for reporting",
    ])
    runtime_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return runtime_path
