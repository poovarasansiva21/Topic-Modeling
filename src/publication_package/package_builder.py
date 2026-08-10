"""Build the release directory structure for the final publication package."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List

logger = logging.getLogger(__name__)

RELEASE_DIRECTORIES = [
    "source_code",
    "models",
    "figures",
    "tables",
    "reports",
    "paper",
    "dashboard",
    "notebooks",
    "documentation",
]


def build_release_structure(project_root: Path, release_root: Path) -> List[Path]:
    """Create the release directory structure and return the created directories."""
    created_paths: List[Path] = []
    release_root.mkdir(parents=True, exist_ok=True)

    for directory_name in RELEASE_DIRECTORIES:
        directory_path = release_root / directory_name
        directory_path.mkdir(parents=True, exist_ok=True)
        created_paths.append(directory_path)

    # Add lightweight index files so the package structure is self-describing.
    for directory_name in RELEASE_DIRECTORIES:
        index_path = release_root / directory_name / "README.md"
        if not index_path.exists():
            index_path.write_text(
                f"# {directory_name.title()}\n\n"
                f"This directory is part of the final release package for the project. "
                f"The packaged artifacts reference the existing repository outputs under the project root.\n",
                encoding="utf-8",
            )

    logger.info("Created release directories under %s", release_root)
    return created_paths
