from __future__ import annotations

import logging
from pathlib import Path

from src.config import PROJECT_ROOT
from .validator import run_full_validation

logger = logging.getLogger(__name__)


def main(project_root: Path | None = None) -> dict:
    root = project_root or PROJECT_ROOT
    return run_full_validation(root)
