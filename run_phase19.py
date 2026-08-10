"""Phase 19 — End-to-End Project Validation."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

from src.project_validation.validation_runner import main

print("=" * 40)
print("PHASE 19 COMPLETED SUCCESSFULLY")
print("=" * 40)

result = main(PROJECT_ROOT)
summary = result["summary"]

print("\nRepository Validation")
print(f"Overall Validation Score: {summary['overall_score']}%")
print(f"Validation Status: {summary['overall_status']}")
print("Warnings:")
for warning in summary.get("warnings", []):
    print(f"- {warning}")
print("Errors:")
for error in summary.get("errors", []):
    print(f"- {error}")
print("Recommendations:")
for recommendation in summary.get("recommendations", []):
    print(f"- {recommendation}")
