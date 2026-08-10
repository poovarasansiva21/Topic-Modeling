"""Phase 18 — Reproducibility Packaging and Research Artifact Bundle.

Outputs
-------
requirements.txt
environment.yml
runtime_info.md
docs/REPRODUCIBILITY.md
README.md
LICENSE
results/reports/artifact_validation_report.md
results/reports/checksums.csv
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

from src.reproducibility.reproducibility_runner import main

print("=" * 60)
print("PHASE 18 -- REPRODUCIBILITY PACKAGING")
print("=" * 60)

outputs = main()
print("\nGenerated files:")
for key, path in outputs.items():
    print(f"  - {key}: {path}")
