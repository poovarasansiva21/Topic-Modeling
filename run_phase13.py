"""Phase 13 — Topic Stability Analysis runner."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

from src.topic_stability.stability_analysis import run_topic_stability_analysis

if __name__ == "__main__":
    print("=" * 60)
    print("PHASE 13 -- TOPIC STABILITY ANALYSIS")
    print("=" * 60)

    results = run_topic_stability_analysis()

    print("\n--- Validation ---")
    required_files = [
        results["outputs"]["topic_stability"],
        results["outputs"]["stability_summary"],
        results["outputs"]["boxplot"],
        results["outputs"]["heatmap"],
        results["outputs"]["overlap_matrix"],
        results["outputs"]["network"],
        results["outputs"]["report"],
    ]
    all_ok = True
    for path in required_files:
        exists = path.exists()
        print(f"  {'OK     ' if exists else 'MISSING'} : {path.name}")
        if not exists:
            all_ok = False

    print()
    print("=" * 60)
    print("PHASE 13 COMPLETED SUCCESSFULLY" if all_ok else "PHASE 13 INCOMPLETE -- fix failures above")
    print("=" * 60)
    print(f"Selected K            : {results['selected_k']}")
    print(f"Random Seeds          : {', '.join(map(str, results['seeds']))}")
    print(f"Average Stability     : {results['average_stability']:.4f}")
    print(f"Highest Stability     : {results['highest_stability']:.4f}")
    print(f"Lowest Stability      : {results['lowest_stability']:.4f}")
    print("Generated Tables:")
    for path in [results["outputs"]["topic_stability"], results["outputs"]["stability_summary"]]:
        print(f"  {path.name}")
    print("Generated Figures:")
    for path in [results["outputs"]["boxplot"], results["outputs"]["heatmap"], results["outputs"]["overlap_matrix"], results["outputs"]["network"]]:
        print(f"  {path.name}")
    print(f"Report Location       : {results['outputs']['report']}")
    print(f"Validation Status     : {'ALL PASS' if all_ok else 'FAILED'}")
