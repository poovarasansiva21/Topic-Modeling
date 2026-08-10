from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.statistical_validation.validation_runner import main

if __name__ == "__main__":
    result = main()
    print("======================================")
    print("PHASE 15 COMPLETED SUCCESSFULLY")
    print("======================================")
    print(f"Metrics Analyzed: {', '.join(result['validation_df']['metric'].astype(str).tolist())}")
    print(f"Statistical Tests Performed: {', '.join(result['validation_df']['test'].astype(str).tolist())}")
    print("Confidence Level: 95%")
    print(f"Reports Generated: {result['report_path']}")
    print(f"Figures Generated: {result['figures_dir']}")
    print("Validation Status: Completed")
