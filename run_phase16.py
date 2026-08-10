from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.publication.publication_runner import main

if __name__ == "__main__":
    result = main()
    print("====================================")
    print("PHASE 16 COMPLETED SUCCESSFULLY")
    print("====================================")
    print(f"Number of Publication Figures: {len(result['figures'])}")
    print(f"Number of Publication Tables: {len(result['tables'])}")
    print(f"Report Location: {result['report_path']}")
    print(f"Notebook Location: {PROJECT_ROOT / 'notebooks' / '17_publication_assets.ipynb'}")
    print("Validation Status: Completed")
