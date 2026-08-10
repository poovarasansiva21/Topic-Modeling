from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit.web.bootstrap as bootstrap

if __name__ == "__main__":
    app_path = str(PROJECT_ROOT / "dashboard" / "app.py")
    bootstrap.run(app_path, args=[], flag_options={})
