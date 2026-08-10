import logging
from pathlib import Path
from typing import Dict, List

from src.config import PROJECT_ROOT
from .environment_builder import get_environment_info, write_requirements, write_environment_yml, write_runtime_info
from .artifact_validator import validate_artifacts, write_validation_report
from .checksum_generator import generate_checksums, write_checksums

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def write_reproducibility_docs(project_root: Path) -> Dict[str, Path]:
    env_info = get_environment_info(project_root)
    requirements_path = write_requirements(project_root, env_info["packages"])
    environment_yml_path = write_environment_yml(project_root, env_info["packages"])
    runtime_info_path = write_runtime_info(project_root, env_info)

    docs_dir = project_root / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    reproducibility_doc = docs_dir / "REPRODUCIBILITY.md"
    reproducibility_doc.write_text(build_reproducibility_guide(project_root), encoding="utf-8")

    readme_path = project_root / "README.md"
    readme_path.write_text(build_readme(project_root), encoding="utf-8")

    license_path = project_root / "LICENSE"
    license_path.write_text(build_license(), encoding="utf-8")

    validation = validate_artifacts(project_root)
    validation_report_path = write_validation_report(project_root, validation)
    checksums_path = write_checksums(project_root, generate_checksums(project_root))

    return {
        "requirements": requirements_path,
        "environment_yml": environment_yml_path,
        "runtime_info": runtime_info_path,
        "reproducibility_doc": reproducibility_doc,
        "readme": readme_path,
        "license": license_path,
        "validation_report": validation_report_path,
        "checksums": checksums_path,
    }


def build_reproducibility_guide(project_root: Path) -> str:
    return "\n".join([
        "# Reproducibility Guide",
        "",
        "## Project Overview",
        "This project contains a topic modeling workflow for online education data, including preprocessing, LDA modeling, temporal analysis, sentiment analysis, topic stability analysis, a dashboard, publication assets, and a paper draft.",
        "",
        "## Hardware Requirements",
        "- A standard desktop or laptop with at least 8 GB RAM.",
        "",
        "## Software Requirements",
        "- Python 3.13",
        "- pip or conda",
        "- Virtual environment support",
        "",
        "## Environment Setup",
        "- Create a virtual environment and install the packages from requirements.txt.",
        "- Activate the environment and run the project phases from the repository root.",
        "",
        "## Execution Order",
        "1. Run the preprocessing and modeling phases (phase scripts).",
        "2. Run the dashboard and publication phases.",
        "3. Use the paper and reproducibility package for reporting.",
        "",
        "## Expected Outputs",
        "- Results tables and figures under results/",
        "- Paper under paper/",
        "- Dashboard available via streamlit run dashboard/app.py",
        "",
        "## Troubleshooting",
        "- If a phase script fails, confirm that the environment is activated and the repository root is the working directory.",
        "- If figures or tables are missing, rerun the relevant prior phase scripts.",
    ])


def build_readme(project_root: Path) -> str:
    return "\n".join([
        "# Topic Modeling of Online Education using LDA",
        "",
        "## Description",
        "This repository contains a reproducible workflow for topic modeling of online education discussions, including preprocessing, LDA modeling, temporal analysis, sentiment analysis, topic stability assessment, a dashboard, publication assets, and a paper draft.",
        "",
        "## Features",
        "- Multi-source topic modeling",
        "- Temporal and sentiment-aware analysis",
        "- Topic stability validation",
        "- Interactive dashboard",
        "- Publication-ready figures and tables",
        "- IEEE-style paper generation",
        "",
        "## Installation",
        "- Create a virtual environment and install requirements from requirements.txt.",
        "",
        "## Usage",
        "- Run the phase scripts in order from the repository root.",
        "- Launch the dashboard with streamlit run dashboard/app.py.",
        "",
        "## Folder Structure",
        "- data/",
        "- models/",
        "- notebooks/",
        "- results/",
        "- src/",
        "- paper/",
        "- dashboard/",
        "",
        "## Results",
        "- See results/tables and results/figures for analysis outputs.",
        "",
        "## Dashboard",
        "- The dashboard is available through the dashboard/ package.",
        "",
        "## Citation",
        "- Placeholder citation to be completed by the author.",
        "",
        "## License",
        "- MIT License",
        "",
        "## Contact",
        "- Placeholder contact information.",
    ])


def build_license() -> str:
    return """MIT License

Copyright (c) 2026

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. INFRINGEMENT. SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""


def main() -> Dict[str, object]:
    outputs = write_reproducibility_docs(PROJECT_ROOT)
    return outputs
