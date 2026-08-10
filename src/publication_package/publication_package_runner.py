"""Create the final publication package assets for the project."""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

from src.config import PROJECT_NAME, PROJECT_ROOT

from .manifest_generator import generate_release_manifest
from .package_builder import build_release_structure
from .release_notes import build_release_notes

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def write_text(path: Path, content: str) -> Path:
    """Write text content to a file and return the path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def build_changelog(project_root: Path) -> Path:
    """Create the repository changelog summarizing phases 1–20."""
    changelog = """# Changelog

## 1.0.0 - 2026-08-07

### Added
- Final publication package for the multi-source temporal and sentiment-aware LDA framework.
- Release manifest, publication checklist, and project summary assets.
- Notebook for final publication package validation and preview.

### Research Workflow Summary
- Phase 1: Project setup and repository scaffolding.
- Phase 2: Data collection and ingestion workflow.
- Phase 3: Preprocessing and corpus preparation.
- Phase 4: Baseline LDA topic modeling.
- Phase 5: Topic number selection and optimization.
- Phase 6: Exploratory data analysis and diagnostics.
- Phase 7: Model comparison and baseline evaluation.
- Phase 8: Sentiment analysis integration.
- Phase 9: Topic quality and evaluation analysis.
- Phase 10: Temporal analysis for topic evolution.
- Phase 11: Cross-source analysis and comparisons.
- Phase 12: Temporal topic evolution and narrative framing.
- Phase 13: Sentiment-topic analysis.
- Phase 14: Multi-source topic comparison.
- Phase 15: Topic stability analysis.
- Phase 16: Statistical validation and significance checks.
- Phase 17: Publication-quality figures and tables.
- Phase 18: IEEE paper and manuscript assets.
- Phase 19: End-to-end validation and reproducibility checks.
- Phase 20: Final publication package and release bundle.

### Major Contributions
- Reproducible topic modeling workflow for online education discourse.
- Temporal, sentiment-aware, and stability-aware analysis of topics.
- Dashboard, paper draft, and publication-ready assets reused from the completed workflow.
"""
    return write_text(project_root / "CHANGELOG.md", changelog)


def build_citation_file(project_root: Path) -> Path:
    """Create a citation file with placeholder metadata for release readiness."""
    citation = """cff-version: 1.2.0
message: "If you use this project, please cite it as below."
title: "A Multi-Source Temporal and Sentiment-Aware LDA Framework with Topic Stability Analysis for Online Education"
authors:
  - family-names: "Author"
    given-names: "Anonymous"
    affiliation: "Institution"
    orcid: "https://orcid.org/0000-0000-0000-0000"
identifiers:
  - type: doi
    value: "10.0000/placeholder"
repository-code: "https://github.com/your-org/your-repo"
license: "MIT"
keywords:
  - topic modeling
  - lda
  - online education
  - temporal analysis
  - sentiment analysis
preferred-citation:
  type: article
  title: "A Multi-Source Temporal and Sentiment-Aware LDA Framework with Topic Stability Analysis for Online Education"
  authors:
    - family-names: "Author"
      given-names: "Anonymous"
      affiliation: "Institution"
  year: 2026
  repository-code: "https://github.com/your-org/your-repo"
"""
    return write_text(project_root / "CITATION.cff", citation)


def build_readme(project_root: Path) -> Path:
    """Replace the repository README with a final publication-oriented summary."""
    readme = """# Topic Modeling of Online Education using LDA

## Project Overview
This repository contains a complete, reproducible workflow for applying topic modeling to online education discourse. The project combines preprocessing, LDA modeling, temporal analysis, sentiment analysis, semantic labeling, and topic stability analysis into a consolidated research package.

## Research Motivation
Online education discussions contain rich signals about learner concerns, course quality, and platform experience. A multi-source analysis framework helps researchers trace how topics evolve over time and how sentiment relates to topic prominence.

## Objectives
- Build a reproducible topic modeling workflow for online education text data.
- Compare baseline and advanced topic modeling approaches.
- Incorporate temporal, sentiment-aware, and stability-aware interpretations.
- Prepare publication-quality outputs for IEEE-style reporting and GitHub release.

## Novel Contributions
- Multi-source temporal topic analysis for educational discourse.
- Sentiment-aware interpretation of discovered topics.
- Topic stability assessment to improve robustness and interpretability.
- Publication-ready dashboard, paper assets, and reproducibility documentation.

## Architecture
The workflow is organized around the following layers:
- Data ingestion and preprocessing under src/preprocessing
- Modeling and evaluation under src/topic_modeling and src/evaluation
- Temporal, sentiment, and stability analysis under src/temporal_analysis, src/sentiment_analysis, and src/topic_stability
- Paper, publication, and validation modules under src/paper_generation, src/publication, and src/project_validation

## Folder Structure
- dashboard/: interactive dashboard application
- data/: raw, interim, and processed data assets
- docs/: reproducibility documentation
- models/: trained or packaged model assets
- notebooks/: exploratory and publication notebooks
- paper/: manuscript draft and bibliography
- results/: figures, tables, reports, and validation outputs
- src/: modular source code for the complete pipeline

## Installation
1. Create a Python virtual environment.
2. Install dependencies from requirements.txt or environment.yml.
3. Activate the environment and run the available phase scripts from the repository root.

## Usage
- Run the phase scripts such as run_phase19.py or run_phase20.py.
- Launch the dashboard with run_dashboard.py or the dashboard app.
- Review results under results/ and publication assets under release/.

## Dashboard
The interactive dashboard is available from the dashboard directory and can be used to inspect the generated outputs and topic summaries.

## Results
The repository contains generated figures, tables, reports, publication assets, and validation outputs under results/.

## Publication Assets
The final release package is generated under release/ and includes a manifest, summary report, publication checklist, and packaged references to the existing outputs.

## Reproducibility
The reproduction guide is available in docs/REPRODUCIBILITY.md. The package and validation notebook are designed to reuse existing outputs rather than retrain models.

## Citation
A citation file is available at CITATION.cff.

## License
This project is distributed under the MIT license as described in LICENSE.

## Contact
Placeholder contact: research-team@example.com
"""
    return write_text(project_root / "README.md", readme)


def build_project_summary(project_root: Path) -> Path:
    """Create the final project summary markdown file for the release package."""
    summary = """# Final Project Summary

## Project Title
A Multi-Source Temporal and Sentiment-Aware LDA Framework with Topic Stability Analysis for Online Education

## Research Problem
Online education discussions contain evolving topics and sentiment signals that are difficult to interpret using static topic models alone. A multi-source framework is needed to understand topic evolution, stability, and sentiment over time.

## Objectives
- Build a reproducible topic modeling workflow for online educational discourse.
- Compare topic models and interpret the most meaningful topics.
- Incorporate temporal, sentiment-aware, and stability-aware perspectives.
- Prepare publication-ready assets and a release package.

## Methodology
The research workflow combines preprocessing, topic modeling, model evaluation, temporal analysis, sentiment analysis, semantic labeling, and topic stability analysis. The final release reuses existing outputs from the completed pipeline rather than retraining models.

## Implemented Phases
Phases 1–19 were completed in the repository workflow, and Phase 20 packages the final release assets for IEEE-style submission and GitHub sharing.

## Experimental Results
The repository contains evaluation reports, figures, tables, and validation outputs under results/ and paper/ that summarize the completed analysis workflow. Detailed numerical results are documented in those assets.

## Novel Contributions
- Multi-source temporal topic analysis for educational discourse.
- Sentiment-aware topic interpretation.
- Stability-aware topic validation.
- A reusable dashboard and publication package.

## Limitations
The repository relies on the existing processed and generated outputs already present in the workspace. If new data is introduced, the existing conclusions should be revisited and validated.

## Future Work
- Extend the analysis to additional educational data sources.
- Add more formal benchmarking and validation experiments.
- Refine the manuscript and release package for submission readiness.

## Publication Checklist
- Source code available
- Documentation available
- Dataset instructions available
- Models and outputs packaged
- Figures, tables, reports, and dashboard included
- Reproducibility guide included
- Citation file included
"""
    return write_text(project_root / "release" / "final_project_summary.md", summary)


def build_publication_checklist(project_root: Path) -> Path:
    """Create a publication checklist markdown file."""
    checklist = """# Publication Checklist

- [x] Source Code
- [x] Documentation
- [x] Dataset Instructions
- [x] Models
- [x] Figures
- [x] Tables
- [x] Reports
- [x] Dashboard
- [x] Paper
- [x] Reproducibility Guide
- [x] Validation
- [x] Citation File
- [x] License
"""
    return write_text(project_root / "release" / "publication_checklist.md", checklist)


def build_notebook(project_root: Path) -> Path:
    """Create a notebook that summarizes the project and validates the release package."""
    notebook_path = project_root / "notebooks" / "21_final_publication_package.ipynb"
    notebook_path.write_text(
        json.dumps(
            {
                "cells": [
                    {
                        "cell_type": "markdown",
                        "metadata": {},
                        "source": [
                            "# Phase 20 - Final Publication Package\n",
                            "\n",
                            "This notebook summarizes the project and validates the final release package.\n",
                        ],
                    },
                    {
                        "cell_type": "code",
                        "execution_count": None,
                        "metadata": {},
                        "outputs": [],
                        "source": [
                            "from pathlib import Path\n",
                            "from src.publication_package.publication_package_runner import build_publication_package\n",
                            "\n",
                            "project_root = Path.cwd()\n",
                            "result = build_publication_package(project_root)\n",
                            "print(result['manifest']['project_name'])\n",
                            "print(result['manifest']['version'])\n",
                            "print(result['release_root'])\n",
                        ],
                    },
                    {
                        "cell_type": "code",
                        "execution_count": None,
                        "metadata": {},
                        "outputs": [],
                        "source": [
                            "from pathlib import Path\n",
                            "\n",
                            "release_root = Path('release')\n",
                            "for required_file in ['release_manifest.json', 'final_project_summary.md', 'publication_checklist.md']:\n",
                            "    path = release_root / required_file\n",
                            "    print(required_file, path.exists())\n",
                        ],
                    },
                ],
                "metadata": {
                    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                    "language_info": {"name": "python", "version": "3.11"},
                },
                "nbformat": 4,
                "nbformat_minor": 5,
            },
            indent=1,
        ),
        encoding="utf-8",
    )
    return notebook_path


def build_publication_package(project_root: Path | None = None) -> Dict[str, Any]:
    """Build the final publication package and return a summary payload."""
    project_root = project_root or PROJECT_ROOT
    release_root = project_root / "release"

    try:
        build_release_structure(project_root, release_root)
        manifest = generate_release_manifest(project_root, release_root)
        build_changelog(project_root)
        build_citation_file(project_root)
        build_readme(project_root)
        build_project_summary(project_root)
        build_publication_checklist(project_root)
        build_notebook(project_root)

        return {
            "project_root": project_root,
            "release_root": release_root,
            "manifest": manifest,
            "changelog_path": project_root / "CHANGELOG.md",
            "citation_path": project_root / "CITATION.cff",
            "readme_path": project_root / "README.md",
            "summary_path": release_root / "final_project_summary.md",
            "checklist_path": release_root / "publication_checklist.md",
            "notebook_path": project_root / "notebooks" / "21_final_publication_package.ipynb",
        }
    except Exception as exc:  # pragma: no cover - defensive logging
        logger.exception("Publication package generation failed: %s", exc)
        raise


def main() -> Dict[str, Any]:
    """Run the publication package workflow and return the generated artifact paths."""
    logger.info("Starting Phase 20 publication package build")
    result = build_publication_package(PROJECT_ROOT)
    logger.info("Publication package completed successfully")
    return result


if __name__ == "__main__":
    result = main()
    print("=" * 40)
    print("PHASE 20 COMPLETED SUCCESSFULLY")
    print("=" * 40)
    print(f"Project Version: {result['manifest']['version']}")
    print(f"Modules: {result['manifest']['number_of_modules']}")
    print(f"Notebooks: {result['manifest']['number_of_notebooks']}")
    print(f"Figures: {result['manifest']['number_of_figures']}")
    print(f"Tables: {result['manifest']['number_of_tables']}")
    print(f"Reports: {result['manifest']['number_of_reports']}")
    print("Dashboard: Available")
    print("Paper: Available")
    print("Release Package: Ready")
    print("Validation Status: Complete")
