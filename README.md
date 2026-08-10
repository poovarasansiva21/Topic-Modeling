# Topic Modeling of Online Education using LDA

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
