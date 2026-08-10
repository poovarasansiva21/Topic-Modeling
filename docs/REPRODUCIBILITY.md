# Reproducibility Guide

## Project Overview
This project contains a topic modeling workflow for online education data, including preprocessing, LDA modeling, temporal analysis, sentiment analysis, topic stability analysis, a dashboard, publication assets, and a paper draft.

## Hardware Requirements
- A standard desktop or laptop with at least 8 GB RAM.

## Software Requirements
- Python 3.13
- pip or conda
- Virtual environment support

## Environment Setup
- Create a virtual environment and install the packages from requirements.txt.
- Activate the environment and run the project phases from the repository root.

## Execution Order
1. Run the preprocessing and modeling phases (phase scripts).
2. Run the dashboard and publication phases.
3. Use the paper and reproducibility package for reporting.

## Expected Outputs
- Results tables and figures under results/
- Paper under paper/
- Dashboard available via streamlit run dashboard/app.py

## Troubleshooting
- If a phase script fails, confirm that the environment is activated and the repository root is the working directory.
- If figures or tables are missing, rerun the relevant prior phase scripts.