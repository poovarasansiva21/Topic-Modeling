"""Create release notes for the final publication package."""

from __future__ import annotations

from typing import List


def build_release_notes() -> str:
    """Return a structured release note summary for the completed project phases."""
    phases: List[str] = [
        "Phase 1 — Project setup and repository scaffolding",
        "Phase 2 — Data collection and ingestion workflow",
        "Phase 3 — Preprocessing and corpus preparation",
        "Phase 4 — Baseline LDA topic modeling",
        "Phase 5 — Topic number selection and optimization",
        "Phase 6 — Exploratory data analysis and diagnostics",
        "Phase 7 — Model comparison and baseline evaluation",
        "Phase 8 — Sentiment analysis integration",
        "Phase 9 — Topic quality and evaluation analysis",
        "Phase 10 — Temporal analysis for topic evolution",
        "Phase 11 — Cross-source analysis and comparisons",
        "Phase 12 — Temporal topic evolution and narrative framing",
        "Phase 13 — Sentiment-topic analysis",
        "Phase 14 — Multi-source topic comparison",
        "Phase 15 — Topic stability analysis",
        "Phase 16 — Statistical validation and significance checks",
        "Phase 17 — Publication-quality figures and tables",
        "Phase 18 — IEEE paper and manuscript assets",
        "Phase 19 — End-to-end validation and reproducibility checks",
        "Phase 20 — Final publication package and release bundle",
    ]

    lines = [
        "# Release Notes",
        "",
        "## Overview",
        "This release packages the completed topic modeling research workflow for online education into a publication-ready repository bundle.",
        "",
        "## Completed Phases",
    ]
    lines.extend(f"- {phase}" for phase in phases)
    lines.extend([
        "",
        "## Major Contributions",
        "- Reusable research pipeline for topic modeling of online education discourse",
        "- Temporal, sentiment, and stability-aware topic analysis",
        "- Publication-ready figures, tables, reports, and manuscript assets",
        "- Reproducibility guidance and validation outputs for release readiness",
    ])
    return "\n".join(lines)
