import logging
from pathlib import Path
from typing import Dict, List

from src.config import PROJECT_ROOT
from .figure_generator import build_publication_figures
from .table_generator import build_publication_tables
from .export_utils import write_markdown

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def build_figure_captions() -> str:
    lines = [
        "# Figure Captions",
        "",
        "Figure 1. Overall workflow of the proposed topic modeling framework.",
        "Figure 2. Data preprocessing pipeline used to transform the raw education text into the final analysis-ready corpus.",
        "Figure 3. Representative LDA topic word distribution for the online education corpus.",
        "Figure 4. Topic coherence scores for the selected LDA topic model.",
        "Figure 5. Model comparison across LDA, NMF, LSA, and BERTopic baselines.",
        "Figure 6. Semantic topic labels inferred for the discovered topics.",
        "Figure 7. Temporal topic evolution across the analyzed period.",
        "Figure 8. Sentiment distribution across the discovered topics.",
        "Figure 9. Topic stability under repeated seeded LDA training runs.",
        "Figure 10. Interactive dashboard view of the research workflow outputs.",
    ]
    return "\n".join(lines)


def build_table_captions() -> str:
    lines = [
        "# Table Captions",
        "",
        "Table 1. Summary of the dataset used for topic modeling and analysis.",
        "Table 2. Preprocessing statistics for the final analysis corpus.",
        "Table 3. LDA hyperparameter settings used for the final topic model.",
        "Table 4. Top words associated with each discovered topic.",
        "Table 5. Comparison of topic modeling baselines and the final LDA configuration.",
        "Table 6. Semantic labels assigned to each discovered topic.",
        "Table 7. Sentiment distribution by topic.",
        "Table 8. Topic stability statistics across seeded LDA runs.",
        "Table 9. Statistical validation summary for the main evaluation metrics.",
    ]
    return "\n".join(lines)


def build_publication_report(figures: List[Path], tables: List[Path]) -> str:
    lines = [
        "# Publication Assets Report",
        "",
        "## Generated Figures",
    ]
    for path in figures:
        lines.append(f"- {path.name}")
    lines.extend(["", "## Generated Tables"])
    for path in tables:
        lines.append(f"- {path.name}")
    lines.extend([
        "",
        "## Resolution",
        "- Figures exported at 300 DPI.",
        "",
        "## Formats",
        "- Figures: PNG",
        "- Tables: CSV",
        "",
        "## Source Files",
        "- Existing results tables and figures from the completed research pipeline.",
        "",
        "## Reproducibility Notes",
        "- The publication assets reuse existing outputs and do not retrain any models.",
        "- The assets are stored under the results/publication directory for easy inclusion in manuscript preparation.",
    ])
    return "\n".join(lines)


def main() -> Dict[str, object]:
    output_root = PROJECT_ROOT / "results" / "publication"
    figures_dir = output_root / "figures"
    tables_dir = output_root / "tables"
    figures_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    source_figures_dir = PROJECT_ROOT / "results" / "figures"
    figures = build_publication_figures(source_figures_dir, figures_dir, dpi=300)
    tables = build_publication_tables(source_figures_dir, tables_dir)

    write_markdown(output_root / "figure_captions.md", build_figure_captions())
    write_markdown(output_root / "table_captions.md", build_table_captions())
    report_path = write_markdown(output_root / "publication_assets_report.md", build_publication_report(figures, tables))

    return {
        "figures": figures,
        "tables": tables,
        "report_path": report_path,
        "figures_dir": figures_dir,
        "tables_dir": tables_dir,
    }
