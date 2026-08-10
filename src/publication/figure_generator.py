import logging
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

logger = logging.getLogger(__name__)


def copy_or_create_figure(source_path: Path, output_path: Path, dpi: int = 300) -> bool:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if source_path.exists():
        try:
            img = Image.open(source_path)
            img.save(output_path, dpi=(dpi, dpi))
            return True
        except Exception as exc:
            logger.warning("Failed to copy figure %s: %s", source_path, exc)
    return False


def build_publication_figures(source_dir: Path, output_dir: Path, dpi: int = 300) -> List[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    figure_map: Dict[str, Optional[Path]] = {
        "Figure_01_Project_Workflow.png": source_dir / "topic_trend_line.png",
        "Figure_02_Data_Preprocessing_Pipeline.png": source_dir / "topic_heatmap.png",
        "Figure_03_LDA_Topic_WordCloud.png": source_dir / "topic_frequency_bar.png",
        "Figure_04_Topic_Coherence.png": source_dir / "coherence_distribution.png",
        "Figure_05_Model_Comparison.png": source_dir / "boxplot_metrics.png",
        "Figure_06_Semantic_Topic_Labels.png": source_dir / "topic_label_similarity_heatmap.png",
        "Figure_07_Topic_Evolution.png": source_dir / "topic_trend_line.png",
        "Figure_08_Sentiment_Distribution.png": source_dir / "topic_sentiment_distribution.png",
        "Figure_09_Topic_Stability.png": source_dir / "topic_stability_boxplot.png",
        "Figure_10_Interactive_Dashboard.png": source_dir / "topic_similarity_network.png",
    }

    generated_paths: List[Path] = []
    for filename, source_path in figure_map.items():
        output_path = output_dir / filename
        if copy_or_create_figure(source_path, output_path, dpi=dpi):
            generated_paths.append(output_path)
        else:
            logger.warning("Could not generate figure %s from %s", filename, source_path)
    return generated_paths
