import logging
from pathlib import Path
from typing import Dict, List

from src.config import PROJECT_ROOT
from .paper_builder import build_markdown_paper
from .reference_manager import build_bibtex
from .export_utils import write_text, ensure_directory

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def export_paper() -> Dict[str, Path]:
    paper_dir = PROJECT_ROOT / "paper"
    figures_dir = paper_dir / "figures"
    tables_dir = paper_dir / "tables"
    ensure_directory(figures_dir)
    ensure_directory(tables_dir)

    markdown_content = build_markdown_paper()
    markdown_path = write_text(paper_dir / "paper.md", markdown_content)

    try:
        from docx import Document
        doc = Document()
        doc.add_heading("IEEE Research Paper", level=1)
        doc.add_paragraph(markdown_content)
        doc.save(paper_dir / "paper.docx")
    except Exception as exc:
        logger.warning("Word export unavailable: %s", exc)

    bib_path = write_text(paper_dir / "references.bib", build_bibtex())
    return {"markdown": markdown_path, "bibtex": bib_path, "figures": figures_dir, "tables": tables_dir}


def main() -> Dict[str, object]:
    export_paths = export_paper()
    return {
        "paper_md": export_paths["markdown"],
        "paper_docx": PROJECT_ROOT / "paper" / "paper.docx",
        "references_bib": export_paths["bibtex"],
        "figures_dir": export_paths["figures"],
        "tables_dir": export_paths["tables"],
    }
