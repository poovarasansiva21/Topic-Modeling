from pathlib import Path
from typing import List


def write_markdown(path: Path, content: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def list_assets(paths: List[Path]) -> List[str]:
    return [path.name for path in paths]
