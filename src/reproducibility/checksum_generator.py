import hashlib
from pathlib import Path
from typing import List, Dict


def sha256_for_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def generate_checksums(project_root: Path) -> List[Dict[str, object]]:
    targets = []
    for path in [
        project_root / "models",
        project_root / "results" / "tables",
        project_root / "results" / "reports",
        project_root / "results" / "figures",
    ]:
        if path.exists():
            for file_path in path.rglob('*'):
                if file_path.is_file() and file_path.suffix.lower() in {'.csv', '.md', '.png', '.jpg', '.jpeg', '.json', '.txt', '.yml', '.yaml', '.docx', '.ipynb'}:
                    targets.append(file_path)
    rows = []
    for file_path in sorted(targets):
        rel_path = file_path.relative_to(project_root).as_posix()
        rows.append({
            "file_name": file_path.name,
            "relative_path": rel_path,
            "sha256": sha256_for_file(file_path),
            "file_size": file_path.stat().st_size,
        })
    return rows


def write_checksums(project_root: Path, rows: List[Dict[str, object]]) -> Path:
    import pandas as pd
    output_path = project_root / "results" / "reports" / "checksums.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_path, index=False)
    return output_path
