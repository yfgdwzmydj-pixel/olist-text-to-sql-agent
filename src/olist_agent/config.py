"""Project paths, overridable through environment variables."""

import os
from pathlib import Path


def _default_project_root() -> Path:
    """The repository root: next to the source tree, or the working directory when the package
    is installed into site-packages (e.g. on Streamlit Community Cloud)."""
    source_root = Path(__file__).resolve().parents[2]
    return source_root if (source_root / "dbt").is_dir() else Path.cwd()


PROJECT_ROOT = Path(os.environ.get("OLIST_PROJECT_ROOT", _default_project_root()))
RAW_DIR = Path(os.environ.get("OLIST_RAW_DIR", PROJECT_ROOT / "data" / "raw"))
WAREHOUSE_PATH = Path(
    os.environ.get("OLIST_WAREHOUSE_PATH", PROJECT_ROOT / "data" / "warehouse.duckdb")
)
MARTS_DOCS_PATH = PROJECT_ROOT / "dbt" / "models" / "marts" / "_marts.yml"
