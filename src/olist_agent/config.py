"""Project paths, overridable through environment variables."""

import os
from pathlib import Path

# Defaults to the repository root; set OLIST_PROJECT_ROOT when the package is installed elsewhere.
PROJECT_ROOT = Path(os.environ.get("OLIST_PROJECT_ROOT", Path(__file__).resolve().parents[2]))
RAW_DIR = Path(os.environ.get("OLIST_RAW_DIR", PROJECT_ROOT / "data" / "raw"))
WAREHOUSE_PATH = Path(
    os.environ.get("OLIST_WAREHOUSE_PATH", PROJECT_ROOT / "data" / "warehouse.duckdb")
)
MARTS_DOCS_PATH = PROJECT_ROOT / "dbt" / "models" / "marts" / "_marts.yml"
