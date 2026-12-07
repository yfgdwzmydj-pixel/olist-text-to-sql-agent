"""Load the raw Olist CSV files into the ``raw`` schema of the DuckDB warehouse.

Run with: ``python -m olist_agent.load_raw``
"""

from pathlib import Path

import duckdb

from olist_agent.config import RAW_DIR, WAREHOUSE_PATH

RAW_SCHEMA = "raw"

# CSV file name -> raw table name
RAW_FILES: dict[str, str] = {
    "olist_customers_dataset.csv": "customers",
    "olist_geolocation_dataset.csv": "geolocation",
    "olist_order_items_dataset.csv": "order_items",
    "olist_order_payments_dataset.csv": "order_payments",
    "olist_order_reviews_dataset.csv": "order_reviews",
    "olist_orders_dataset.csv": "orders",
    "olist_products_dataset.csv": "products",
    "olist_sellers_dataset.csv": "sellers",
    "product_category_name_translation.csv": "product_category_name_translation",
}


class MissingRawFilesError(FileNotFoundError):
    """Raised when expected Olist CSV files are not present."""


def find_missing_files(raw_dir: Path) -> list[str]:
    """Return the expected CSV file names that are absent from ``raw_dir``."""
    return sorted(name for name in RAW_FILES if not (raw_dir / name).is_file())


def load_raw(raw_dir: Path, warehouse_path: Path) -> dict[str, int]:
    """(Re)create one ``raw.<table>`` per CSV and return the row count of each table."""
    missing = find_missing_files(raw_dir)
    if missing:
        raise MissingRawFilesError(f"Missing Olist CSV files in {raw_dir}: {', '.join(missing)}")

    warehouse_path.parent.mkdir(parents=True, exist_ok=True)
    row_counts: dict[str, int] = {}
    with duckdb.connect(str(warehouse_path)) as connection:
        connection.execute(f"CREATE SCHEMA IF NOT EXISTS {RAW_SCHEMA}")
        for file_name, table in RAW_FILES.items():
            connection.execute(
                f"CREATE OR REPLACE TABLE {RAW_SCHEMA}.{table} AS "
                "SELECT * FROM read_csv(?, header = true)",
                [str(raw_dir / file_name)],
            )
            result = connection.execute(f"SELECT count(*) FROM {RAW_SCHEMA}.{table}").fetchone()
            row_counts[table] = result[0] if result else 0
    return row_counts


def main() -> None:
    row_counts = load_raw(RAW_DIR, WAREHOUSE_PATH)
    for table, count in row_counts.items():
        print(f"{RAW_SCHEMA}.{table:<36} {count:>10,} rows")
    print(f"Loaded {len(row_counts)} tables into {WAREHOUSE_PATH}")


if __name__ == "__main__":
    main()
