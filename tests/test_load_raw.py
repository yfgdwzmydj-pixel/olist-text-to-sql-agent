from pathlib import Path

import duckdb
import pytest

from olist_agent.load_raw import RAW_FILES, MissingRawFilesError, find_missing_files, load_raw


def write_fake_csvs(raw_dir: Path) -> None:
    for file_name in RAW_FILES:
        (raw_dir / file_name).write_text("id,value\n1,a\n2,b\n")


def test_loads_every_csv_into_raw_schema(tmp_path: Path) -> None:
    write_fake_csvs(tmp_path)
    warehouse = tmp_path / "warehouse.duckdb"

    row_counts = load_raw(tmp_path, warehouse)

    assert row_counts == dict.fromkeys(RAW_FILES.values(), 2)
    with duckdb.connect(str(warehouse)) as connection:
        tables = connection.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_schema = 'raw'"
        ).fetchall()
    assert {name for (name,) in tables} == set(RAW_FILES.values())


def test_reload_replaces_tables_instead_of_appending(tmp_path: Path) -> None:
    write_fake_csvs(tmp_path)
    warehouse = tmp_path / "warehouse.duckdb"

    load_raw(tmp_path, warehouse)
    row_counts = load_raw(tmp_path, warehouse)

    assert set(row_counts.values()) == {2}


def test_reports_missing_files(tmp_path: Path) -> None:
    write_fake_csvs(tmp_path)
    (tmp_path / "olist_orders_dataset.csv").unlink()

    assert find_missing_files(tmp_path) == ["olist_orders_dataset.csv"]
    with pytest.raises(MissingRawFilesError, match="olist_orders_dataset.csv"):
        load_raw(tmp_path, tmp_path / "warehouse.duckdb")
