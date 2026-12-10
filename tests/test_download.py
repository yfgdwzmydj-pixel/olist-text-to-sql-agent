import io
import zipfile
from pathlib import Path

import httpx
import pytest

from olist_agent.download import download_dataset
from olist_agent.load_raw import RAW_FILES


def zip_with(names: list[str]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name in names:
            archive.writestr(name, "id\n1\n")
        archive.writestr("../escape.csv", "should be ignored")
    return buffer.getvalue()


def client_returning(content: bytes) -> httpx.Client:
    return httpx.Client(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, content=content))
    )


def test_extracts_expected_csvs_only(tmp_path: Path) -> None:
    files = download_dataset(tmp_path, client_returning(zip_with(list(RAW_FILES))))

    assert files == sorted(RAW_FILES)
    assert not (tmp_path.parent / "escape.csv").exists()


def test_fails_when_files_are_missing(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="did not contain"):
        download_dataset(tmp_path, client_returning(zip_with(["olist_orders_dataset.csv"])))
