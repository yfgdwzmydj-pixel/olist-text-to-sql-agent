"""Download the Olist dataset from Kaggle into the raw data folder.

Run with: ``python -m olist_agent.download``
"""

import io
import zipfile
from pathlib import Path

import httpx

from olist_agent.config import RAW_DIR
from olist_agent.load_raw import RAW_FILES, find_missing_files

DATASET_URL = "https://www.kaggle.com/api/v1/datasets/download/olistbr/brazilian-ecommerce"


def download_dataset(raw_dir: Path, client: httpx.Client | None = None) -> list[str]:
    """Fetch the dataset zip and extract the expected CSVs; return the files written."""
    http = client or httpx.Client(follow_redirects=True, timeout=300)
    response = http.get(DATASET_URL)
    response.raise_for_status()

    raw_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        names = [name for name in archive.namelist() if name in RAW_FILES]
        for name in names:
            (raw_dir / name).write_bytes(archive.read(name))  # flat names only, no paths
    missing = find_missing_files(raw_dir)
    if missing:
        raise RuntimeError(f"Download did not contain: {', '.join(missing)}")
    return sorted(names)


def main() -> None:
    if not find_missing_files(RAW_DIR):
        print(f"Olist CSVs already present in {RAW_DIR}")
        return
    files = download_dataset(RAW_DIR)
    print(f"Downloaded {len(files)} files into {RAW_DIR}")


if __name__ == "__main__":
    main()
