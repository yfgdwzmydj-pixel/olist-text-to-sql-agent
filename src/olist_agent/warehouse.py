"""Build the warehouse if it doesn't exist: download data, load raw tables, run dbt.

Run with: ``python -m olist_agent.warehouse``
"""

import os
import subprocess
import sys

from olist_agent.config import PROJECT_ROOT, RAW_DIR, WAREHOUSE_PATH
from olist_agent.download import download_dataset
from olist_agent.load_raw import find_missing_files, load_raw

DBT_DIR = PROJECT_ROOT / "dbt"

# dbt runs in a child process: its DuckDB adapter keeps connections open after a build, and
# DuckDB refuses a read-only connection to a file this process already holds read-write.
_RUN_DBT = (
    "import sys; from dbt.cli.main import dbtRunner; "
    "sys.exit(0 if dbtRunner().invoke(sys.argv[1:]).success else 1)"
)


def ensure_warehouse() -> bool:
    """Create the warehouse when missing. Returns True if it had to be built."""
    if WAREHOUSE_PATH.exists():
        return False
    if find_missing_files(RAW_DIR):
        download_dataset(RAW_DIR)
    load_raw(RAW_DIR, WAREHOUSE_PATH)
    # The dbt profile resolves relative paths from the current directory, so pass an absolute one.
    env = {**os.environ, "OLIST_WAREHOUSE_PATH": str(WAREHOUSE_PATH.resolve())}
    command = [sys.executable, "-c", _RUN_DBT, "build", "--project-dir", str(DBT_DIR)]
    result = subprocess.run([*command, "--profiles-dir", str(DBT_DIR)], env=env, check=False)
    if result.returncode != 0:
        WAREHOUSE_PATH.unlink(missing_ok=True)  # don't leave a half-built warehouse behind
        raise RuntimeError("dbt build failed; see the dbt output above")
    return True


def main() -> None:
    built = ensure_warehouse()
    print(f"Warehouse {'built' if built else 'already exists'} at {WAREHOUSE_PATH}")


if __name__ == "__main__":
    main()
