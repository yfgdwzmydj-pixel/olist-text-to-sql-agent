#!/bin/sh
# Build the warehouse on first start (needs the Olist CSVs in data/raw), then serve the API.
set -e

if [ ! -f "$OLIST_WAREHOUSE_PATH" ]; then
    echo "Warehouse not found; loading raw CSVs and running dbt..."
    python -m olist_agent.load_raw
    (cd dbt && dbt build --profiles-dir . --project-dir .)
fi

exec uvicorn olist_agent.api:app --host 0.0.0.0 --port 8000
