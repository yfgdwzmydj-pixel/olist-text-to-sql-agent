#!/bin/sh
# Prepare the warehouse on first start, then run one of:
#   api    FastAPI on :8000 (docker compose; the UI runs in its own container)
#   space  FastAPI on localhost + Streamlit on :7860 in one container (Hugging Face Spaces)
set -e

if [ ! -f "$OLIST_WAREHOUSE_PATH" ]; then
    echo "Warehouse not found; downloading data if needed, loading it and running dbt..."
    python -m olist_agent.download
    python -m olist_agent.load_raw
    (cd dbt && dbt build --profiles-dir . --project-dir .)
fi

case "${1:-api}" in
    api)
        exec uvicorn olist_agent.api:app --host 0.0.0.0 --port 8000
        ;;
    space)
        # The API has no auth, so it only listens inside the container.
        uvicorn olist_agent.api:app --host 127.0.0.1 --port 8000 &
        export OLIST_API_URL=http://127.0.0.1:8000
        exec streamlit run src/olist_agent/ui.py \
            --server.address=0.0.0.0 --server.port=7860 \
            --server.headless=true --browser.gatherUsageStats=false
        ;;
    *)
        echo "Unknown mode: $1 (expected 'api' or 'space')" >&2
        exit 1
        ;;
esac
