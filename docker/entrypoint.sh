#!/bin/sh
# Prepare the warehouse on first start, then run one of:
#   api    FastAPI on :8000 (docker compose; the UI runs in its own container)
#   single FastAPI on localhost + Streamlit on :7860 in one container (one-port hosts)
set -e

python -m olist_agent.warehouse

case "${1:-api}" in
    api)
        exec uvicorn olist_agent.api:app --host 0.0.0.0 --port 8000
        ;;
    single)
        # The API has no auth, so it only listens inside the container.
        uvicorn olist_agent.api:app --host 127.0.0.1 --port 8000 &
        export OLIST_API_URL=http://127.0.0.1:8000
        exec streamlit run src/olist_agent/ui.py \
            --server.address=0.0.0.0 --server.port=7860 \
            --server.headless=true --browser.gatherUsageStats=false
        ;;
    *)
        echo "Unknown mode: $1 (expected 'api' or 'single')" >&2
        exit 1
        ;;
esac
