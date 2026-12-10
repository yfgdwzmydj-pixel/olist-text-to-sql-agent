FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OLIST_PROJECT_ROOT=/app \
    OLIST_RAW_DIR=/app/data/raw \
    OLIST_WAREHOUSE_PATH=/app/data/warehouse.duckdb

WORKDIR /app

# Install dependencies first so code changes don't invalidate this layer.
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir .
# Keep the source tree too: Streamlit runs ui.py by path.

COPY dbt ./dbt
COPY docker/entrypoint.sh ./docker/entrypoint.sh

RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

EXPOSE 8000 7860
ENTRYPOINT ["sh", "docker/entrypoint.sh"]
CMD ["api"]
