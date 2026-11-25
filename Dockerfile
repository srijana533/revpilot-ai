# One image runs both the API and the Streamlit frontend; docker-compose picks the command.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Install dependencies first so code changes don't invalidate this layer.
COPY pyproject.toml README.md ./
COPY src/revpilot/__init__.py src/revpilot/__init__.py
RUN pip install .

COPY src ./src
COPY frontend ./frontend
COPY migrations ./migrations
COPY alembic.ini ./
RUN pip install --no-deps .

# Run as a non-root user.
RUN useradd --create-home --uid 1000 app
USER app

EXPOSE 8000 8501
CMD ["sh", "-c", "alembic upgrade head && uvicorn revpilot.api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
