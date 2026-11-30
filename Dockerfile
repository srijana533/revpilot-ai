# One image runs both the API and the Streamlit frontend; the start command picks which.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_DEFAULT_TIMEOUT=120 \
    PIP_RETRIES=10

WORKDIR /app

# Install dependencies first so code changes don't invalidate this layer.
COPY pyproject.toml README.md ./
COPY src/revpilot/__init__.py src/revpilot/__init__.py
RUN pip install .

COPY src ./src
COPY frontend ./frontend
COPY .streamlit ./.streamlit
COPY migrations ./migrations
COPY scripts ./scripts
COPY alembic.ini ./
RUN pip install --no-deps . && pip install supervisor

# Supervisor config — runs before USER switch so it's readable by root.
COPY supervisord.conf /etc/supervisor/conf.d/revpilot.conf

# Run as a non-root user; models and downloaded Kaggle files need writable folders.
RUN useradd --create-home --uid 1000 app \
    && mkdir -p /app/artifacts /app/data/raw /var/log/supervisor \
    && chown -R app /app/artifacts /app/data /var/log/supervisor

USER app

EXPOSE 8501
# On Render, $PORT is the exposed port (Streamlit). The API listens on 8000 internally.
CMD ["sh", "-c", "alembic upgrade head && revpilot-bootstrap && supervisord -c /etc/supervisor/conf.d/revpilot.conf"]
