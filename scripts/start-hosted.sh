#!/bin/sh
set -eu

export PORT=${PORT:-8501}
if [ -n "${RENDER_EXTERNAL_URL:-}" ]; then
    export PUBLIC_API_URL="${PUBLIC_API_URL:-${RENDER_EXTERNAL_URL}/api}"
    export CORS_ORIGINS="${CORS_ORIGINS:-${RENDER_EXTERNAL_URL}}"
fi

# Keep scientific-library thread use within the hosting instance's CPU budget.
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}

envsubst '${PORT}' < /app/nginx.conf.template > /tmp/revpilot-nginx.conf
alembic upgrade head
revpilot-bootstrap
exec supervisord -c /etc/supervisor/conf.d/revpilot.conf
