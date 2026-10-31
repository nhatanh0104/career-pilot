#!/bin/sh
# Container entrypoint: migrate, then serve. Render's free tier has no pre-deploy command,
# and there's one instance, so migrations run here without racing another container.
set -e
alembic upgrade head
exec uvicorn app.main:app --host 0.0.0.0 --port "${PORT:-8000}" \
    --proxy-headers --forwarded-allow-ips="*"
