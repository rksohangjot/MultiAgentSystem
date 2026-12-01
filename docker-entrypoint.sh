#!/bin/sh
# Fix ownership of the data volume, then run Streamlit as the unprivileged `app` user.
set -e

DATA_DIR="$(dirname "${ECOM_DB_PATH:-/var/data/shop.db}")"
mkdir -p "$DATA_DIR"
chown -R app:app "$DATA_DIR"

# setpriv changes the user but not $HOME; without this Streamlit looks in /root/.streamlit and is denied.
export HOME=/app

# PORT is set by Render; 8501 is the local default.
exec setpriv --reuid=app --regid=app --init-groups \
    streamlit run app/streamlit_app.py \
    --server.address=0.0.0.0 \
    --server.port="${PORT:-8501}" \
    --server.headless=true \
    --browser.gatherUsageStats=false
