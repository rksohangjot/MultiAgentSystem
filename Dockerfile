# Multi-agent e-commerce support: Streamlit UI (customer chat + staff reviewer page) in one container.
# Build:  docker build -t ecommerce-agents .
# Run:    docker run --rm -p 8501:8501 -v ecom-data:/var/data \
#           -e GROQ_API_KEY=... -e REVIEWER_PASSWORD=... ecommerce-agents
FROM python:3.11-slim

# uv, pinned to the version used in development; installs exactly what uv.lock pins.
COPY --from=ghcr.io/astral-sh/uv:0.11.6 /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH" \
    # shop.db AND checkpoints.db both live next to ECOM_DB_PATH, so mounting a volume here keeps
    # orders, refunds and paused approvals across restarts and redeploys.
    ECOM_DB_PATH=/var/data/shop.db

WORKDIR /app

# 1) dependencies only (cached until pyproject.toml / uv.lock change)
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

# 2) the code. The package is installed editable, so it keeps the repo layout that
#    tools/refund_tools.py relies on to find data/return_policy.md.
COPY src ./src
COPY app ./app
COPY data/return_policy.md ./data/return_policy.md
RUN uv sync --frozen --no-dev

# Unprivileged user. The entrypoint starts as root only to fix ownership of the mounted
# volume (a fresh volume or Render disk is root-owned), then drops to this user.
RUN useradd --system --uid 10001 --home-dir /app app \
    && mkdir -p /var/data \
    && chown -R app:app /var/data
COPY docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh
RUN chmod +x /usr/local/bin/docker-entrypoint.sh

VOLUME /var/data
EXPOSE 8501
ENTRYPOINT ["docker-entrypoint.sh"]
