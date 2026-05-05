# JupyterLab image for futures-execution-cost-backtester. Slim base, dependencies from the uv lockfile.
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.11.25 /uv /usr/local/bin/uv

ENV UV_NO_CACHE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/app/.venv \
    PATH="/app/.venv/bin:${PATH}" \
    MPLBACKEND=Agg \
    PYTHONDONTWRITEBYTECODE=1

RUN useradd --create-home --uid 1000 app
WORKDIR /app

# Dependencies first, so source edits do not reinstall them.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --group lab --no-install-project

# The venv stays root-owned and read-only for the app user: a recursive chown would copy
# the whole environment into a second layer and double the image.
COPY --chown=app:app src ./src
COPY --chown=app:app configs ./configs
COPY --chown=app:app scripts ./scripts
COPY --chown=app:app notebooks ./notebooks
COPY --chown=app:app docs ./docs
RUN uv sync --frozen --no-dev --group lab && chown app:app /app

USER app
EXPOSE 8888

# Bound to localhost by docker-compose (127.0.0.1:18888); no token for local use only.
CMD ["jupyter", "lab", "--ip=0.0.0.0", "--port=8888", "--no-browser", \
     "--IdentityProvider.token=", "--ServerApp.password=", "--ServerApp.root_dir=/app"]
