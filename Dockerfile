# JupyterLab image for edge-after-costs. Slim base, dependencies from the uv lockfile.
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

COPY src ./src
COPY configs ./configs
COPY scripts ./scripts
COPY notebooks ./notebooks
COPY docs ./docs
RUN uv sync --frozen --no-dev --group lab && chown -R app:app /app

USER app
EXPOSE 8888

# Bound to localhost by docker-compose (127.0.0.1:18888); no token for local use only.
CMD ["jupyter", "lab", "--ip=0.0.0.0", "--port=8888", "--no-browser", \
     "--IdentityProvider.token=", "--ServerApp.password=", "--ServerApp.root_dir=/app"]
