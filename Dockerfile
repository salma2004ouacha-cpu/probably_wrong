# Probably Wrong - IA Pau Data Challenge 2026 (rule R6: the solution ships as a container).
#
# Build:  docker build -t probably-wrong .
# Smoke:  docker run --rm probably-wrong smoke
# Data is never baked into the image (rule R5); mount it read-only at run time:
#   docker run --rm -v "$PWD/data:/app/data:ro" -v "$PWD/experiments:/app/experiments" \
#     probably-wrong <command>

FROM ghcr.io/astral-sh/uv:0.13.0 AS uv

FROM python:3.12-slim
COPY --from=uv /uv /uvx /bin/

# Energy is measured from the host, not inside the image (Docker blocks RAPL by default).
# Build with --build-arg EXTRAS="--extra energy"
# only for experiments; the delivered image ships without measurement tools.
ARG EXTRAS=""
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PYTHONUNBUFFERED=1 \
    PW_ROOT=/app

WORKDIR /app

# Dependencies first (cached layer), then the project itself.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project ${EXTRAS}
COPY src ./src
COPY licenses ./licenses
RUN uv sync --frozen --no-dev --no-editable ${EXTRAS}

RUN useradd --create-home --uid 1000 app \
    && mkdir -p /app/data /app/experiments \
    && chown -R app:app /app
USER app
ENV PATH="/app/.venv/bin:${PATH}"

ENTRYPOINT ["python", "-m", "pw"]
CMD ["smoke"]
