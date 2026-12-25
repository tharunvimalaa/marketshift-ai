# Synthetic demo only. No real data, model or key belongs in this image: the build context is an allowlist (.dockerignore, `make docker-check`).
FROM node:24-slim AS ui
WORKDIR /ui
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim AS app
RUN apt-get update && apt-get install -y --no-install-recommends g++ git curl ca-certificates zlib1g-dev libgomp1 && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.13.9 /uv /bin/uv
WORKDIR /app
ENV PATH=/app/.venv/bin:$PATH VIRTUAL_ENV=/app/.venv UV_NO_CACHE=1
COPY pyproject.toml uv.lock ./
# The locked torch needs several GB of CUDA libraries on Linux. The image runs on the CPU, so it takes the CPU build of the same version.
RUN skip=$(sed -nE 's/^name = "(torch|triton|cuda-.*|nvidia-.*)"$/--no-install-package \1/p' uv.lock) \
 && uv sync --frozen --no-install-project $skip \
 && uv pip install --index-url https://download.pytorch.org/whl/cpu "torch==$(sed -n '/^name = "torch"$/{n;s/version = "\(.*\)"/\1/p;}' uv.lock)"
COPY . .
RUN uv pip install --no-deps -e . && ./scripts/setup_native.sh && cmake --preset release && cmake --build --preset release --target marketshift_cli marketshift_native
RUN python -W ignore scripts/smoke.py
COPY --from=ui /ui/dist frontend/dist
RUN useradd -m app && chown -R app artifacts data
USER app
EXPOSE 8000
HEALTHCHECK CMD curl -fs http://localhost:8000/health || exit 1
CMD ["python", "-m", "uvicorn", "marketshift.api.app:app", "--app-dir", "src", "--host", "0.0.0.0", "--port", "8000"]
