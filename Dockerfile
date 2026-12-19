# Stage 1: Build Vue 3 + Tailwind frontend (no CDN at runtime)
FROM node:22-alpine AS web-builder
WORKDIR /web
COPY web/package.json web/package-lock.json* ./
RUN if [ -f package-lock.json ]; then npm ci; else npm install; fi
COPY web/ ./
RUN npm run build

# Stage 2: Slim Python 3.12 runtime
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HOME=/tmp \
    TMPDIR=/tmp

RUN groupadd -g 1000 lingua \
    && useradd -u 1000 -g 1000 -M -d /tmp -s /usr/sbin/nologin lingua

WORKDIR /app
COPY requirements.txt ./
RUN pip install --no-cache-dir --only-binary=pillow,pymupdf -r requirements.txt

COPY app/ ./app/
COPY benchmarks/ ./benchmarks/
COPY scripts/ ./scripts/
COPY --from=web-builder /web/dist ./web/dist

RUN mkdir -p /app/data /app/benchmarks/datasets /app/benchmarks/results \
    && chown -R 1000:1000 /app/data /app/benchmarks

USER 1000:1000
EXPOSE 8086

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8086/v1/health', timeout=3).read()"]

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8086", "--workers", "1", "--timeout-graceful-shutdown", "15"]
