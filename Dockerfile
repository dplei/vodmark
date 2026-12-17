FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    UV_NO_DEV=1

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
      ffmpeg \
      libgl1 \
      libglib2.0-0 \
      libgomp1 \
      tzdata && \
    rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app

COPY pyproject.toml uv.lock README.md LICENSE ./
COPY src ./src

RUN uv sync --frozen --no-dev --no-editable

RUN useradd --create-home --shell /bin/sh vodmark && \
    chown -R vodmark:vodmark /app

ENV PATH="/app/.venv/bin:$PATH"

USER vodmark

EXPOSE 8090 8091

CMD ["vodmark", "serve", "--host", "0.0.0.0", "--port", "8090", "--workers", "2"]
