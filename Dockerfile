FROM ghcr.io/astral-sh/uv:python3.14-alpine

WORKDIR /app

# 依赖层 (缓存友好)
COPY pyproject.toml ./
RUN uv sync --no-dev --frozen 2>/dev/null || uv sync --no-dev

# 应用层
COPY proxy.py models.yaml ./

ENV PORT=4000
ENV HOST=0.0.0.0
EXPOSE 4000

CMD ["uv", "run", "proxy.py"]
