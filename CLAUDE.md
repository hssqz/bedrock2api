# BEDROCK-PROXY KNOWLEDGE BASE

**Generated:** 2026-03-02 | **Commit:** 67fd816 | **Branch:** main

**Important:**: 不要出现一个文件超过1000行的屎山代码

## OVERVIEW

轻量级 AWS Bedrock → Anthropic API 代理。单文件 FastAPI 服务，将标准 Anthropic `/v1/messages` 请求转换为 boto3 Bedrock 调用，支持流式 (SSE) 和非流式响应。

## STRUCTURE

```
bedrock-proxy/
├── proxy.py          # 全部业务逻辑 (FastAPI 路由 + boto3 桥接 + 错误映射)
├── models.yaml       # Anthropic 模型名 → Bedrock 推理 ID 映射
├── pyproject.toml    # uv 依赖定义 (fastapi, uvicorn, boto3, pyyaml)
├── uv.lock           # 依赖锁定
├── Dockerfile        # 基于 uv:python3.14-alpine
├── compose.yaml      # 环境变量 + models.yaml 只读挂载
├── .env.example      # 环境变量模板
└── README.md
```

## WHERE TO LOOK

| Task           | Location                          | Notes                                   |
| -------------- | --------------------------------- | --------------------------------------- |
| 添加 API 路由  | `proxy.py` L217+                  | FastAPI endpoint 定义区                 |
| 修改请求转换   | `proxy.py` `to_bedrock_payload()` | PASSTHROUGH_KEYS 控制透传字段           |
| 流式响应逻辑   | `proxy.py` `_stream_bridge()`     | boto3 EventStream → asyncio.Queue → SSE |
| 非流式调用     | `proxy.py` `_invoke_sync()`       | 在 ThreadPoolExecutor 中执行            |
| 错误码映射     | `proxy.py` `_ERROR_MAP`           | Bedrock 异常 → Anthropic 错误格式       |
| 添加/修改模型  | `models.yaml`                     | 格式: `短名: 前缀.anthropic.xxx`        |
| 认证逻辑       | `proxy.py` `check_api_key()`      | 中间件，校验 x-api-key / Authorization  |
| AWS 客户端配置 | `proxy.py` `get_client()`         | 带缓存的 boto3 client 工厂              |

## CONVENTIONS

- **单文件架构**: 所有逻辑在 `proxy.py`，无模块化拆分
- **包管理**: 仅用 `uv`，不用 pip/poetry。运行: `uv run proxy.py`
- **Python 版本**: ≥3.14，Docker 中用 3.14
- **中文注释**: 文档和代码注释均为简体中文
- **162 项单元测试**: tests/ 目录，`uv run pytest tests/ -v`
- **无 linter 配置**: 仅有 `.ruff_cache`，未在 pyproject.toml 中配置 ruff 规则

## ANTI-PATTERNS (THIS PROJECT)

- **禁止直接在异步上下文调用 boto3**: boto3 是同步库，必须通过 `_executor` (ThreadPoolExecutor) 卸载
- **禁止向 Bedrock 传递多余 `cache_control` 字段**: Bedrock 仅接受 `{"type": "ephemeral"}`，Claude Code 会多发 `scope` 等字段导致 `ValidationException`，必须经过 `sanitize_cache_control()` 清洗
- **禁止硬编码模型 ID**: 所有映射走 `models.yaml`，通过 `resolve_model()` 解析

## UNIQUE STYLES

- **双认证模式**: `AWS_BEARER_TOKEN_BEDROCK` (Bearer Token, 推荐) 或 IAM 凭证 (Key + Secret)
- **模型名清洗**: 自动剥离 Claude Code 特有的 `[1m]` 长上下文后缀
- **跨区域推理前缀**: 模型 ID 支持 `us.` / `eu.` / `global.` / `apac.` 前缀路由
- **asyncio.Queue 桥接**: 流式响应通过 Queue 实现同步 boto3 → 异步 SSE 的线程安全桥接

## COMMANDS

```bash
# 开发
uv sync                              # 安装依赖
uv run proxy.py --port 4000          # 启动服务

# Docker
docker build -t bedrock-proxy .
docker compose up -d                 # 需先 cp .env.example .env 并填写

# 健康检查
curl http://localhost:4000/health
```

## NOTES

- `models.yaml` 缺失时不会崩溃，仅 WARNING 并使用空映射 (只能用原始 Bedrock ID)
- Bedrock API Key 短期 12h 过期，长期最长 365 天，需注意轮换
- `WORKERS` 环境变量控制线程池大小，高并发场景需调大
- Dockerfile 依赖层与应用层分离，修改 proxy.py 不触发依赖重装
- compose.yaml 将 models.yaml 以只读方式挂载，支持运行时更新映射（需重启容器）
