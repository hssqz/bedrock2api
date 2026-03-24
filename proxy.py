#!/usr/bin/env python3
"""
[INPUT]: 依赖 boto3 的 bedrock-runtime 客户端，fastapi 构建 API 路由，yaml 解析模型映射，环境变量控制认证与配置
[OUTPUT]: 对外提供 FastAPI 应用 app，实现 Anthropic 兼容的 /v1/messages、/v1/messages/count_tokens、/v1/models、/health 接口
[POS]: bedrock-proxy 项目的核心业务逻辑文件，单文件架构，作为 AWS Bedrock 与标准 Anthropic API 之间的代理桥接
[PROTOCOL]: 变更时更新此头部，然后检查 CLAUDE.md
"""

"""
Lightweight Bedrock → Anthropic API Proxy

支持两种 AWS 认证方式:
  1. Bedrock API Key (推荐): 设置 AWS_BEARER_TOKEN_BEDROCK
  2. IAM 凭证: 设置 AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY

用法:
  uv run proxy.py --port 4000

环境变量:
  AWS_BEARER_TOKEN_BEDROCK — Bedrock API Key (Bearer Token, 推荐)
  AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY — IAM 凭证 (备选)
  AWS_REGION / AWS_DEFAULT_REGION — AWS 区域 (默认 us-east-1)
  MODELS_FILE  — 模型映射 YAML 路径 (默认 ./models.yaml)
  API_KEY      — 可选，校验请求 x-api-key
  PORT / HOST  — 监听端口/地址
  WORKERS      — boto3 线程池大小 (默认 10)
"""

import json, os, argparse, asyncio, uuid, logging
from pathlib import Path
from contextlib import asynccontextmanager
from concurrent.futures import ThreadPoolExecutor

import yaml
from fastapi import FastAPI, Request, Response
from fastapi.responses import StreamingResponse, JSONResponse
import boto3
import botocore
from botocore.config import Config as BotoConfig
from botocore.exceptions import ClientError, BotoCoreError
import uvicorn

logger = logging.getLogger("bedrock-proxy")

# ── 线程池 (boto3 是同步的，需要卸载到线程) ─────────────
_executor = ThreadPoolExecutor(max_workers=int(os.environ.get("WORKERS", "10")))

# ── Bedrock Client 缓存 ──────────────────────────────
_clients: dict = {}
_boto_config = BotoConfig(
    read_timeout=300,
    connect_timeout=10,
    retries={"max_attempts": 2, "mode": "adaptive"},
)


def _get_region() -> str:
    return os.environ.get(
        "AWS_REGION", os.environ.get("AWS_DEFAULT_REGION", "us-east-1")
    )


def get_client(region: str = None):
    region = region or _get_region()
    if region not in _clients:
        bearer = os.environ.get("AWS_BEARER_TOKEN_BEDROCK")
        if bearer:
            # Bearer Token 认证: 禁用 SigV4，通过事件钩子注入 Authorization 头
            config = BotoConfig(
                read_timeout=_boto_config.read_timeout,
                connect_timeout=_boto_config.connect_timeout,
                retries=_boto_config.retries,
                signature_version=botocore.UNSIGNED,
            )
            client = boto3.client(
                "bedrock-runtime", region_name=region, config=config,
            )
            _token = bearer  # 闭包捕获
            client.meta.events.register(
                "before-send.bedrock-runtime.*",
                lambda request, **kw: request.headers.update(
                    {"Authorization": f"Bearer {_token}"}
                ),
            )
        else:
            # IAM 凭证认证: 标准 SigV4 签名
            client = boto3.client(
                "bedrock-runtime", region_name=region, config=_boto_config,
            )
        _clients[region] = client
    return _clients[region]


# ── Model Mapping (YAML) ─────────────────────────────
def load_models(path: str = None) -> dict:
    path = path or os.environ.get("MODELS_FILE", "./models.yaml")
    p = Path(path)
    if not p.exists():
        logger.warning(f"models file not found: {p}, using empty mapping")
        return {}
    with open(p) as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(
            f"models.yaml must be a flat key-value mapping, got {type(data)}"
        )
    return data


MODEL_MAP = load_models()


def resolve_model(model: str) -> str:
    """解析模型名 → Bedrock Model ID"""
    # 剥离 [1m] 长上下文后缀 (Claude Code 特有)
    clean = model.replace("[1m]", "").strip()
    return MODEL_MAP.get(clean, clean)


# ── Cache Control 清洗 ────────────────────────────────
# Bedrock 只接受 cache_control: { type: "ephemeral" }
# Claude Code v2.1.38+ 会多发 "scope" 等字段 → ValidationException
def sanitize_cache_control(obj):
    if not isinstance(obj, (dict, list)):
        return obj
    if isinstance(obj, list):
        for item in obj:
            sanitize_cache_control(item)
        return obj
    if "cache_control" in obj and isinstance(obj["cache_control"], dict):
        obj["cache_control"] = {"type": obj["cache_control"].get("type", "ephemeral")}
    for v in obj.values():
        if isinstance(v, (dict, list)):
            sanitize_cache_control(v)
    return obj


# ── Request Conversion ────────────────────────────────
PASSTHROUGH_KEYS = [
    "messages",
    "system",
    "max_tokens",
    "temperature",
    "top_p",
    "top_k",
    "stop_sequences",
    "tools",
    "tool_choice",
    "metadata",
    "thinking",
]

COUNT_TOKENS_KEYS = ["messages", "system", "tools", "tool_choice"]


def to_bedrock_payload(body: dict) -> dict:
    payload = {"anthropic_version": "bedrock-2023-05-31"}
    for key in PASSTHROUGH_KEYS:
        if key in body:
            payload[key] = body[key]
    payload.setdefault("max_tokens", 4096)
    sanitize_cache_control(payload)
    return payload


# ── Error Mapping (Bedrock → Anthropic) ───────────────
_ERROR_MAP = {
    "ThrottlingException": (529, "overloaded_error"),
    "ServiceQuotaExceededException": (529, "overloaded_error"),
    "ModelTimeoutException": (408, "timeout_error"),
    "ModelNotReadyException": (529, "overloaded_error"),
    "ValidationException": (400, "invalid_request_error"),
    "AccessDeniedException": (403, "permission_error"),
    "ResourceNotFoundException": (404, "not_found_error"),
    "ModelStreamErrorException": (500, "api_error"),
    "ModelErrorException": (500, "api_error"),
    "InternalServerException": (500, "api_error"),
}


def _error_response(status: int, error_type: str, message: str) -> JSONResponse:
    return JSONResponse(
        status_code=status,
        content={
            "type": "error",
            "error": {"type": error_type, "message": message},
        },
    )


def _bedrock_error_to_response(e: ClientError) -> JSONResponse:
    code = e.response["Error"]["Code"]
    message = e.response["Error"].get("Message", str(e))
    status, error_type = _ERROR_MAP.get(code, (500, "api_error"))
    return _error_response(status, error_type, message)


def _bedrock_error_to_event(e: ClientError) -> dict:
    code = e.response["Error"]["Code"]
    message = e.response["Error"].get("Message", str(e))
    _, error_type = _ERROR_MAP.get(code, (500, "api_error"))
    return {
        "type": "error",
        "error": {"type": error_type, "message": message},
    }


# ── Lifespan ──────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    region = _get_region()
    bearer = os.environ.get("AWS_BEARER_TOKEN_BEDROCK")
    auth_mode = "Bedrock API Key (Bearer Token)" if bearer else "IAM Credentials"

    logger.info(f"🚀 Bedrock proxy starting")
    logger.info(f"📦 {len(MODEL_MAP)} models mapped")
    logger.info(f"🌎 Region: {region}")
    logger.info(f"🔑 Auth: {auth_mode}")
    if EXPECTED_KEY:
        logger.info("🔐 Proxy API key auth enabled")

    yield

    _executor.shutdown(wait=False)
    logger.info("Proxy shutdown")


app = FastAPI(title="Bedrock Proxy", lifespan=lifespan)


# ── Auth Middleware ────────────────────────────────────
EXPECTED_KEY = os.environ.get("API_KEY")


@app.middleware("http")
async def check_api_key(request: Request, call_next):
    if EXPECTED_KEY and request.url.path.startswith("/v1/"):
        key = (
            request.headers.get("x-api-key")
            or request.headers.get("authorization", "").removeprefix("Bearer ").strip()
        )
        if key != EXPECTED_KEY:
            return _error_response(401, "authentication_error", "invalid api key")
    return await call_next(request)


# ── Endpoints ─────────────────────────────────────────
@app.post("/v1/messages")
async def messages(request: Request):
    request_id = request.headers.get("x-request-id") or str(uuid.uuid4())
    extra_headers = {"x-request-id": request_id}

    # 解析 JSON body
    try:
        body = await request.json()
    except Exception:
        return _error_response(400, "invalid_request_error", "invalid JSON body")

    # model 字段
    model_name = body.pop("model", None)
    if not model_name:
        return _error_response(400, "invalid_request_error", "model is required")

    # 检测 [1m] 长上下文后缀 → 注入 anthropic_beta
    is_long_context = "[1m]" in model_name if model_name else False
    bedrock_model = resolve_model(model_name)
    stream = body.get("stream", False)
    client = get_client()
    payload = to_bedrock_payload(body)

    # Bedrock 1M 上下文需要 anthropic_beta 头 (同一模型 ID，不同的 beta 标志)
    if is_long_context:
        betas = payload.get("anthropic_beta", [])
        if "context-1m-2025-08-07" not in betas:
            betas.append("context-1m-2025-08-07")
        payload["anthropic_beta"] = betas

    if stream:
        return StreamingResponse(
            _stream_bridge(client, bedrock_model, payload),
            media_type="text/event-stream",
            headers={
                **extra_headers,
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    # 非流式: 卸载到线程池
    try:
        result = await asyncio.get_running_loop().run_in_executor(
            _executor,
            lambda: _invoke_sync(client, bedrock_model, payload),
        )
    except ClientError as e:
        resp = _bedrock_error_to_response(e)
        resp.headers["x-request-id"] = request_id
        return resp
    except BotoCoreError as e:
        resp = _error_response(500, "api_error", str(e))
        resp.headers["x-request-id"] = request_id
        return resp

    return Response(
        content=json.dumps(result),
        media_type="application/json",
        headers=extra_headers,
    )


def _invoke_sync(client, model_id: str, payload: dict) -> dict:
    """同步 boto3 调用 — 在线程池中执行"""
    resp = client.invoke_model(
        modelId=model_id,
        body=json.dumps(payload),
        contentType="application/json",
        accept="application/json",
    )
    return json.loads(resp["body"].read())


async def _stream_bridge(client, model_id: str, payload: dict):
    """同步 boto3 EventStream → 异步 SSE (通过 asyncio.Queue 桥接)"""
    queue: asyncio.Queue = asyncio.Queue()
    loop = asyncio.get_running_loop()

    def _worker():
        try:
            resp = client.invoke_model_with_response_stream(
                modelId=model_id,
                body=json.dumps(payload),
                contentType="application/json",
                accept="application/json",
            )
            for event in resp["body"]:
                chunk = event.get("chunk")
                if chunk:
                    data = json.loads(chunk["bytes"].decode("utf-8"))
                    loop.call_soon_threadsafe(queue.put_nowait, data)
        except ClientError as e:
            loop.call_soon_threadsafe(queue.put_nowait, _bedrock_error_to_event(e))
        except Exception as e:
            loop.call_soon_threadsafe(
                queue.put_nowait,
                {"type": "error", "error": {"type": "api_error", "message": str(e)}},
            )
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, None)

    _executor.submit(_worker)

    while True:
        data = await queue.get()
        if data is None:
            break
        event_type = data.get("type", "unknown")
        yield f"event: {event_type}\ndata: {json.dumps(data)}\n\n"


# ── Token Counting ────────────────────────────────────
def _count_tokens_payload(body: dict) -> dict:
    """构造 count_tokens 专用 payload: 只传允许字段 + max_tokens=1"""
    payload = {"anthropic_version": "bedrock-2023-05-31", "max_tokens": 1}
    for key in COUNT_TOKENS_KEYS:
        if key in body:
            payload[key] = body[key]
    sanitize_cache_control(payload)
    return payload


@app.post("/v1/messages/count_tokens")
async def count_tokens(request: Request):
    """Token counting — 通过 max_tokens=1 调用模型获取准确的 input_tokens"""
    try:
        body = await request.json()
    except Exception:
        return _error_response(400, "invalid_request_error", "invalid JSON body")

    model_name = body.get("model")
    if not model_name:
        return _error_response(400, "invalid_request_error", "model is required")
    if "messages" not in body:
        return _error_response(400, "invalid_request_error", "messages is required")

    bedrock_model = resolve_model(model_name)
    client = get_client()
    payload = _count_tokens_payload(body)

    try:
        result = await asyncio.get_running_loop().run_in_executor(
            _executor,
            lambda: _invoke_sync(client, bedrock_model, payload),
        )
    except ClientError as e:
        return _bedrock_error_to_response(e)
    except BotoCoreError as e:
        return _error_response(500, "api_error", str(e))

    input_tokens = result.get("usage", {}).get("input_tokens", 0)
    return {"input_tokens": input_tokens}


# ── Models ────────────────────────────────────────────
def _model_display_name(model_id: str) -> str:
    """模型 ID → 可读名称 (e.g. claude-opus-4-6 → Claude Opus 4 6)"""
    return model_id.replace("-", " ").title()


@app.get("/v1/models")
async def list_models():
    models = list(MODEL_MAP.keys())
    data = [
        {
            "id": name,
            "type": "model",
            "display_name": _model_display_name(name),
            "created_at": "2025-01-01T00:00:00Z",
        }
        for name in models
    ]
    return {
        "data": data,
        "has_more": False,
        "first_id": models[0] if models else None,
        "last_id": models[-1] if models else None,
    }


@app.get("/health")
async def health():
    bearer = os.environ.get("AWS_BEARER_TOKEN_BEDROCK")
    return {
        "status": "ok",
        "models": len(MODEL_MAP),
        "auth_mode": "bearer_token" if bearer else "iam_credentials",
        "region": _get_region(),
    }


# ── Main ──────────────────────────────────────────────
if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    parser = argparse.ArgumentParser(description="Bedrock → Anthropic API Proxy")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "4000")))
    parser.add_argument("--host", type=str, default=os.environ.get("HOST", "0.0.0.0"))
    parser.add_argument("--models", type=str, default=None, help="Path to models.yaml")
    args = parser.parse_args()

    if args.models:
        MODEL_MAP = load_models(args.models)  # noqa: F841

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
