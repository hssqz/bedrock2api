"""
共享 Fixtures — bedrock-proxy 单元测试

提供 mock boto3 client、FastAPI TestClient 以及辅助构造函数。
"""

import io
import json
from unittest.mock import MagicMock, patch

import pytest
from botocore.exceptions import ClientError
from fastapi.testclient import TestClient


# ── autouse: 每个测试前后清空 boto3 client 缓存 ──────────
@pytest.fixture(autouse=True)
def _clear_client_cache():
    import proxy

    proxy._clients.clear()
    yield
    proxy._clients.clear()


# ── Mock boto3 bedrock-runtime client ────────────────────
@pytest.fixture
def mock_bedrock():
    mock_client = MagicMock()
    with patch("proxy.get_client", return_value=mock_client):
        yield mock_client


# ── FastAPI TestClient ───────────────────────────────────
@pytest.fixture
def client():
    from proxy import app

    return TestClient(app, raise_server_exceptions=False)


# ── 辅助函数 ─────────────────────────────────────────────
def make_bedrock_response(data: dict) -> dict:
    """构造 boto3 invoke_model 返回值"""
    return {"body": io.BytesIO(json.dumps(data).encode())}


def make_event_stream(chunks: list[dict]) -> list[dict]:
    """构造 mock EventStream (invoke_model_with_response_stream 返回值中的 body)"""
    return [{"chunk": {"bytes": json.dumps(c).encode("utf-8")}} for c in chunks]


def make_client_error(code: str, message: str = "error") -> ClientError:
    """构造 botocore ClientError"""
    return ClientError(
        {"Error": {"Code": code, "Message": message}},
        "InvokeModel",
    )


def simple_msg_body(model: str = "claude-haiku-4-5", **extra) -> dict:
    """构造最简 /v1/messages 请求体"""
    body = {
        "model": model,
        "max_tokens": 100,
        "messages": [{"role": "user", "content": "hi"}],
    }
    body.update(extra)
    return body


def simple_bedrock_ok() -> dict:
    """构造最简 Bedrock 成功响应"""
    return {
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "content": [{"type": "text", "text": "Hello!"}],
        "model": "claude-haiku-4-5",
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 10, "output_tokens": 5},
    }
