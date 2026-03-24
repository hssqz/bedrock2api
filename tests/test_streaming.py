"""
测试 POST /v1/messages 流式分支 + _invoke_sync + _stream_bridge

覆盖:
- 流式 SSE 完整事件链
- 流式 headers
- Thinking / Tool Use 流式事件
- 流式错误处理: ClientError + generic Exception
- _invoke_sync 直接单元测试
- _stream_bridge 异步生成器直接测试
"""

import asyncio
import io
import json
from unittest.mock import MagicMock, patch

import pytest
from botocore.exceptions import ClientError

from tests.conftest import (
    make_bedrock_response,
    make_event_stream,
    simple_msg_body,
)


class TestStreamingBasic:
    """流式基本流程"""

    def _full_sse_chunks(self):
        return [
            {
                "type": "message_start",
                "message": {
                    "id": "msg_001",
                    "type": "message",
                    "role": "assistant",
                    "content": [],
                },
            },
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "text", "text": ""},
            },
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": "Hello!"},
            },
            {"type": "content_block_stop", "index": 0},
            {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn"},
                "usage": {"output_tokens": 5},
            },
            {"type": "message_stop"},
        ]

    def test_streaming_success(self, client, mock_bedrock):
        mock_bedrock.invoke_model_with_response_stream.return_value = {
            "body": make_event_stream(self._full_sse_chunks())
        }
        resp = client.post(
            "/v1/messages", json=simple_msg_body(stream=True)
        )
        assert resp.status_code == 200

        lines = resp.text.strip().split("\n")
        events = [l[7:] for l in lines if l.startswith("event: ")]
        assert "message_start" in events
        assert "content_block_start" in events
        assert "content_block_delta" in events
        assert "content_block_stop" in events
        assert "message_delta" in events
        assert "message_stop" in events

    def test_streaming_content_type(self, client, mock_bedrock):
        mock_bedrock.invoke_model_with_response_stream.return_value = {
            "body": make_event_stream([{"type": "message_stop"}])
        }
        resp = client.post(
            "/v1/messages", json=simple_msg_body(stream=True)
        )
        assert resp.headers["content-type"] == "text/event-stream; charset=utf-8"

    def test_streaming_headers(self, client, mock_bedrock):
        mock_bedrock.invoke_model_with_response_stream.return_value = {
            "body": make_event_stream([{"type": "message_stop"}])
        }
        resp = client.post(
            "/v1/messages", json=simple_msg_body(stream=True)
        )
        assert resp.headers.get("cache-control") == "no-cache"
        assert resp.headers.get("x-accel-buffering") == "no"
        assert "x-request-id" in resp.headers

    def test_stream_not_in_body(self, client, mock_bedrock):
        mock_bedrock.invoke_model_with_response_stream.return_value = {
            "body": make_event_stream([{"type": "message_stop"}])
        }
        client.post("/v1/messages", json=simple_msg_body(stream=True))
        body = json.loads(
            mock_bedrock.invoke_model_with_response_stream.call_args[1]["body"]
        )
        assert "stream" not in body

    def test_streaming_1m_injects_beta(self, client, mock_bedrock):
        """流式 [1m] 同样注入 anthropic_beta"""
        mock_bedrock.invoke_model_with_response_stream.return_value = {
            "body": make_event_stream([{"type": "message_stop"}])
        }
        client.post("/v1/messages", json=simple_msg_body(model="claude-sonnet-4-6[1m]", stream=True))
        body = json.loads(
            mock_bedrock.invoke_model_with_response_stream.call_args[1]["body"]
        )
        assert "anthropic_beta" in body
        assert "context-1m-2025-08-07" in body["anthropic_beta"]

    def test_streaming_no_1m_no_beta(self, client, mock_bedrock):
        """流式无 [1m] 时不注入"""
        mock_bedrock.invoke_model_with_response_stream.return_value = {
            "body": make_event_stream([{"type": "message_stop"}])
        }
        client.post("/v1/messages", json=simple_msg_body(stream=True))
        body = json.loads(
            mock_bedrock.invoke_model_with_response_stream.call_args[1]["body"]
        )
        assert "anthropic_beta" not in body

    def test_streaming_x_request_id(self, client, mock_bedrock):
        mock_bedrock.invoke_model_with_response_stream.return_value = {
            "body": make_event_stream([{"type": "message_stop"}])
        }
        resp = client.post(
            "/v1/messages",
            json=simple_msg_body(stream=True),
            headers={"x-request-id": "stream-id-456"},
        )
        assert resp.headers.get("x-request-id") == "stream-id-456"


class TestStreamingEvents:
    """SSE 事件格式验证"""

    def _parse_sse(self, text):
        """解析 SSE 文本为 (event_type, data) 列表"""
        events = []
        current_event = None
        for line in text.split("\n"):
            if line.startswith("event: "):
                current_event = line[7:]
            elif line.startswith("data: ") and current_event:
                events.append((current_event, json.loads(line[6:])))
                current_event = None
        return events

    def test_message_start_event(self, client, mock_bedrock):
        chunk = {
            "type": "message_start",
            "message": {"id": "msg_001", "type": "message", "role": "assistant", "content": []},
        }
        mock_bedrock.invoke_model_with_response_stream.return_value = {
            "body": make_event_stream([chunk, {"type": "message_stop"}])
        }
        resp = client.post("/v1/messages", json=simple_msg_body(stream=True))
        events = self._parse_sse(resp.text)
        start = [e for e in events if e[0] == "message_start"]
        assert len(start) == 1
        assert start[0][1]["message"]["role"] == "assistant"

    def test_content_block_delta_event(self, client, mock_bedrock):
        chunks = [
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Hi"}},
            {"type": "message_stop"},
        ]
        mock_bedrock.invoke_model_with_response_stream.return_value = {
            "body": make_event_stream(chunks)
        }
        resp = client.post("/v1/messages", json=simple_msg_body(stream=True))
        events = self._parse_sse(resp.text)
        deltas = [e for e in events if e[0] == "content_block_delta"]
        assert len(deltas) >= 1
        assert deltas[0][1]["delta"]["text"] == "Hi"

    def test_message_delta_event(self, client, mock_bedrock):
        chunks = [
            {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 10}},
            {"type": "message_stop"},
        ]
        mock_bedrock.invoke_model_with_response_stream.return_value = {
            "body": make_event_stream(chunks)
        }
        resp = client.post("/v1/messages", json=simple_msg_body(stream=True))
        events = self._parse_sse(resp.text)
        md = [e for e in events if e[0] == "message_delta"]
        assert len(md) == 1
        assert md[0][1]["delta"]["stop_reason"] == "end_turn"


class TestStreamingThinking:
    """Thinking 流式事件"""

    def test_thinking_content_block(self, client, mock_bedrock):
        chunks = [
            {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "Let me think..."}},
            {"type": "content_block_stop", "index": 0},
            {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}},
            {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "Answer"}},
            {"type": "content_block_stop", "index": 1},
            {"type": "message_stop"},
        ]
        mock_bedrock.invoke_model_with_response_stream.return_value = {
            "body": make_event_stream(chunks)
        }
        resp = client.post(
            "/v1/messages",
            json=simple_msg_body(
                model="claude-opus-4-6",
                stream=True,
                thinking={"type": "enabled", "budget_tokens": 10000},
            ),
        )
        assert "thinking_delta" in resp.text


class TestStreamingToolUse:
    """Tool Use 流式事件"""

    def test_tool_use_content_block(self, client, mock_bedrock):
        chunks = [
            {"type": "content_block_start", "index": 0, "content_block": {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {}}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": '{"city": "SF"}'}},
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 15}},
            {"type": "message_stop"},
        ]
        mock_bedrock.invoke_model_with_response_stream.return_value = {
            "body": make_event_stream(chunks)
        }
        resp = client.post(
            "/v1/messages",
            json=simple_msg_body(stream=True, tools=[{"name": "get_weather", "input_schema": {"type": "object"}}]),
        )
        assert "input_json_delta" in resp.text
        assert "tool_use" in resp.text


class TestStreamingErrors:
    """流式错误处理"""

    def test_client_error_becomes_sse_event(self, client, mock_bedrock):
        mock_bedrock.invoke_model_with_response_stream.side_effect = ClientError(
            {"Error": {"Code": "AccessDeniedException", "Message": "no permission"}},
            "InvokeModelWithResponseStream",
        )
        resp = client.post("/v1/messages", json=simple_msg_body(stream=True))
        assert resp.status_code == 200  # SSE 始终返回 200
        assert "event: error" in resp.text
        assert "permission_error" in resp.text

    def test_throttling_stream_error(self, client, mock_bedrock):
        mock_bedrock.invoke_model_with_response_stream.side_effect = ClientError(
            {"Error": {"Code": "ThrottlingException", "Message": "too fast"}},
            "InvokeModelWithResponseStream",
        )
        resp = client.post("/v1/messages", json=simple_msg_body(stream=True))
        assert "overloaded_error" in resp.text


class TestInvokeSync:
    """直接测试 _invoke_sync"""

    def test_invoke_sync_success(self):
        from proxy import _invoke_sync

        mock_client = MagicMock()
        expected = {"type": "message", "content": [{"type": "text", "text": "ok"}]}
        mock_client.invoke_model.return_value = {
            "body": io.BytesIO(json.dumps(expected).encode())
        }
        result = _invoke_sync(mock_client, "model-id", {"messages": []})
        assert result == expected

    def test_invoke_sync_passes_params(self):
        from proxy import _invoke_sync

        mock_client = MagicMock()
        mock_client.invoke_model.return_value = {
            "body": io.BytesIO(b'{"type":"message"}')
        }
        _invoke_sync(mock_client, "us.anthropic.claude-v1", {"messages": [], "max_tokens": 100})
        call_kwargs = mock_client.invoke_model.call_args[1]
        assert call_kwargs["modelId"] == "us.anthropic.claude-v1"
        assert call_kwargs["contentType"] == "application/json"
        assert call_kwargs["accept"] == "application/json"
        body = json.loads(call_kwargs["body"])
        assert body["max_tokens"] == 100


class TestStreamBridgeDirect:
    """直接异步测试 _stream_bridge"""

    @pytest.mark.asyncio
    async def test_stream_bridge_yields_all_events(self):
        from proxy import _stream_bridge

        chunks = [
            {"type": "message_start", "message": {"id": "m1"}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Hi"}},
            {"type": "message_stop"},
        ]
        mock_client = MagicMock()
        mock_client.invoke_model_with_response_stream.return_value = {
            "body": make_event_stream(chunks)
        }
        collected = []
        async for sse_line in _stream_bridge(mock_client, "model", {"messages": []}):
            collected.append(sse_line)
        assert len(collected) == 3
        assert "message_start" in collected[0]
        assert "message_stop" in collected[2]

    @pytest.mark.asyncio
    async def test_stream_bridge_client_error(self):
        from proxy import _stream_bridge

        mock_client = MagicMock()
        mock_client.invoke_model_with_response_stream.side_effect = ClientError(
            {"Error": {"Code": "ThrottlingException", "Message": "slow"}},
            "InvokeModelWithResponseStream",
        )
        collected = []
        async for sse_line in _stream_bridge(mock_client, "model", {"messages": []}):
            collected.append(sse_line)
        assert len(collected) == 1
        assert "error" in collected[0]
        assert "overloaded_error" in collected[0]

    @pytest.mark.asyncio
    async def test_stream_bridge_generic_error(self):
        from proxy import _stream_bridge

        mock_client = MagicMock()
        mock_client.invoke_model_with_response_stream.side_effect = RuntimeError("boom")
        collected = []
        async for sse_line in _stream_bridge(mock_client, "model", {"messages": []}):
            collected.append(sse_line)
        assert len(collected) == 1
        assert "api_error" in collected[0]
        assert "boom" in collected[0]
