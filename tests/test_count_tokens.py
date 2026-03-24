"""
测试 POST /v1/messages/count_tokens

覆盖:
- 基本流程: 成功、缺失model、缺失messages、无效JSON
- Payload 构造: 只传允许字段、max_tokens=1、cache_control 清洗
- 可选字段: system、tools、tool_choice 透传
- 错误处理: Bedrock 错误映射
"""

import json

from tests.conftest import make_bedrock_response, make_client_error


class TestCountTokensBasic:
    """基本请求流程"""

    def test_success(self, client, mock_bedrock):
        mock_bedrock.invoke_model.return_value = make_bedrock_response(
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "text", "text": ""}],
                "usage": {"input_tokens": 42, "output_tokens": 1},
            }
        )
        resp = client.post(
            "/v1/messages/count_tokens",
            json={
                "model": "claude-haiku-4-5",
                "messages": [{"role": "user", "content": "hello world"}],
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data == {"input_tokens": 42}

    def test_missing_model(self, client, mock_bedrock):
        resp = client.post(
            "/v1/messages/count_tokens",
            json={"messages": [{"role": "user", "content": "hi"}]},
        )
        assert resp.status_code == 400
        assert resp.json()["error"]["type"] == "invalid_request_error"
        assert "model" in resp.json()["error"]["message"]

    def test_missing_messages(self, client, mock_bedrock):
        resp = client.post(
            "/v1/messages/count_tokens",
            json={"model": "claude-haiku-4-5"},
        )
        assert resp.status_code == 400
        assert resp.json()["error"]["type"] == "invalid_request_error"
        assert "messages" in resp.json()["error"]["message"]

    def test_invalid_json(self, client, mock_bedrock):
        resp = client.post(
            "/v1/messages/count_tokens",
            content=b"not json",
            headers={"Content-Type": "application/json"},
        )
        assert resp.status_code == 400
        assert resp.json()["error"]["type"] == "invalid_request_error"
        assert "JSON" in resp.json()["error"]["message"]


class TestCountTokensPayload:
    """Payload 构造验证"""

    def test_max_tokens_set_to_1(self, client, mock_bedrock):
        mock_bedrock.invoke_model.return_value = make_bedrock_response(
            {"type": "message", "usage": {"input_tokens": 10, "output_tokens": 1}}
        )
        client.post(
            "/v1/messages/count_tokens",
            json={
                "model": "claude-haiku-4-5",
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        body = json.loads(mock_bedrock.invoke_model.call_args[1]["body"])
        assert body["max_tokens"] == 1

    def test_anthropic_version_set(self, client, mock_bedrock):
        mock_bedrock.invoke_model.return_value = make_bedrock_response(
            {"type": "message", "usage": {"input_tokens": 10, "output_tokens": 1}}
        )
        client.post(
            "/v1/messages/count_tokens",
            json={
                "model": "claude-haiku-4-5",
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        body = json.loads(mock_bedrock.invoke_model.call_args[1]["body"])
        assert body["anthropic_version"] == "bedrock-2023-05-31"

    def test_extra_fields_not_passed(self, client, mock_bedrock):
        """max_tokens/temperature/thinking 等非 count_tokens 字段不应传入"""
        mock_bedrock.invoke_model.return_value = make_bedrock_response(
            {"type": "message", "usage": {"input_tokens": 10, "output_tokens": 1}}
        )
        client.post(
            "/v1/messages/count_tokens",
            json={
                "model": "claude-haiku-4-5",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 8192,
                "temperature": 0.7,
                "thinking": {"type": "enabled", "budget_tokens": 5000},
                "top_p": 0.9,
            },
        )
        body = json.loads(mock_bedrock.invoke_model.call_args[1]["body"])
        assert body["max_tokens"] == 1  # 强制为 1，忽略请求中的 8192
        assert "temperature" not in body
        assert "thinking" not in body
        assert "top_p" not in body

    def test_cache_control_sanitized(self, client, mock_bedrock):
        mock_bedrock.invoke_model.return_value = make_bedrock_response(
            {"type": "message", "usage": {"input_tokens": 10, "output_tokens": 1}}
        )
        client.post(
            "/v1/messages/count_tokens",
            json={
                "model": "claude-haiku-4-5",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": "hi",
                                "cache_control": {
                                    "type": "ephemeral",
                                    "scope": "bad",
                                },
                            }
                        ],
                    }
                ],
            },
        )
        body = json.loads(mock_bedrock.invoke_model.call_args[1]["body"])
        cc = body["messages"][0]["content"][0]["cache_control"]
        assert cc == {"type": "ephemeral"}
        assert "scope" not in cc

    def test_model_resolved(self, client, mock_bedrock):
        """模型名应通过 MODEL_MAP 解析"""
        mock_bedrock.invoke_model.return_value = make_bedrock_response(
            {"type": "message", "usage": {"input_tokens": 10, "output_tokens": 1}}
        )
        client.post(
            "/v1/messages/count_tokens",
            json={
                "model": "claude-haiku-4-5",
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        model_id = mock_bedrock.invoke_model.call_args[1]["modelId"]
        assert "anthropic" in model_id  # 应解析为 Bedrock ID


class TestCountTokensOptionalFields:
    """可选字段透传"""

    def _base_body(self, **extra):
        body = {
            "model": "claude-haiku-4-5",
            "messages": [{"role": "user", "content": "hi"}],
        }
        body.update(extra)
        return body

    def _mock_ok(self, mock_bedrock):
        mock_bedrock.invoke_model.return_value = make_bedrock_response(
            {"type": "message", "usage": {"input_tokens": 10, "output_tokens": 1}}
        )

    def test_system_string(self, client, mock_bedrock):
        self._mock_ok(mock_bedrock)
        client.post(
            "/v1/messages/count_tokens",
            json=self._base_body(system="You are helpful."),
        )
        body = json.loads(mock_bedrock.invoke_model.call_args[1]["body"])
        assert body["system"] == "You are helpful."

    def test_system_array(self, client, mock_bedrock):
        self._mock_ok(mock_bedrock)
        system = [{"type": "text", "text": "You are helpful."}]
        client.post(
            "/v1/messages/count_tokens",
            json=self._base_body(system=system),
        )
        body = json.loads(mock_bedrock.invoke_model.call_args[1]["body"])
        assert body["system"] == system

    def test_tools(self, client, mock_bedrock):
        self._mock_ok(mock_bedrock)
        tools = [
            {
                "name": "get_weather",
                "description": "Get weather",
                "input_schema": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            }
        ]
        client.post(
            "/v1/messages/count_tokens",
            json=self._base_body(tools=tools),
        )
        body = json.loads(mock_bedrock.invoke_model.call_args[1]["body"])
        assert body["tools"] == tools

    def test_tool_choice(self, client, mock_bedrock):
        self._mock_ok(mock_bedrock)
        tools = [
            {
                "name": "get_weather",
                "description": "Get weather",
                "input_schema": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                },
            }
        ]
        tc = {"type": "auto"}
        client.post(
            "/v1/messages/count_tokens",
            json=self._base_body(tools=tools, tool_choice=tc),
        )
        body = json.loads(mock_bedrock.invoke_model.call_args[1]["body"])
        assert body["tool_choice"] == tc


class TestCountTokensErrors:
    """错误处理"""

    def test_bedrock_throttling(self, client, mock_bedrock):
        mock_bedrock.invoke_model.side_effect = make_client_error(
            "ThrottlingException", "Too many requests"
        )
        resp = client.post(
            "/v1/messages/count_tokens",
            json={
                "model": "claude-haiku-4-5",
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert resp.status_code == 529
        assert resp.json()["error"]["type"] == "overloaded_error"

    def test_bedrock_access_denied(self, client, mock_bedrock):
        mock_bedrock.invoke_model.side_effect = make_client_error(
            "AccessDeniedException", "denied"
        )
        resp = client.post(
            "/v1/messages/count_tokens",
            json={
                "model": "claude-haiku-4-5",
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert resp.status_code == 403
        assert resp.json()["error"]["type"] == "permission_error"

    def test_bedrock_validation_error(self, client, mock_bedrock):
        mock_bedrock.invoke_model.side_effect = make_client_error(
            "ValidationException", "bad request"
        )
        resp = client.post(
            "/v1/messages/count_tokens",
            json={
                "model": "claude-haiku-4-5",
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert resp.status_code == 400
        assert resp.json()["error"]["type"] == "invalid_request_error"

    def test_usage_missing_returns_zero(self, client, mock_bedrock):
        """Bedrock 响应缺少 usage 字段时返回 0"""
        mock_bedrock.invoke_model.return_value = make_bedrock_response(
            {"type": "message"}
        )
        resp = client.post(
            "/v1/messages/count_tokens",
            json={
                "model": "claude-haiku-4-5",
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert resp.status_code == 200
        assert resp.json() == {"input_tokens": 0}
