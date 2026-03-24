"""
测试 POST /v1/messages — 非流式分支

覆盖:
- 基本流程: 成功、缺失model、无效JSON、x-request-id
- Claude 4.5/4.6 Features: thinking, tool use, vision, system prompt, sampling
- 错误处理: Bedrock 错误映射
- Cache control 清洗
"""

import json
from unittest.mock import patch

from tests.conftest import make_bedrock_response, simple_bedrock_ok, simple_msg_body


class TestMessagesBasic:
    """基本请求流程"""

    def test_missing_model(self, client, mock_bedrock):
        resp = client.post(
            "/v1/messages",
            json={"max_tokens": 100, "messages": [{"role": "user", "content": "hi"}]},
        )
        assert resp.status_code == 400
        data = resp.json()
        assert data["type"] == "error"
        assert data["error"]["type"] == "invalid_request_error"
        assert "model" in data["error"]["message"]

    def test_invalid_json(self, client, mock_bedrock):
        resp = client.post(
            "/v1/messages",
            content=b"not json",
            headers={"Content-Type": "application/json"},
        )
        assert resp.status_code == 400
        assert resp.json()["error"]["type"] == "invalid_request_error"
        assert "JSON" in resp.json()["error"]["message"]

    def test_non_streaming_success(self, client, mock_bedrock):
        mock_bedrock.invoke_model.return_value = make_bedrock_response(
            simple_bedrock_ok()
        )
        resp = client.post("/v1/messages", json=simple_msg_body())
        assert resp.status_code == 200
        data = resp.json()
        assert data["type"] == "message"
        assert data["content"][0]["text"] == "Hello!"

    def test_x_request_id_generated(self, client, mock_bedrock):
        mock_bedrock.invoke_model.return_value = make_bedrock_response(
            {"type": "message"}
        )
        resp = client.post("/v1/messages", json=simple_msg_body())
        rid = resp.headers.get("x-request-id")
        assert rid is not None
        assert len(rid) == 36  # UUID 格式

    def test_x_request_id_echo(self, client, mock_bedrock):
        mock_bedrock.invoke_model.return_value = make_bedrock_response(
            {"type": "message"}
        )
        resp = client.post(
            "/v1/messages",
            json=simple_msg_body(),
            headers={"x-request-id": "my-custom-id-123"},
        )
        assert resp.headers.get("x-request-id") == "my-custom-id-123"

    def test_anthropic_version_set(self, client, mock_bedrock):
        mock_bedrock.invoke_model.return_value = make_bedrock_response(
            {"type": "message"}
        )
        client.post("/v1/messages", json=simple_msg_body())
        body = json.loads(mock_bedrock.invoke_model.call_args[1]["body"])
        assert body["anthropic_version"] == "bedrock-2023-05-31"

    def test_stream_field_not_in_body(self, client, mock_bedrock):
        mock_bedrock.invoke_model.return_value = make_bedrock_response(
            {"type": "message"}
        )
        client.post("/v1/messages", json=simple_msg_body())
        body = json.loads(mock_bedrock.invoke_model.call_args[1]["body"])
        assert "stream" not in body

    def test_model_1m_suffix_stripped(self, client, mock_bedrock):
        mock_bedrock.invoke_model.return_value = make_bedrock_response(
            {"type": "message"}
        )
        client.post("/v1/messages", json=simple_msg_body(model="claude-haiku-4-5[1m]"))
        model_id = mock_bedrock.invoke_model.call_args[1]["modelId"]
        assert "[1m]" not in model_id

    def test_1m_injects_anthropic_beta(self, client, mock_bedrock):
        """[1m] 后缀触发 anthropic_beta 注入"""
        mock_bedrock.invoke_model.return_value = make_bedrock_response(
            {"type": "message"}
        )
        client.post("/v1/messages", json=simple_msg_body(model="claude-sonnet-4-6[1m]"))
        body = json.loads(mock_bedrock.invoke_model.call_args[1]["body"])
        assert "anthropic_beta" in body
        assert "context-1m-2025-08-07" in body["anthropic_beta"]

    def test_1m_no_duplicate_beta(self, client, mock_bedrock):
        """多次 [1m] 不重复注入"""
        mock_bedrock.invoke_model.return_value = make_bedrock_response(
            {"type": "message"}
        )
        client.post("/v1/messages", json=simple_msg_body(model="claude-opus-4-6[1m]"))
        body = json.loads(mock_bedrock.invoke_model.call_args[1]["body"])
        assert body["anthropic_beta"].count("context-1m-2025-08-07") == 1

    def test_no_1m_no_beta(self, client, mock_bedrock):
        """无 [1m] 时不注入 anthropic_beta"""
        mock_bedrock.invoke_model.return_value = make_bedrock_response(
            {"type": "message"}
        )
        client.post("/v1/messages", json=simple_msg_body(model="claude-sonnet-4-6"))
        body = json.loads(mock_bedrock.invoke_model.call_args[1]["body"])
        assert "anthropic_beta" not in body

    def test_1m_all_supported_models(self, client, mock_bedrock):
        """Claude 4.6/4.5 全系列 [1m] 支持"""
        models_1m = [
            "claude-opus-4-6[1m]", "claude-sonnet-4-6[1m]",
            "claude-opus-4-5[1m]", "claude-sonnet-4-5[1m]", "claude-haiku-4-5[1m]",
        ]
        for model in models_1m:
            mock_bedrock.invoke_model.return_value = make_bedrock_response({"type": "message"})
            client.post("/v1/messages", json=simple_msg_body(model=model))
            kw = mock_bedrock.invoke_model.call_args[1]
            assert "[1m]" not in kw["modelId"], f"{model}: [1m] leaked to modelId"
            body = json.loads(kw["body"])
            assert "context-1m-2025-08-07" in body["anthropic_beta"], f"{model}: missing beta"


class TestMessagesThinking:
    """Extended Thinking 特性"""

    def test_thinking_enabled(self, client, mock_bedrock):
        bedrock_resp = {
            "id": "msg_t",
            "type": "message",
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "Let me think..."},
                {"type": "text", "text": "Answer"},
            ],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 10, "output_tokens": 20},
        }
        mock_bedrock.invoke_model.return_value = make_bedrock_response(bedrock_resp)
        resp = client.post(
            "/v1/messages",
            json=simple_msg_body(
                model="claude-sonnet-4-6",
                thinking={"type": "enabled", "budget_tokens": 5000},
            ),
        )
        assert resp.status_code == 200
        body = json.loads(mock_bedrock.invoke_model.call_args[1]["body"])
        assert body["thinking"] == {"type": "enabled", "budget_tokens": 5000}

    def test_thinking_budget_tokens(self, client, mock_bedrock):
        mock_bedrock.invoke_model.return_value = make_bedrock_response(
            {"type": "message"}
        )
        client.post(
            "/v1/messages",
            json=simple_msg_body(
                model="claude-opus-4-6",
                max_tokens=20000,
                thinking={"type": "enabled", "budget_tokens": 16000},
            ),
        )
        body = json.loads(mock_bedrock.invoke_model.call_args[1]["body"])
        assert body["thinking"]["budget_tokens"] == 16000


class TestMessagesToolUse:
    """Tool Use 特性"""

    def _tools(self):
        return [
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

    def test_tools_passthrough(self, client, mock_bedrock):
        mock_bedrock.invoke_model.return_value = make_bedrock_response(
            {"type": "message"}
        )
        client.post(
            "/v1/messages",
            json=simple_msg_body(tools=self._tools()),
        )
        body = json.loads(mock_bedrock.invoke_model.call_args[1]["body"])
        assert body["tools"] == self._tools()

    def test_tool_choice_auto(self, client, mock_bedrock):
        mock_bedrock.invoke_model.return_value = make_bedrock_response(
            {"type": "message"}
        )
        client.post(
            "/v1/messages",
            json=simple_msg_body(
                tools=self._tools(), tool_choice={"type": "auto"}
            ),
        )
        body = json.loads(mock_bedrock.invoke_model.call_args[1]["body"])
        assert body["tool_choice"] == {"type": "auto"}

    def test_tool_choice_any(self, client, mock_bedrock):
        mock_bedrock.invoke_model.return_value = make_bedrock_response(
            {"type": "message"}
        )
        client.post(
            "/v1/messages",
            json=simple_msg_body(
                tools=self._tools(), tool_choice={"type": "any"}
            ),
        )
        body = json.loads(mock_bedrock.invoke_model.call_args[1]["body"])
        assert body["tool_choice"] == {"type": "any"}

    def test_tool_choice_specific(self, client, mock_bedrock):
        mock_bedrock.invoke_model.return_value = make_bedrock_response(
            {"type": "message"}
        )
        tc = {"type": "tool", "name": "get_weather"}
        client.post(
            "/v1/messages",
            json=simple_msg_body(tools=self._tools(), tool_choice=tc),
        )
        body = json.loads(mock_bedrock.invoke_model.call_args[1]["body"])
        assert body["tool_choice"] == tc

    def test_tool_result_message(self, client, mock_bedrock):
        mock_bedrock.invoke_model.return_value = make_bedrock_response(
            {"type": "message"}
        )
        messages = [
            {"role": "user", "content": "What's the weather?"},
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "toolu_123",
                        "name": "get_weather",
                        "input": {"city": "SF"},
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_123",
                        "content": "72°F and sunny",
                    }
                ],
            },
        ]
        client.post(
            "/v1/messages",
            json={"model": "claude-haiku-4-5", "max_tokens": 100, "messages": messages},
        )
        body = json.loads(mock_bedrock.invoke_model.call_args[1]["body"])
        assert body["messages"][2]["content"][0]["type"] == "tool_result"


class TestMessagesVision:
    """Vision / Image 特性"""

    def test_image_base64(self, client, mock_bedrock):
        mock_bedrock.invoke_model.return_value = make_bedrock_response(
            {"type": "message"}
        )
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": "iVBOR...",
                        },
                    },
                    {"type": "text", "text": "What is this?"},
                ],
            }
        ]
        client.post(
            "/v1/messages",
            json={"model": "claude-opus-4-6", "max_tokens": 100, "messages": messages},
        )
        body = json.loads(mock_bedrock.invoke_model.call_args[1]["body"])
        assert body["messages"][0]["content"][0]["type"] == "image"
        assert body["messages"][0]["content"][0]["source"]["type"] == "base64"

    def test_image_url(self, client, mock_bedrock):
        mock_bedrock.invoke_model.return_value = make_bedrock_response(
            {"type": "message"}
        )
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {"type": "url", "url": "https://example.com/img.png"},
                    },
                    {"type": "text", "text": "Describe."},
                ],
            }
        ]
        client.post(
            "/v1/messages",
            json={"model": "claude-opus-4-5", "max_tokens": 100, "messages": messages},
        )
        body = json.loads(mock_bedrock.invoke_model.call_args[1]["body"])
        assert body["messages"][0]["content"][0]["source"]["type"] == "url"

    def test_mixed_text_image(self, client, mock_bedrock):
        mock_bedrock.invoke_model.return_value = make_bedrock_response(
            {"type": "message"}
        )
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Look at this:"},
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/jpeg",
                            "data": "/9j...",
                        },
                    },
                    {"type": "text", "text": "What do you see?"},
                ],
            }
        ]
        client.post(
            "/v1/messages",
            json={"model": "claude-sonnet-4-5", "max_tokens": 100, "messages": messages},
        )
        body = json.loads(mock_bedrock.invoke_model.call_args[1]["body"])
        content = body["messages"][0]["content"]
        assert len(content) == 3
        assert content[0]["type"] == "text"
        assert content[1]["type"] == "image"
        assert content[2]["type"] == "text"


class TestMessagesSystemAndSampling:
    """System Prompt + Sampling 参数"""

    def test_system_string(self, client, mock_bedrock):
        mock_bedrock.invoke_model.return_value = make_bedrock_response(
            {"type": "message"}
        )
        client.post(
            "/v1/messages",
            json=simple_msg_body(system="You are helpful."),
        )
        body = json.loads(mock_bedrock.invoke_model.call_args[1]["body"])
        assert body["system"] == "You are helpful."

    def test_system_array(self, client, mock_bedrock):
        mock_bedrock.invoke_model.return_value = make_bedrock_response(
            {"type": "message"}
        )
        system = [
            {
                "type": "text",
                "text": "You are helpful.",
                "cache_control": {"type": "ephemeral"},
            }
        ]
        client.post("/v1/messages", json=simple_msg_body(system=system))
        body = json.loads(mock_bedrock.invoke_model.call_args[1]["body"])
        assert body["system"][0]["text"] == "You are helpful."

    def test_temperature(self, client, mock_bedrock):
        mock_bedrock.invoke_model.return_value = make_bedrock_response(
            {"type": "message"}
        )
        client.post("/v1/messages", json=simple_msg_body(temperature=0.7))
        body = json.loads(mock_bedrock.invoke_model.call_args[1]["body"])
        assert body["temperature"] == 0.7

    def test_top_p(self, client, mock_bedrock):
        mock_bedrock.invoke_model.return_value = make_bedrock_response(
            {"type": "message"}
        )
        client.post("/v1/messages", json=simple_msg_body(top_p=0.9))
        body = json.loads(mock_bedrock.invoke_model.call_args[1]["body"])
        assert body["top_p"] == 0.9

    def test_top_k(self, client, mock_bedrock):
        mock_bedrock.invoke_model.return_value = make_bedrock_response(
            {"type": "message"}
        )
        client.post("/v1/messages", json=simple_msg_body(top_k=40))
        body = json.loads(mock_bedrock.invoke_model.call_args[1]["body"])
        assert body["top_k"] == 40

    def test_stop_sequences(self, client, mock_bedrock):
        mock_bedrock.invoke_model.return_value = make_bedrock_response(
            {"type": "message"}
        )
        seqs = ["STOP", "\n\nHuman:"]
        client.post("/v1/messages", json=simple_msg_body(stop_sequences=seqs))
        body = json.loads(mock_bedrock.invoke_model.call_args[1]["body"])
        assert body["stop_sequences"] == seqs

    def test_metadata(self, client, mock_bedrock):
        mock_bedrock.invoke_model.return_value = make_bedrock_response(
            {"type": "message"}
        )
        meta = {"user_id": "user-abc-123"}
        client.post("/v1/messages", json=simple_msg_body(metadata=meta))
        body = json.loads(mock_bedrock.invoke_model.call_args[1]["body"])
        assert body["metadata"] == meta


class TestMessagesErrors:
    """错误处理"""

    def test_bedrock_throttling_error(self, client, mock_bedrock):
        from botocore.exceptions import ClientError

        mock_bedrock.invoke_model.side_effect = ClientError(
            {"Error": {"Code": "ThrottlingException", "Message": "Too many"}},
            "InvokeModel",
        )
        resp = client.post("/v1/messages", json=simple_msg_body())
        assert resp.status_code == 529
        assert resp.json()["error"]["type"] == "overloaded_error"

    def test_bedrock_access_denied(self, client, mock_bedrock):
        from botocore.exceptions import ClientError

        mock_bedrock.invoke_model.side_effect = ClientError(
            {"Error": {"Code": "AccessDeniedException", "Message": "denied"}},
            "InvokeModel",
        )
        resp = client.post("/v1/messages", json=simple_msg_body())
        assert resp.status_code == 403

    def test_error_includes_x_request_id(self, client, mock_bedrock):
        from botocore.exceptions import ClientError

        mock_bedrock.invoke_model.side_effect = ClientError(
            {"Error": {"Code": "ThrottlingException", "Message": "err"}},
            "InvokeModel",
        )
        resp = client.post("/v1/messages", json=simple_msg_body())
        assert "x-request-id" in resp.headers

    def test_cache_control_sanitized(self, client, mock_bedrock):
        mock_bedrock.invoke_model.return_value = make_bedrock_response(
            {"type": "message"}
        )
        body = simple_msg_body()
        body["messages"] = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "hi",
                        "cache_control": {"type": "ephemeral", "scope": "bad"},
                    }
                ],
            }
        ]
        client.post("/v1/messages", json=body)
        sent = json.loads(mock_bedrock.invoke_model.call_args[1]["body"])
        cc = sent["messages"][0]["content"][0]["cache_control"]
        assert cc == {"type": "ephemeral"}
        assert "scope" not in cc
