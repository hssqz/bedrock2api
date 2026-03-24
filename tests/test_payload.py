"""
测试 sanitize_cache_control() 和 to_bedrock_payload()

覆盖:
- cache_control 清洗: 简单/嵌套/列表/缺失type/tools/system数组
- payload 转换: anthropic_version、默认 max_tokens、PASSTHROUGH_KEYS 过滤
- Claude 4.5/4.6 特性透传: thinking, tools, tool_choice, vision, system, metadata,
  stop_sequences, temperature, top_p, top_k
"""

import copy

from proxy import PASSTHROUGH_KEYS, sanitize_cache_control, to_bedrock_payload


class TestSanitizeCacheControl:
    """测试 cache_control 递归清洗"""

    def test_simple_dict(self):
        obj = {"cache_control": {"type": "ephemeral", "scope": "global"}}
        result = sanitize_cache_control(obj)
        assert result["cache_control"] == {"type": "ephemeral"}

    def test_nested_in_messages(self):
        obj = {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "hello",
                            "cache_control": {
                                "type": "ephemeral",
                                "scope": "tool_use",
                            },
                        }
                    ],
                }
            ]
        }
        sanitize_cache_control(obj)
        cc = obj["messages"][0]["content"][0]["cache_control"]
        assert cc == {"type": "ephemeral"}

    def test_no_cache_control(self):
        obj = {"key": "value"}
        result = sanitize_cache_control(obj)
        assert result == {"key": "value"}

    def test_non_dict_passthrough(self):
        assert sanitize_cache_control("string") == "string"
        assert sanitize_cache_control(42) == 42
        assert sanitize_cache_control(None) is None

    def test_list_recursion(self):
        items = [{"cache_control": {"type": "ephemeral", "extra": "bad"}}]
        sanitize_cache_control(items)
        assert items[0]["cache_control"] == {"type": "ephemeral"}

    def test_missing_type_defaults_ephemeral(self):
        """cache_control 中无 type 字段时默认 ephemeral"""
        obj = {"cache_control": {"scope": "context"}}
        sanitize_cache_control(obj)
        assert obj["cache_control"] == {"type": "ephemeral"}

    def test_deeply_nested(self):
        """多层嵌套清洗"""
        obj = {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "123",
                            "content": [
                                {
                                    "type": "text",
                                    "text": "result",
                                    "cache_control": {
                                        "type": "ephemeral",
                                        "scope": "deep",
                                        "user_id": "x",
                                    },
                                }
                            ],
                        }
                    ],
                }
            ]
        }
        sanitize_cache_control(obj)
        cc = obj["messages"][0]["content"][0]["content"][0]["cache_control"]
        assert cc == {"type": "ephemeral"}

    def test_system_array_with_cache_control(self):
        """system 数组形式的 cache_control"""
        obj = {
            "system": [
                {
                    "type": "text",
                    "text": "You are helpful.",
                    "cache_control": {"type": "ephemeral", "scope": "system"},
                }
            ]
        }
        sanitize_cache_control(obj)
        assert obj["system"][0]["cache_control"] == {"type": "ephemeral"}

    def test_tool_cache_control(self):
        """tools 中的 cache_control"""
        obj = {
            "tools": [
                {
                    "name": "get_weather",
                    "input_schema": {"type": "object"},
                    "cache_control": {"type": "ephemeral", "scope": "tools"},
                }
            ]
        }
        sanitize_cache_control(obj)
        assert obj["tools"][0]["cache_control"] == {"type": "ephemeral"}

    def test_multiple_cache_controls(self):
        """多个 cache_control 同时存在"""
        obj = {
            "cache_control": {"type": "ephemeral", "a": 1},
            "inner": {"cache_control": {"type": "ephemeral", "b": 2}},
        }
        sanitize_cache_control(obj)
        assert obj["cache_control"] == {"type": "ephemeral"}
        assert obj["inner"]["cache_control"] == {"type": "ephemeral"}


class TestToBedrockPayload:
    """测试请求转换"""

    def test_basic_conversion(self):
        body = {
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 100,
        }
        payload = to_bedrock_payload(body)
        assert payload["anthropic_version"] == "bedrock-2023-05-31"
        assert payload["messages"] == [{"role": "user", "content": "hi"}]
        assert payload["max_tokens"] == 100

    def test_default_max_tokens(self):
        payload = to_bedrock_payload({"messages": []})
        assert payload["max_tokens"] == 4096

    def test_explicit_max_tokens_preserved(self):
        payload = to_bedrock_payload({"messages": [], "max_tokens": 200})
        assert payload["max_tokens"] == 200

    def test_stream_not_passed(self):
        payload = to_bedrock_payload({"messages": [], "stream": True})
        assert "stream" not in payload

    def test_unknown_keys_dropped(self):
        payload = to_bedrock_payload({"messages": [], "unknown_field": "drop_me"})
        assert "unknown_field" not in payload

    def test_model_not_in_payload(self):
        """model 字段由调用方 pop，不在 payload 中"""
        payload = to_bedrock_payload({"messages": [], "model": "claude-opus-4-6"})
        assert "model" not in payload

    def test_all_passthrough_keys(self):
        body = {k: f"val_{k}" for k in PASSTHROUGH_KEYS}
        body["messages"] = [{"role": "user", "content": "hi"}]
        payload = to_bedrock_payload(body)
        for k in PASSTHROUGH_KEYS:
            assert k in payload, f"PASSTHROUGH_KEY '{k}' missing from payload"

    # ── Claude 4.5/4.6 Feature: Extended Thinking ──
    def test_thinking_passthrough(self):
        body = {
            "messages": [],
            "thinking": {"type": "enabled", "budget_tokens": 16000},
        }
        payload = to_bedrock_payload(body)
        assert payload["thinking"] == {"type": "enabled", "budget_tokens": 16000}

    def test_thinking_budget_tokens_variants(self):
        for budget in [1000, 5000, 32000]:
            body = {
                "messages": [],
                "thinking": {"type": "enabled", "budget_tokens": budget},
            }
            payload = to_bedrock_payload(body)
            assert payload["thinking"]["budget_tokens"] == budget

    # ── Claude 4.5/4.6 Feature: Tool Use ──
    def test_tools_passthrough(self):
        tools = [
            {
                "name": "get_weather",
                "description": "Get weather info",
                "input_schema": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            }
        ]
        payload = to_bedrock_payload({"messages": [], "tools": tools})
        assert payload["tools"] == tools

    def test_tool_choice_auto(self):
        payload = to_bedrock_payload(
            {"messages": [], "tool_choice": {"type": "auto"}}
        )
        assert payload["tool_choice"] == {"type": "auto"}

    def test_tool_choice_any(self):
        payload = to_bedrock_payload(
            {"messages": [], "tool_choice": {"type": "any"}}
        )
        assert payload["tool_choice"] == {"type": "any"}

    def test_tool_choice_specific(self):
        tc = {"type": "tool", "name": "get_weather"}
        payload = to_bedrock_payload({"messages": [], "tool_choice": tc})
        assert payload["tool_choice"] == tc

    def test_tools_with_tool_choice_combined(self):
        body = {
            "messages": [],
            "tools": [{"name": "calc", "input_schema": {"type": "object"}}],
            "tool_choice": {"type": "auto"},
        }
        payload = to_bedrock_payload(body)
        assert "tools" in payload
        assert "tool_choice" in payload

    # ── Claude 4.5/4.6 Feature: Vision / Images ──
    def test_vision_image_base64(self):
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
        payload = to_bedrock_payload({"messages": messages})
        assert payload["messages"][0]["content"][0]["type"] == "image"

    def test_vision_image_url(self):
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "url",
                            "url": "https://example.com/img.png",
                        },
                    },
                    {"type": "text", "text": "Describe this."},
                ],
            }
        ]
        payload = to_bedrock_payload({"messages": messages})
        assert payload["messages"][0]["content"][0]["source"]["type"] == "url"

    # ── System Prompt ──
    def test_system_string(self):
        payload = to_bedrock_payload(
            {"messages": [], "system": "You are helpful."}
        )
        assert payload["system"] == "You are helpful."

    def test_system_array(self):
        system = [{"type": "text", "text": "You are helpful."}]
        payload = to_bedrock_payload({"messages": [], "system": system})
        assert payload["system"] == system

    # ── Metadata ──
    def test_metadata_passthrough(self):
        meta = {"user_id": "user-abc-123"}
        payload = to_bedrock_payload({"messages": [], "metadata": meta})
        assert payload["metadata"] == meta

    # ── Stop Sequences ──
    def test_stop_sequences_passthrough(self):
        seqs = ["STOP", "END", "\n\nHuman:"]
        payload = to_bedrock_payload({"messages": [], "stop_sequences": seqs})
        assert payload["stop_sequences"] == seqs

    # ── Sampling Parameters ──
    def test_temperature_passthrough(self):
        payload = to_bedrock_payload({"messages": [], "temperature": 0.7})
        assert payload["temperature"] == 0.7

    def test_top_p_passthrough(self):
        payload = to_bedrock_payload({"messages": [], "top_p": 0.9})
        assert payload["top_p"] == 0.9

    def test_top_k_passthrough(self):
        payload = to_bedrock_payload({"messages": [], "top_k": 40})
        assert payload["top_k"] == 40

    # ── Cache Control 在 payload 中被清洗 ──
    def test_cache_control_sanitized_in_payload(self):
        body = {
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
        }
        payload = to_bedrock_payload(body)
        cc = payload["messages"][0]["content"][0]["cache_control"]
        assert cc == {"type": "ephemeral"}
        assert "scope" not in cc
