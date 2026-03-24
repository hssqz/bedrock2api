"""
测试错误映射: _error_response, _bedrock_error_to_response, _bedrock_error_to_event

覆盖 _ERROR_MAP 全部 10 种错误 + unknown error = 11 种场景。
"""

import json

import pytest
from botocore.exceptions import ClientError

from proxy import _bedrock_error_to_event, _bedrock_error_to_response, _error_response

# ── _ERROR_MAP 全量参数化 ────────────────────────────────
ERROR_MAP_CASES = [
    ("ThrottlingException", 529, "overloaded_error"),
    ("ServiceQuotaExceededException", 529, "overloaded_error"),
    ("ModelTimeoutException", 408, "timeout_error"),
    ("ModelNotReadyException", 529, "overloaded_error"),
    ("ValidationException", 400, "invalid_request_error"),
    ("AccessDeniedException", 403, "permission_error"),
    ("ResourceNotFoundException", 404, "not_found_error"),
    ("ModelStreamErrorException", 500, "api_error"),
    ("ModelErrorException", 500, "api_error"),
    ("InternalServerException", 500, "api_error"),
]


class TestErrorResponse:
    """测试 _error_response 基础函数"""

    def test_format(self):
        resp = _error_response(400, "invalid_request_error", "bad request")
        assert resp.status_code == 400
        body = json.loads(resp.body)
        assert body["type"] == "error"
        assert body["error"]["type"] == "invalid_request_error"
        assert body["error"]["message"] == "bad request"

    def test_various_status_codes(self):
        for status in [400, 401, 403, 404, 408, 500, 529]:
            resp = _error_response(status, "test_error", "msg")
            assert resp.status_code == status

    def test_message_preserved(self):
        msg = "This is a detailed error message with special chars: <>&\""
        resp = _error_response(500, "api_error", msg)
        body = json.loads(resp.body)
        assert body["error"]["message"] == msg


class TestBedrockErrorToResponse:
    """测试 _bedrock_error_to_response — 全部 11 种错误"""

    @pytest.mark.parametrize("code,expected_status,expected_type", ERROR_MAP_CASES)
    def test_mapped_error(self, code, expected_status, expected_type):
        err = ClientError(
            {"Error": {"Code": code, "Message": f"{code} occurred"}},
            "InvokeModel",
        )
        resp = _bedrock_error_to_response(err)
        assert resp.status_code == expected_status
        body = json.loads(resp.body)
        assert body["type"] == "error"
        assert body["error"]["type"] == expected_type
        assert body["error"]["message"] == f"{code} occurred"

    def test_unknown_error_defaults_500_api_error(self):
        err = ClientError(
            {"Error": {"Code": "SomeNewException", "Message": "surprise"}},
            "InvokeModel",
        )
        resp = _bedrock_error_to_response(err)
        assert resp.status_code == 500
        body = json.loads(resp.body)
        assert body["error"]["type"] == "api_error"

    def test_missing_message_uses_str(self):
        """Error 中无 Message 字段时回退到 str(e)"""
        err = ClientError(
            {"Error": {"Code": "ThrottlingException"}},
            "InvokeModel",
        )
        resp = _bedrock_error_to_response(err)
        body = json.loads(resp.body)
        # 应有某种错误消息 (str(e) 或空)
        assert isinstance(body["error"]["message"], str)


class TestBedrockErrorToEvent:
    """测试 _bedrock_error_to_event — 全部 11 种错误 (SSE event dict)"""

    @pytest.mark.parametrize("code,_status,expected_type", ERROR_MAP_CASES)
    def test_event_mapped_error(self, code, _status, expected_type):
        err = ClientError(
            {"Error": {"Code": code, "Message": f"{code} error"}},
            "InvokeModel",
        )
        event = _bedrock_error_to_event(err)
        assert event["type"] == "error"
        assert event["error"]["type"] == expected_type
        assert event["error"]["message"] == f"{code} error"

    def test_event_unknown_error(self):
        err = ClientError(
            {"Error": {"Code": "UnknownBoomException", "Message": "boom"}},
            "InvokeModel",
        )
        event = _bedrock_error_to_event(err)
        assert event["type"] == "error"
        assert event["error"]["type"] == "api_error"

    def test_event_message_fallback(self):
        """Message 缺失时使用 str(e)"""
        err = ClientError(
            {"Error": {"Code": "ValidationException"}},
            "InvokeModel",
        )
        event = _bedrock_error_to_event(err)
        assert isinstance(event["error"]["message"], str)
        assert len(event["error"]["message"]) > 0

    def test_event_structure(self):
        """验证 event dict 结构完整"""
        err = ClientError(
            {"Error": {"Code": "ThrottlingException", "Message": "slow down"}},
            "InvokeModel",
        )
        event = _bedrock_error_to_event(err)
        assert set(event.keys()) == {"type", "error"}
        assert set(event["error"].keys()) == {"type", "message"}
