"""
测试 Auth 中间件 + GET /health + GET /v1/models

覆盖:
- Auth: 无配置/正确key/错误key/缺失key/空key/非v1路径
- Health: 基本返回、字段完整性、auth_mode 双模式、models 数量
- Models: 格式、字段、数量匹配
"""

import json
from unittest.mock import patch

from tests.conftest import make_bedrock_response, simple_msg_body


class TestAuthMiddleware:
    """API Key 认证中间件"""

    def test_no_api_key_configured(self, client, mock_bedrock):
        """未配置 API_KEY 时所有请求通过"""
        mock_bedrock.invoke_model.return_value = make_bedrock_response(
            {"type": "message"}
        )
        resp = client.post("/v1/messages", json=simple_msg_body())
        assert resp.status_code == 200

    def test_x_api_key_correct(self, client, mock_bedrock):
        mock_bedrock.invoke_model.return_value = make_bedrock_response(
            {"type": "message"}
        )
        with patch("proxy.EXPECTED_KEY", "test-secret-key"):
            resp = client.post(
                "/v1/messages",
                json=simple_msg_body(),
                headers={"x-api-key": "test-secret-key"},
            )
            assert resp.status_code == 200

    def test_bearer_token_correct(self, client, mock_bedrock):
        mock_bedrock.invoke_model.return_value = make_bedrock_response(
            {"type": "message"}
        )
        with patch("proxy.EXPECTED_KEY", "test-secret-key"):
            resp = client.post(
                "/v1/messages",
                json=simple_msg_body(),
                headers={"Authorization": "Bearer test-secret-key"},
            )
            assert resp.status_code == 200

    def test_wrong_key_rejected(self, client, mock_bedrock):
        with patch("proxy.EXPECTED_KEY", "correct-key"):
            resp = client.post(
                "/v1/messages",
                json=simple_msg_body(),
                headers={"x-api-key": "wrong-key"},
            )
            assert resp.status_code == 401
            data = resp.json()
            assert data["type"] == "error"
            assert data["error"]["type"] == "authentication_error"

    def test_missing_key_rejected(self, client, mock_bedrock):
        """有 API_KEY 但请求无 header"""
        with patch("proxy.EXPECTED_KEY", "secret"):
            resp = client.post("/v1/messages", json=simple_msg_body())
            assert resp.status_code == 401

    def test_empty_key_rejected(self, client, mock_bedrock):
        """空 key 被拒绝"""
        with patch("proxy.EXPECTED_KEY", "secret"):
            resp = client.post(
                "/v1/messages",
                json=simple_msg_body(),
                headers={"x-api-key": ""},
            )
            assert resp.status_code == 401

    def test_health_skips_auth(self, client):
        """/health 不检查 API Key"""
        with patch("proxy.EXPECTED_KEY", "secret"):
            resp = client.get("/health")
            assert resp.status_code == 200

    def test_non_v1_skips_auth(self, client):
        """非 /v1/ 路径不检查"""
        with patch("proxy.EXPECTED_KEY", "secret"):
            resp = client.get("/health")
            assert resp.status_code == 200

    def test_x_api_key_takes_precedence(self, client, mock_bedrock):
        """x-api-key 优先于 Authorization"""
        mock_bedrock.invoke_model.return_value = make_bedrock_response(
            {"type": "message"}
        )
        with patch("proxy.EXPECTED_KEY", "correct"):
            resp = client.post(
                "/v1/messages",
                json=simple_msg_body(),
                headers={
                    "x-api-key": "correct",
                    "Authorization": "Bearer wrong",
                },
            )
            assert resp.status_code == 200


class TestHealthEndpoint:
    """GET /health"""

    def test_health_ok(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"

    def test_health_fields(self, client):
        resp = client.get("/health")
        data = resp.json()
        assert "status" in data
        assert "models" in data
        assert "auth_mode" in data
        assert "region" in data

    def test_health_models_count(self, client):
        from proxy import MODEL_MAP

        resp = client.get("/health")
        assert resp.json()["models"] == len(MODEL_MAP)

    def test_health_region(self, client):
        resp = client.get("/health")
        assert isinstance(resp.json()["region"], str)

    def test_health_auth_mode_iam(self, client):
        import os

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("AWS_BEARER_TOKEN_BEDROCK", None)
            resp = client.get("/health")
            assert resp.json()["auth_mode"] == "iam_credentials"

    def test_health_auth_mode_bearer(self, client):
        with patch.dict(
            "os.environ", {"AWS_BEARER_TOKEN_BEDROCK": "test-token"}
        ):
            resp = client.get("/health")
            assert resp.json()["auth_mode"] == "bearer_token"


class TestModelsEndpoint:
    """GET /v1/models"""

    def test_list_models_format(self, client):
        resp = client.get("/v1/models")
        assert resp.status_code == 200
        data = resp.json()
        assert isinstance(data["data"], list)
        assert "has_more" in data
        assert "first_id" in data
        assert "last_id" in data

    def test_model_item_fields(self, client):
        resp = client.get("/v1/models")
        data = resp.json()
        if data["data"]:
            item = data["data"][0]
            assert "id" in item
            assert item["type"] == "model"
            assert "display_name" in item
            assert "created_at" in item

    def test_model_item_type_is_model(self, client):
        resp = client.get("/v1/models")
        data = resp.json()
        for item in data["data"]:
            assert item["type"] == "model"

    def test_models_count_matches(self, client):
        from proxy import MODEL_MAP

        resp = client.get("/v1/models")
        assert len(resp.json()["data"]) == len(MODEL_MAP)

    def test_models_ids_match(self, client):
        from proxy import MODEL_MAP

        resp = client.get("/v1/models")
        data = resp.json()
        for item in data["data"]:
            assert item["id"] in MODEL_MAP
