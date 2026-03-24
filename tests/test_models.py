"""
测试 load_models() 和 resolve_model()

覆盖:
- YAML 加载: 正常文件、缺失文件、无效格式、空文件、环境变量覆盖
- 模型解析: 已知模型、[1m] 后缀、未知模型透传、Bedrock 格式透传
- Claude 4.6 / 4.5 全系列模型名
"""

import os
import tempfile
from unittest.mock import patch

import pytest
import yaml


class TestLoadModels:
    """测试 load_models()"""

    def test_load_valid_yaml(self, tmp_path):
        from proxy import load_models

        f = tmp_path / "models.yaml"
        f.write_text(yaml.dump({"claude-test": "us.anthropic.claude-test-v1"}))
        result = load_models(str(f))
        assert result == {"claude-test": "us.anthropic.claude-test-v1"}

    def test_missing_file_returns_empty(self, tmp_path):
        from proxy import load_models

        result = load_models(str(tmp_path / "nonexistent.yaml"))
        assert result == {}

    def test_invalid_yaml_not_dict(self, tmp_path):
        from proxy import load_models

        f = tmp_path / "models.yaml"
        f.write_text("- item1\n- item2\n")
        with pytest.raises(ValueError, match="flat key-value mapping"):
            load_models(str(f))

    def test_empty_yaml(self, tmp_path):
        from proxy import load_models

        f = tmp_path / "models.yaml"
        f.write_text("")
        result = load_models(str(f))
        assert result == {}

    def test_models_file_env_var(self, tmp_path):
        from proxy import load_models

        f = tmp_path / "custom.yaml"
        f.write_text(yaml.dump({"my-model": "bedrock-id"}))
        with patch.dict(os.environ, {"MODELS_FILE": str(f)}):
            result = load_models()
            assert result == {"my-model": "bedrock-id"}

    def test_models_file_env_var_missing(self, tmp_path):
        from proxy import load_models

        with patch.dict(os.environ, {"MODELS_FILE": str(tmp_path / "nope.yaml")}):
            result = load_models()
            assert result == {}


class TestResolveModel:
    """测试 resolve_model()"""

    def test_known_model(self):
        from proxy import MODEL_MAP, resolve_model

        if MODEL_MAP:
            name = list(MODEL_MAP.keys())[0]
            assert resolve_model(name) == MODEL_MAP[name]

    def test_strip_1m_suffix(self):
        from proxy import resolve_model

        result_with = resolve_model("claude-sonnet-4-6[1m]")
        result_without = resolve_model("claude-sonnet-4-6")
        assert result_with == result_without

    def test_1m_suffix_with_spaces(self):
        from proxy import resolve_model

        result = resolve_model("claude-sonnet-4-6[1m] ")
        expected = resolve_model("claude-sonnet-4-6")
        assert result == expected

    def test_unknown_model_passthrough(self):
        from proxy import resolve_model

        assert resolve_model("unknown-model-xyz") == "unknown-model-xyz"

    def test_bedrock_format_passthrough(self):
        from proxy import resolve_model

        bid = "us.anthropic.claude-3-5-sonnet-20241022-v2:0"
        assert resolve_model(bid) == bid

    def test_empty_string(self):
        from proxy import resolve_model

        assert resolve_model("") == ""

    # ── Claude 4.6 系列 ────────────────────────────
    def test_claude_opus_46(self):
        from proxy import MODEL_MAP, resolve_model

        result = resolve_model("claude-opus-4-6")
        assert result == MODEL_MAP.get("claude-opus-4-6", "claude-opus-4-6")

    def test_claude_sonnet_46(self):
        from proxy import MODEL_MAP, resolve_model

        result = resolve_model("claude-sonnet-4-6")
        assert result == MODEL_MAP.get("claude-sonnet-4-6", "claude-sonnet-4-6")

    def test_claude_opus_46_with_1m(self):
        from proxy import resolve_model

        assert resolve_model("claude-opus-4-6[1m]") == resolve_model("claude-opus-4-6")

    # ── Claude 4.5 系列 ────────────────────────────
    def test_claude_opus_45(self):
        from proxy import MODEL_MAP, resolve_model

        result = resolve_model("claude-opus-4-5")
        assert result == MODEL_MAP.get("claude-opus-4-5", "claude-opus-4-5")

    def test_claude_sonnet_45(self):
        from proxy import MODEL_MAP, resolve_model

        result = resolve_model("claude-sonnet-4-5")
        assert result == MODEL_MAP.get("claude-sonnet-4-5", "claude-sonnet-4-5")

    def test_claude_haiku_45(self):
        from proxy import MODEL_MAP, resolve_model

        result = resolve_model("claude-haiku-4-5")
        assert result == MODEL_MAP.get("claude-haiku-4-5", "claude-haiku-4-5")

    def test_claude_opus_45_dated(self):
        from proxy import MODEL_MAP, resolve_model

        result = resolve_model("claude-opus-4-5-20251101")
        assert result == MODEL_MAP.get(
            "claude-opus-4-5-20251101", "claude-opus-4-5-20251101"
        )

    def test_claude_sonnet_45_dated(self):
        from proxy import MODEL_MAP, resolve_model

        result = resolve_model("claude-sonnet-4-5-20250929")
        assert result == MODEL_MAP.get(
            "claude-sonnet-4-5-20250929", "claude-sonnet-4-5-20250929"
        )

    def test_claude_haiku_45_dated(self):
        from proxy import MODEL_MAP, resolve_model

        result = resolve_model("claude-haiku-4-5-20251001")
        assert result == MODEL_MAP.get(
            "claude-haiku-4-5-20251001", "claude-haiku-4-5-20251001"
        )

    # ── 跨区域前缀 ─────────────────────────────────
    def test_cross_region_us_prefix(self):
        from proxy import resolve_model

        bid = "us.anthropic.claude-3-5-sonnet-20241022-v2:0"
        assert resolve_model(bid) == bid

    def test_cross_region_eu_prefix(self):
        from proxy import resolve_model

        bid = "eu.anthropic.claude-3-5-sonnet-20241022-v2:0"
        assert resolve_model(bid) == bid

    def test_cross_region_global_prefix(self):
        from proxy import resolve_model

        bid = "global.anthropic.claude-opus-4-6-v1"
        assert resolve_model(bid) == bid

    def test_cross_region_apac_prefix(self):
        from proxy import resolve_model

        bid = "apac.anthropic.claude-3-5-sonnet-20241022-v2:0"
        assert resolve_model(bid) == bid


class TestListModelsEndpoint:
    """测试 GET /v1/models 端点"""

    def test_returns_200(self, client):
        resp = client.get("/v1/models")
        assert resp.status_code == 200

    def test_response_has_data_list(self, client):
        resp = client.get("/v1/models")
        data = resp.json()
        assert "data" in data
        assert isinstance(data["data"], list)

    def test_model_has_required_fields(self, client):
        resp = client.get("/v1/models")
        data = resp.json()
        if data["data"]:
            model = data["data"][0]
            assert "id" in model
            assert model["type"] == "model"
            assert "display_name" in model
            assert "created_at" in model

    def test_no_legacy_object_field(self, client):
        """确认不再返回旧格式的 object 字段"""
        resp = client.get("/v1/models")
        data = resp.json()
        assert "object" not in data
        if data["data"]:
            assert "object" not in data["data"][0]

    def test_pagination_fields(self, client):
        resp = client.get("/v1/models")
        data = resp.json()
        assert "has_more" in data
        assert data["has_more"] is False
        assert "first_id" in data
        assert "last_id" in data

    def test_first_last_id_match_data(self, client):
        resp = client.get("/v1/models")
        data = resp.json()
        if data["data"]:
            assert data["first_id"] == data["data"][0]["id"]
            assert data["last_id"] == data["data"][-1]["id"]

    def test_display_name_is_readable(self, client):
        resp = client.get("/v1/models")
        data = resp.json()
        if data["data"]:
            dn = data["data"][0]["display_name"]
            assert isinstance(dn, str)
            assert len(dn) > 0
            # display_name 应为 Title Case
            assert dn[0].isupper()

    def test_all_models_in_map_returned(self, client):
        from proxy import MODEL_MAP

        resp = client.get("/v1/models")
        data = resp.json()
        returned_ids = {m["id"] for m in data["data"]}
        assert returned_ids == set(MODEL_MAP.keys())

    def test_empty_model_map(self, client):
        from unittest.mock import patch

        with patch("proxy.MODEL_MAP", {}):
            resp = client.get("/v1/models")
            data = resp.json()
            assert data["data"] == []
            assert data["has_more"] is False
            assert data["first_id"] is None
            assert data["last_id"] is None
