"""
测试 _get_region() 和 get_client()

覆盖:
- 环境变量优先级: AWS_REGION > AWS_DEFAULT_REGION > "us-east-1"
- Client 缓存: 同 region 返回同实例，不同 region 创建新实例
"""

import os
from unittest.mock import MagicMock, patch


class TestGetRegion:
    """测试 _get_region()"""

    def test_aws_region_set(self):
        from proxy import _get_region

        with patch.dict(os.environ, {"AWS_REGION": "eu-west-1"}, clear=False):
            os.environ.pop("AWS_DEFAULT_REGION", None)
            assert _get_region() == "eu-west-1"

    def test_aws_default_region_fallback(self):
        from proxy import _get_region

        env = {"AWS_DEFAULT_REGION": "ap-northeast-1"}
        with patch.dict(os.environ, env, clear=False):
            os.environ.pop("AWS_REGION", None)
            assert _get_region() == "ap-northeast-1"

    def test_default_us_east_1(self):
        from proxy import _get_region

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("AWS_REGION", None)
            os.environ.pop("AWS_DEFAULT_REGION", None)
            assert _get_region() == "us-east-1"

    def test_aws_region_takes_priority(self):
        from proxy import _get_region

        env = {
            "AWS_REGION": "us-west-2",
            "AWS_DEFAULT_REGION": "eu-central-1",
        }
        with patch.dict(os.environ, env, clear=False):
            assert _get_region() == "us-west-2"


class TestGetClient:
    """测试 get_client() 缓存行为"""

    def test_creates_client(self):
        import proxy

        proxy._clients.clear()
        with patch("proxy.boto3.client") as mock_boto:
            mock_boto.return_value = MagicMock()
            client = proxy.get_client("us-east-1")
            mock_boto.assert_called_once()
            assert client is not None

    def test_caches_client(self):
        import proxy

        proxy._clients.clear()
        with patch("proxy.boto3.client") as mock_boto:
            mock_boto.return_value = MagicMock()
            c1 = proxy.get_client("us-east-1")
            c2 = proxy.get_client("us-east-1")
            assert c1 is c2
            mock_boto.assert_called_once()  # 只调用一次

    def test_different_region_new_client(self):
        import proxy

        proxy._clients.clear()
        with patch("proxy.boto3.client") as mock_boto:
            mock_boto.return_value = MagicMock()
            c1 = proxy.get_client("us-east-1")
            mock_boto.return_value = MagicMock()
            c2 = proxy.get_client("eu-west-1")
            assert c1 is not c2
            assert mock_boto.call_count == 2

    def test_default_region(self):
        import proxy

        proxy._clients.clear()
        with (
            patch("proxy.boto3.client") as mock_boto,
            patch.dict(os.environ, {"AWS_REGION": "ap-south-1"}, clear=False),
        ):
            mock_boto.return_value = MagicMock()
            proxy.get_client()
            call_kwargs = mock_boto.call_args
            assert call_kwargs[1]["region_name"] == "ap-south-1"

    def test_explicit_region_overrides(self):
        import proxy

        proxy._clients.clear()
        with (
            patch("proxy.boto3.client") as mock_boto,
            patch.dict(os.environ, {"AWS_REGION": "us-east-1"}, clear=False),
        ):
            mock_boto.return_value = MagicMock()
            proxy.get_client("eu-west-1")
            call_kwargs = mock_boto.call_args
            assert call_kwargs[1]["region_name"] == "eu-west-1"


class TestGetClientBearerToken:
    """测试 Bearer Token 认证模式"""

    def test_bearer_token_uses_unsigned(self):
        import proxy

        proxy._clients.clear()
        with (
            patch("proxy.boto3.client") as mock_boto,
            patch.dict(os.environ, {"AWS_BEARER_TOKEN_BEDROCK": "test-key"}, clear=False),
        ):
            mock_client = MagicMock()
            mock_client.meta.events = MagicMock()
            mock_boto.return_value = mock_client
            proxy.get_client("us-east-1")
            config = mock_boto.call_args[1]["config"]
            import botocore
            assert config.signature_version == botocore.UNSIGNED

    def test_bearer_token_registers_event_hook(self):
        import proxy

        proxy._clients.clear()
        with (
            patch("proxy.boto3.client") as mock_boto,
            patch.dict(os.environ, {"AWS_BEARER_TOKEN_BEDROCK": "test-key"}, clear=False),
        ):
            mock_client = MagicMock()
            mock_client.meta.events = MagicMock()
            mock_boto.return_value = mock_client
            proxy.get_client("us-east-1")
            mock_client.meta.events.register.assert_called_once()
            event_name = mock_client.meta.events.register.call_args[0][0]
            assert event_name == "before-send.bedrock-runtime.*"

    def test_no_bearer_token_uses_sigv4(self):
        import proxy

        proxy._clients.clear()
        with (
            patch("proxy.boto3.client") as mock_boto,
            patch.dict(os.environ, {}, clear=False),
        ):
            os.environ.pop("AWS_BEARER_TOKEN_BEDROCK", None)
            mock_client = MagicMock()
            mock_boto.return_value = mock_client
            proxy.get_client("us-east-1")
            config = mock_boto.call_args[1]["config"]
            # IAM 模式不应设置 UNSIGNED
            import botocore
            assert config.signature_version != botocore.UNSIGNED

    def test_bearer_token_cached(self):
        import proxy

        proxy._clients.clear()
        with (
            patch("proxy.boto3.client") as mock_boto,
            patch.dict(os.environ, {"AWS_BEARER_TOKEN_BEDROCK": "test-key"}, clear=False),
        ):
            mock_client = MagicMock()
            mock_client.meta.events = MagicMock()
            mock_boto.return_value = mock_client
            c1 = proxy.get_client("us-east-1")
            c2 = proxy.get_client("us-east-1")
            assert c1 is c2
            mock_boto.assert_called_once()
