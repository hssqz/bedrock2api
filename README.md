# bedrock-proxy

轻量级 AWS Bedrock → 标准 Anthropic API 代理

## 快速开始

### 方式一: Bedrock API Key (推荐)

无需配置 IAM，直接使用 [Bedrock API Key](https://docs.aws.amazon.com/bedrock/latest/userguide/api-keys.html)：

```bash
uv sync

export AWS_BEARER_TOKEN_BEDROCK=your-bedrock-api-key
export AWS_REGION=us-east-1

uv run proxy.py --port 4000
```

> **获取 API Key**: AWS Console → Amazon Bedrock → 左侧 API keys → 生成短期 (12h) 或长期 (最长 365 天) 密钥

### 方式二: IAM 凭证

```bash
uv sync

export AWS_ACCESS_KEY_ID=xxx
export AWS_SECRET_ACCESS_KEY=xxx
export AWS_REGION=us-east-1

uv run proxy.py --port 4000
```

### Docker

```bash
docker build -t bedrock-proxy .

# Bedrock API Key
docker run -d --name bedrock-proxy \
  -p 4000:4000 \
  -e AWS_BEARER_TOKEN_BEDROCK=your-key \
  -e AWS_REGION=us-east-1 \
  -v $(pwd)/models.yaml:/app/models.yaml \
  bedrock-proxy

# 或 IAM 凭证
docker run -d --name bedrock-proxy \
  -p 4000:4000 \
  -e AWS_ACCESS_KEY_ID=xxx \
  -e AWS_SECRET_ACCESS_KEY=xxx \
  -e AWS_REGION=us-east-1 \
  -v $(pwd)/models.yaml:/app/models.yaml \
  bedrock-proxy
```

### Docker Compose

```bash
cp .env.example .env
# 编辑 .env，填入 AWS_BEARER_TOKEN_BEDROCK 或 IAM 凭证
docker compose up -d
```

## 配置

### 模型映射 (models.yaml)

编辑 `models.yaml` 自定义模型映射：

```yaml
claude-opus-4-6: global.anthropic.claude-opus-4-6-v1
claude-sonnet-4-6: us.anthropic.claude-sonnet-4-6-20250514-v1:0
```

支持环境变量 `MODELS_FILE` 指定路径，默认 `./models.yaml`。

### 环境变量

| 变量                       | 默认值          | 说明                             |
| -------------------------- | --------------- | -------------------------------- |
| `AWS_BEARER_TOKEN_BEDROCK` | -               | **Bedrock API Key (推荐)**       |
| `AWS_ACCESS_KEY_ID`        | -               | IAM 访问密钥                     |
| `AWS_SECRET_ACCESS_KEY`    | -               | IAM 秘密密钥                     |
| `AWS_REGION`               | `us-east-1`     | AWS 区域                         |
| `MODELS_FILE`              | `./models.yaml` | 模型映射文件路径                 |
| `PORT`                     | `4000`          | 监听端口                         |
| `HOST`                     | `0.0.0.0`       | 监听地址                         |
| `API_KEY`                  | -               | 可选，设置后校验请求的 x-api-key |
| `WORKERS`                  | `10`            | boto3 线程池大小                 |

## 使用

```bash
curl http://localhost:4000/v1/messages \
  -H "Content-Type: application/json" \
  -H "x-api-key: anything" \
  -d '{
    "model": "claude-sonnet-4-6",
    "max_tokens": 1024,
    "messages": [{"role": "user", "content": "Hello"}]
  }'
```

### Claude Code 集成

```bash
export ANTHROPIC_BASE_URL=http://localhost:4000
export ANTHROPIC_API_KEY=your-proxy-api-key  # 对应 API_KEY 环境变量
```

## 认证方式对比

| 特性       | Bedrock API Key      | IAM 凭证                   |
| ---------- | -------------------- | -------------------------- |
| 配置复杂度 | 低 (单个 Token)      | 高 (Key + Secret + Policy) |
| 认证方式   | Bearer Token         | SigV4 签名                 |
| 适用场景   | 开发/测试/快速集成   | 生产环境                   |
| 安全性     | 短期推荐，长期需轮换 | 最高 (IAM 细粒度控制)      |

## 架构

```
Client (Anthropic API)
  ↓ POST /v1/messages
bedrock-proxy (FastAPI)
  ↓ boto3 (线程池异步)
AWS Bedrock Runtime
```

- **非流式**: `invoke_model` → 线程池执行 → JSON 响应
- **流式**: `invoke_model_with_response_stream` → asyncio.Queue 桥接 → SSE
- **错误映射**: Bedrock 异常 → Anthropic 兼容 JSON 错误格式
