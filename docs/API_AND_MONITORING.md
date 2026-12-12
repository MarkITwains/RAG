# PCB-RAG 独立 HTTP API 与状态监控指南

本服务已完全去 Dify 化，由 `pcb_rag.api_server`（CLI：`pcb-rag-api`）提供独立、标准的 REST、SSE、MCP Streamable HTTP 及可观测探针能力。

## 1. 启动与鉴权

在 `.env` 中设置强随机服务口令：

```bash
RAG_API_TOKEN=<至少16位随机串>
API_HOST=0.0.0.0
API_PORT=8000
```

> 过渡兼容：若仅配置了历史环境变量 `DIFY_API_TOKEN`，服务仍可启动并在日志输出弃用提醒，建议尽快改用 `RAG_API_TOKEN`。

启动服务：

```bash
pcb-rag-api
# 或
uvicorn pcb_rag.api_server:app --host 0.0.0.0 --port 8000 --loop asyncio
```

## 2. 核心业务端点

所有业务接口携带 `Authorization: Bearer <RAG_API_TOKEN>`：

| 端点 | 方法 | 说明 |
| --- | --- | --- |
| `/api/retrieve` | `POST` | 原生检索接口：`{"query", "top_k", "score_threshold", "score_threshold_enabled"}` |
| `/api/ask` | `POST` | 全链路问答（支持 `session_id`、`chat_history`、`use_self_rag`） |
| `/api/ask/stream` | `POST` | SSE 流式问答（推送 `sources` → `token` → `citations` → `done`） |
| `/api/ask/plain` | `POST` | 纯文本问答 |
| `/api/chat` / `/api/chat/plain` | `POST` | 自动绑定服务端 `session_id` 的多轮问答 |
| `/api/sessions`、`/api/session/*` | `GET`/`POST`/`DELETE` | 服务端多轮会话 CRUD |
| `/api/graph/neighbors` | `GET` | 按 ACL 权限查询实体图谱邻域与原文依据 |
| `/mcp` | `GET`/`POST` | 无状态 MCP Streamable HTTP 端点 |

## 3. 状态监控与健康探针体系

### K8s / 负载均衡探针（无需鉴权，不含敏感信息）

| 端点 | 用途 | 响应契约 |
| --- | --- | --- |
| `GET /health/live` | Liveness 存活探针 | 进程存活即返回 `200`，含 `pid`、`uptime_seconds` |
| `GET /health/ready` | Readiness 就绪探针 | 主向量索引就绪返回 `200`（`ready`/`degraded`），未就绪返回 **`503`** |
| `GET /health` | 轻量状态摘要 | 返回 `status`（`healthy`/`degraded`/`unhealthy`）、`ok`、`uptime_seconds` 及核心就绪布尔值 |

### 指标与管理员全链路监控

| 端点 | 鉴权 | 说明 |
| --- | --- | --- |
| `GET /metrics` | 公开 | JSON 指标快照；传入 `?format=prometheus` 返回 Prometheus 文本 |
| `GET /metrics/prometheus` | 公开 | 标准 Prometheus / OpenMetrics `text/plain; version=0.0.4` 抓取端点 |
| `GET /health/detail` | Bearer Token | 详细状态、整体健康等级、告警数、实时并发/RPM、资源与能力矩阵 |
| `GET /api/admin/monitoring` | 管理员 | 9 项组件健康探针（支持 `?probe=1` 主动探活向量库）、并发饱和度、主动告警及系统资源 |
| `GET /api/admin/monitoring/traces` | 管理员 | 查询近期慢 Span 与 HTTP 报错（支持 `limit`、`only_slow`、`only_errors`） |

### 主动告警规则

可通过环境变量调整阈值：

- `MONITOR_ALERT_ERROR_RATE_PCT`（默认 `5.0`）：近 5 分钟 5xx 错误率触发 `HIGH_5XX_ERROR_RATE`
- `MONITOR_ALERT_P95_MS`（默认 `8000`）：指标 P95 延迟超阈值触发 `SLOW_LATENCY_P95`
- 内置硬规则：`INDEX_NOT_READY`（critical）、`LEXICAL_INDEX_MISSING`、`RERANK_CIRCUIT_OPEN`、`INGESTION_STAGE_FAILED`、`CONCURRENCY_SATURATED`、`REQUEST_TIMEOUTS_DETECTED`、`SESSION_POOL_NEAR_FULL`、`DISK_SPACE_LOW`。
