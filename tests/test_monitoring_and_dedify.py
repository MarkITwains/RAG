"""去 Dify 化与生产级状态监控机制单元测试及 HTTP 契约回归测试。"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from pcb_rag import monitoring, security
from pcb_rag.sessions import SessionManager


@pytest.fixture
def mon_client(offline_pipeline, monkeypatch, tmp_path):
    from pcb_rag import api_server as api

    monitoring.get_traffic_monitor().reset()
    monkeypatch.setattr(api, "API_TOKEN", "monitoring-service-token-1234")
    monkeypatch.setattr(api, "_app_state", dict(offline_pipeline.pipeline.state))
    monkeypatch.setattr(api, "get_pipeline", lambda: offline_pipeline.pipeline)
    monkeypatch.setattr(api, "embed_query_for_cache", lambda query: None)
    monkeypatch.setattr(security, "ACL_TRUST_HEADERS", False)
    monkeypatch.setattr(security, "ACL_TRUST_HEADERS_ACK", False)

    token_file = tmp_path / "identities.json"
    token_file.write_text(
        json.dumps(
            {
                hashlib.sha256(token.encode()).hexdigest(): identity
                for token, identity in {
                    "user": {"tenant_id": "A", "user_id": "user"},
                    "admin": {"tenant_id": "A", "user_id": "admin", "roles": ["admin"]},
                }.items()
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("AUTH_TOKEN_PRINCIPALS_FILE", str(token_file))
    manager = SessionManager(store="sqlite", db_path=tmp_path / "sessions.db")
    monkeypatch.setattr(api, "_session_manager", manager)
    with TestClient(api.app) as client:
        yield client, api, offline_pipeline
    manager.close()
    monitoring.get_traffic_monitor().reset()


class TestDeDifyArchitecture:
    def test_legacy_dify_module_and_route_are_removed_and_native_retrieve_works(self, mon_client):
        client, api, _ = mon_client

        # 旧模块文件已移除，独立模块与文案零 Dify 残留
        pkg_dir = Path(api.__file__).resolve().parent
        assert not (pkg_dir / "dify_external_api.py").exists()
        assert (pkg_dir / "api_server.py").is_file()
        assert "dify" not in api.app.title.lower()
        assert "dify" not in api.logger.name.lower()

        # 旧 Dify 专属 /retrieval 路由已下线，原生 /api/retrieve 就位
        paths = {getattr(r, "path", "") for r in api.app.routes}
        assert "/retrieval" not in paths
        assert "/api/retrieve" in paths

        assert client.post("/api/retrieve", json={"query": "铜厚"}).status_code == 401
        user_hdr = {"Authorization": "Bearer user"}
        assert client.post("/api/retrieve", headers=user_hdr, json={"query": "   "}).status_code == 400

        res = client.post("/api/retrieve", headers=user_hdr, json={"query": "铜厚", "top_k": 5})
        assert res.status_code == 200, res.text
        body = res.json()
        assert body["query"] == "铜厚"
        assert body["total"] == len(body["records"]) >= 1
        assert body["elapsed_ms"] >= 0.0
        assert "revision" in body

    def test_token_loader_prefers_rag_api_token_with_legacy_fallback(self, monkeypatch):
        from pcb_rag import api_server as api

        monkeypatch.delenv("RAG_API_TOKEN", raising=False)
        monkeypatch.delenv("DIFY_API_TOKEN", raising=False)
        assert api._load_api_token() == ("change-me", False)

        monkeypatch.setenv("DIFY_API_TOKEN", "legacy-token-12345678")
        assert api._load_api_token() == ("legacy-token-12345678", True)

        monkeypatch.setenv("RAG_API_TOKEN", "primary-token-12345678")
        assert api._load_api_token() == ("primary-token-12345678", False)


class TestMonitoringEnginePureLogic:
    def test_traffic_monitor_tracks_saturation_error_rates_and_recent_errors(self):
        tm = monitoring.TrafficMonitor(window_seconds=300.0, max_recent_errors=10)
        tm.configure_limits(max_concurrent=4, max_queued=8)
        tm.on_inflight_enter()
        tm.on_inflight_enter()
        tm.on_queue_enter()
        snap_busy = tm.snapshot()
        assert snap_busy["inflight"] == 2
        assert snap_busy["queued"] == 1
        assert snap_busy["concurrency_utilization_pct"] == 50.0
        tm.on_queue_exit()
        tm.on_inflight_exit()
        tm.on_inflight_exit()

        for _ in range(8):
            tm.record_request(method="POST", path="/api/ask", status=200, duration_ms=120.0, trace_id="t-ok")
        tm.record_request(
            method="POST", path="/api/ask", status=429, duration_ms=5.0, trace_id="t-429", detail="queue full"
        )
        tm.record_request(
            method="POST", path="/api/ask", status=504, duration_ms=30000.0, trace_id="t-504", detail="timeout"
        )

        snap = tm.snapshot()
        assert snap["total_requests"] == 10
        assert snap["status_classes"]["2xx"] == 8
        assert snap["status_classes"]["4xx"] == 1
        assert snap["status_classes"]["5xx"] == 1
        assert snap["rejected_429"] == 1
        assert snap["timeouts_504"] == 1
        assert snap["window_5m"]["error_5xx_rate_pct"] == 10.0
        assert len(snap["recent_errors"]) == 2
        assert snap["recent_errors"][-1]["trace_id"] == "t-504"

    def test_alert_evaluator_and_prometheus_formatter(self):
        comps = {
            "vector_index": {"status": "ok", "detail": "loaded"},
            "lexical_index": {"status": "degraded", "detail": "missing"},
            "reranker": {"status": "ok", "detail": "ready"},
            "ingestion_pipeline": {"status": "degraded", "detail": "stage failed: graph"},
        }
        traffic = {
            "uptime_seconds": 120.5,
            "inflight": 7,
            "max_concurrent": 8,
            "concurrency_utilization_pct": 87.5,
            "queued": 2,
            "max_queued": 16,
            "status_classes": {"2xx": 18, "4xx": 1, "5xx": 1},
            "rejected_429": 1,
            "timeouts_504": 1,
            "window_5m": {
                "requests": 20,
                "errors_5xx": 1,
                "rejected_429": 1,
                "timeouts_504": 1,
                "error_5xx_rate_pct": 5.0,
            },
        }
        metrics = {
            "counters": {"cache.hit": 4},
            "histograms": {"http.rag_request_ms": {"count": 5, "p50": 500, "p95": 9500, "p99": 11000}},
        }
        resources = {"rss_mb": 256.0, "disk": {"free_gb": 12.0, "free_pct": 8.5}}
        sess = {"active_sessions": 900, "max_sessions": 1000}

        alerts = monitoring.evaluate_alerts(
            components=comps,
            traffic=traffic,
            metrics=metrics,
            resources=resources,
            session_info=sess,
        )
        codes = {a["code"] for a in alerts}
        assert {
            "LEXICAL_INDEX_MISSING",
            "INGESTION_STAGE_FAILED",
            "HIGH_5XX_ERROR_RATE",
            "CONCURRENCY_SATURATED",
            "REQUEST_TIMEOUTS_DETECTED",
            "SESSION_POOL_NEAR_FULL",
            "DISK_SPACE_LOW",
            "SLOW_LATENCY_P95",
        } <= codes
        assert monitoring.overall_health_status(comps, alerts) == "degraded"

        # 当向量索引 down 时整体降级为 unhealthy
        comps["vector_index"]["status"] = "down"
        assert monitoring.overall_health_status(comps, alerts) == "unhealthy"

        prom = monitoring.render_prometheus_metrics(
            metrics=metrics,
            traffic=traffic,
            components=comps,
            alerts=alerts,
            resources=resources,
        )
        assert "pcb_rag_up 0" in prom
        assert 'pcb_rag_component_status{component="vector_index"} 0' in prom
        assert 'pcb_rag_requests_total{class="2xx"} 18' in prom
        assert 'pcb_rag_observation_ms{name="http.rag_request_ms",quantile="0.95"} 9500.0' in prom
        assert "pcb_rag_process_rss_bytes" in prom


class TestMonitoringAndProbeEndpoints:
    def test_liveness_readiness_and_health_probes(self, mon_client):
        client, api, _ = mon_client

        live = client.get("/health/live")
        assert live.status_code == 200
        assert live.json()["status"] == "alive"
        assert live.json()["pid"] > 0

        ready = client.get("/health/ready")
        assert ready.status_code == 200
        assert ready.json()["index_ready"] is True

        pub = client.get("/health")
        assert pub.status_code == 200
        assert pub.json()["status"] in {"healthy", "degraded"}
        assert pub.json()["ok"] is True

        # 移除主向量索引后 /health/ready 必须返回 503，/health 必须报告 unhealthy
        api._app_state.pop("index", None)
        not_ready = client.get("/health/ready")
        assert not_ready.status_code == 503
        assert not_ready.json()["status"] == "not_ready"
        assert client.get("/health").json()["status"] == "unhealthy"

    def test_admin_monitoring_traces_and_prometheus_endpoints(self, mon_client):
        client, _, _ = mon_client
        user_hdr = {"Authorization": "Bearer user"}
        admin_hdr = {"Authorization": "Bearer admin"}

        # 非管理员禁止访问监控聚合与追踪接口
        assert client.get("/api/admin/monitoring", headers=user_hdr).status_code == 403
        assert client.get("/api/admin/monitoring/traces", headers=user_hdr).status_code == 403

        # 触发一次有效检索与一次 400 错误，验证中间件自动打点
        assert client.post("/api/retrieve", headers=user_hdr, json={"query": "铜厚"}).status_code == 200
        assert client.post("/api/retrieve", headers=user_hdr, json={"query": ""}).status_code == 400

        mon = client.get("/api/admin/monitoring", headers=admin_hdr, params={"probe": "true"})
        assert mon.status_code == 200, mon.text
        data = mon.json()
        assert data["probed"] is True
        assert data["status"] in {"healthy", "degraded", "unhealthy"}
        assert {
            "vector_index",
            "lexical_index",
            "reranker",
            "graph_rag",
            "modern_rag",
            "session_store",
            "ingestion_pipeline",
            "request_boundary",
            "runtime_resources",
        } <= set(data["components"])
        assert data["traffic"]["total_requests"] >= 2
        assert data["traffic"]["status_classes"]["4xx"] >= 1

        traces = client.get("/api/admin/monitoring/traces", headers=admin_hdr, params={"only_errors": "true"})
        assert traces.status_code == 200
        tb = traces.json()
        assert "traces" in tb and "http_errors" in tb
        assert any(err["status"] == 400 for err in tb["http_errors"])

        # Prometheus 文本端点与 ?format=prometheus 双入口验证
        for url in ("/metrics/prometheus", "/metrics?format=prometheus"):
            prom_res = client.get(url)
            assert prom_res.status_code == 200
            assert "text/plain" in prom_res.headers.get("content-type", "")
            assert "pcb_rag_up" in prom_res.text
            assert "pcb_rag_requests_total" in prom_res.text

        # 鉴权明细包含告警数与实时流量摘要
        detail = client.get("/health/detail", headers=user_hdr)
        assert detail.status_code == 200
        db = detail.json()
        assert "overall_status" in db and "alerts_count" in db and "traffic" in db and "resources" in db
