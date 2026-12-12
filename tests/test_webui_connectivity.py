"""Web 端前后端联通性、参数契约对齐与 SSE 会话联动回归测试。"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from pcb_rag import security
from pcb_rag.sessions import SessionManager

_WEBUI_DIR = Path(__file__).resolve().parent.parent / "src" / "pcb_rag" / "webui"


@pytest.fixture
def web_client(offline_pipeline, monkeypatch, tmp_path):
    from pcb_rag import api_server as api

    monkeypatch.setattr(api, "API_TOKEN", "webui-isolated-service-token")
    monkeypatch.setattr(api, "_app_state", offline_pipeline.pipeline.state)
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
                    "alice": {"tenant_id": "A", "user_id": "alice"},
                    "bob": {"tenant_id": "A", "user_id": "bob"},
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


def _parse_sse(body: str):
    events = []
    for block in re.split(r"\r?\n\r?\n", body):
        if not block.strip():
            continue
        ev = "message"
        data_lines = []
        for line in block.splitlines():
            if line.startswith("event:"):
                ev = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].strip())
        if data_lines:
            events.append((ev, json.loads("\n".join(data_lines))))
    return events


class TestWebUiStaticAndContractAlignment:
    def test_web_pages_and_favicon_serve_cleanly(self, web_client):
        client, _, _ = web_client
        for path in ("/", "/ui", "/manage"):
            res = client.get(path)
            assert res.status_code == 200, path
            assert "text/html" in res.headers.get("content-type", "")
            assert "pcb_rag_token" in res.text

        fav = client.get("/favicon.ico")
        assert fav.status_code == 200
        assert "image/svg+xml" in fav.headers.get("content-type", "")
        assert "<svg" in fav.text

    def test_all_frontend_api_paths_match_registered_backend_routes(self, web_client):
        _, api, _ = web_client
        registered_paths = {getattr(r, "path", "") for r in api.app.routes}

        index_html = (_WEBUI_DIR / "index.html").read_text(encoding="utf-8")
        manage_html = (_WEBUI_DIR / "manage.html").read_text(encoding="utf-8")

        # 两页互跳导航、零原生 confirm/alert 弹窗
        assert 'href="/manage"' in index_html
        assert 'href="/ui"' in manage_html
        for html in (index_html, manage_html):
            assert "window.confirm(" not in html
            assert "window.alert(" not in html
            assert not re.search(r"(?<![.\w])confirm\(", html)

        # 提取前端引用的所有静态 API 路径并逐一验证已在 FastAPI 注册
        pattern = re.compile(r"""["'](/(?:api|health|metrics|mcp)[a-zA-Z0-9_/\-]*)["']""")
        referenced = set(pattern.findall(index_html)) | set(pattern.findall(manage_html))
        assert "/api/ask/stream" in referenced
        assert "/api/admin/monitoring" in referenced
        assert "/api/admin/monitoring/traces" in referenced
        assert "/metrics/prometheus" in referenced
        assert "/api/admin/cleaning/preview" in referenced
        assert "/api/admin/cleanup/preview" in referenced
        assert "/api/admin/cleanup" in referenced
        assert "/api/sessions" in referenced
        assert "/health/detail" in referenced
        assert "/metrics" in referenced
        # 去 Dify 化：前端不得再出现 DIFY_API_TOKEN 或 /retrieval
        assert "DIFY_API_TOKEN" not in index_html
        assert "DIFY_API_TOKEN" not in manage_html
        assert "/retrieval" not in referenced

        for ref in referenced:
            if ref.endswith("/"):
                # 动态参数前缀（如 /api/session/）必须对应一个带路径参数的后端路由
                assert any(p.startswith(ref) and "{" in p for p in registered_paths), f"unmatched prefix {ref}"
            else:
                assert ref in registered_paths, f"frontend calls unregistered route: {ref}"

    def test_topk_input_max_matches_backend_askreq_validation(self, web_client):
        _, api, _ = web_client
        index_html = (_WEBUI_DIR / "index.html").read_text(encoding="utf-8")
        match = re.search(r'id="topK"[^>]*max="(\d+)"', index_html)
        assert match is not None, "topK input max attribute missing"
        ui_max = int(match.group(1))

        # 从 Pydantic AskReq 提取 le 约束，防止前后端范围漂移导致 422
        top_k_field = api.AskReq.model_fields["top_k"]
        le_values = [
            getattr(meta, "le", None) for meta in top_k_field.metadata if getattr(meta, "le", None) is not None
        ]
        assert le_values and ui_max <= le_values[0]


class TestStreamSessionAndSelfRagConnectivity:
    def test_stream_persists_server_session_and_enforces_owner(self, web_client):
        client, _, _ = web_client
        alice_hdr = {"Authorization": "Bearer alice"}
        bob_hdr = {"Authorization": "Bearer bob"}

        created = client.post("/api/session/create", headers=alice_hdr)
        assert created.status_code == 200
        sid = created.json()["session_id"]

        stream_res = client.post(
            "/api/ask/stream",
            headers=alice_hdr,
            json={"query": "铜厚", "session_id": sid, "top_k": 5},
        )
        assert stream_res.status_code == 200
        events = dict(_parse_sse(stream_res.text))
        assert events["sources"]["session_id"] == sid
        assert events["done"]["session_id"] == sid
        assert events["token"]["text"]

        # 服务端会话已持久化本轮问答
        hist = client.get(f"/api/session/{sid}", headers=alice_hdr)
        assert hist.status_code == 200
        assert hist.json()["message_count"] == 2

        # 其他租户/用户不得借用该 session_id（必须在流开始前返回 404）
        denied = client.post(
            "/api/ask/stream",
            headers=bob_hdr,
            json={"query": "铜厚", "session_id": sid, "top_k": 5},
        )
        assert denied.status_code == 404

    def test_stream_supports_use_self_rag_toggle(self, web_client, monkeypatch):
        from pcb_rag import query as q

        client, api, _ = web_client
        monkeypatch.setattr(api, "SELF_RAG_ENABLED", True)
        monkeypatch.setattr(q, "SELF_RAG_ENABLED", True)
        monkeypatch.setattr(q, "SELF_RAG_MAX_ITERATIONS", 2)
        monkeypatch.setattr(
            q,
            "_agentic_plan",
            lambda query, docs, llm, used: {"sufficient": True, "next_query": "", "reason": "ok"},
        )
        monkeypatch.setattr(q, "self_rag_evaluate", lambda *args: {"overall": 4})

        res = client.post(
            "/api/ask/stream",
            headers={"Authorization": "Bearer alice"},
            json={"query": "铜厚", "top_k": 5, "use_self_rag": True},
        )
        assert res.status_code == 200
        events = dict(_parse_sse(res.text))
        assert events["sources"].get("self_rag") is True
        assert events["done"].get("self_rag") is True
        assert events["token"]["text"]


class TestManageWorkbenchEndpointsSchema:
    def test_manage_endpoints_return_expected_fields(self, web_client):
        client, _, _ = web_client
        admin_hdr = {"Authorization": "Bearer admin"}

        health = client.get("/health/detail", headers=admin_hdr)
        assert health.status_code == 200
        hd = health.json()
        assert {"index_ready", "bm25_ready", "rerank_ready", "session_manager", "modern_rag"} <= set(hd)

        metrics = client.get("/metrics")
        assert metrics.status_code == 200
        assert {"counters", "histograms"} <= set(metrics.json())

        status = client.get("/api/admin/status", headers=admin_hdr)
        assert status.status_code == 200
        assert {"revision", "collection", "documents", "stages", "retry_available", "job"} <= set(status.json())

        cleaning = client.post(
            "/api/admin/cleaning/preview",
            headers=admin_hdr,
            json={"profile": "pcb_standard", "text": "GB/T 4721一2021 厚度 0 · 05 mm，差分阻抗 100 Ω。" * 3},
        )
        assert cleaning.status_code == 200
        cb = cleaning.json()
        assert cb["mode"] == "text"
        assert "GB/T 4721-2021" in cb["cleaned_text"]
        assert "0.05 mm" in cb["cleaned_text"]

        cleanup = client.post(
            "/api/admin/cleanup",
            headers=admin_hdr,
            json={"dry_run": True, "targets": ["caches", "sessions"]},
        )
        assert cleanup.status_code == 200
        assert cleanup.json()["dry_run"] is True
        assert {"totals", "protected", "categories"} <= set(cleanup.json())

        graph = client.get("/api/graph/neighbors", headers=admin_hdr, params={"entity": "镀金层厚度"})
        assert graph.status_code == 200
        assert {"entity", "found", "relations"} <= set(graph.json())
