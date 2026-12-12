"""P2 回归测试：MCP Streamable HTTP（含 2026 无状态规范与目录树工具）与 Milvus 2.6 MAX_SIM 多向量检索。"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

from fastapi.testclient import TestClient
from llama_index.core.schema import TextNode

from pcb_rag import api_server as api
from pcb_rag.mcp_server import PCBRagMCPServer, SUPPORTED_PROTOCOL_VERSIONS
from pcb_rag.multivector import (
    ColVisionApiClient,
    JinaV4MultiVectorClient,
    MilvusMultiVectorRetriever,
    ensure_multivector_collection,
    has_multivector_support,
    select_visual_pages,
    upsert_multivector_items,
)
from pcb_rag.pdf_parser import triage_pdf_page
from pcb_rag.toc_tree import build_toc_tree_from_nodes


class _FakeMVClient:
    def __init__(self, *, has_mv: bool = True):
        self.has_mv = has_mv
        self.created = None
        self.upserted: list[dict] = []
        self.search_calls: list[dict] = []

    def has_collection(self, collection_name: str) -> bool:
        return self.created is not None and self.created["collection_name"] == collection_name

    def create_schema(self, **kwargs):
        fields: list[dict] = []
        return SimpleNamespace(kwargs=kwargs, fields=fields, add_field=lambda **f: fields.append(f))

    def create_struct_field_schema(self):
        fields: list[dict] = []
        return SimpleNamespace(fields=fields, add_field=lambda **f: fields.append(f))

    def prepare_index_params(self):
        items: list[dict] = []
        return SimpleNamespace(items=items, add_index=lambda **kw: items.append(kw))

    def create_collection(self, **kwargs):
        self.created = kwargs

    def describe_collection(self, collection_name: str):
        if not self.has_mv:
            return {"fields": [{"name": "id"}, {"name": "embedding"}]}
        return {"fields": [{"name": "id"}], "struct_array_fields": [{"name": "patches"}]}

    def upsert(self, collection_name: str, data: list[dict]):
        self.upserted.extend(data)

    def search(self, **kwargs):
        self.search_calls.append(kwargs)
        return [
            [
                {
                    "id": "page_12",
                    "distance": 18.4,
                    "entity": {
                        "id": "page_12",
                        "chunk_id": "mv_p12",
                        "text": "6 层 PCB 差分阻抗 100 Ω 叠层结构图（第 12 页）",
                        "source_path": "stackup_guide.pdf",
                        "page_label": "12",
                        "modality": "visual_page",
                        "tenant_id": "acme",
                    },
                }
            ]
        ]


class TestMCPStreamableHTTP:
    def test_stateless_http_discover_batch_version_negotiation_and_toc_tool(self, offline_pipeline, monkeypatch):
        fixture = offline_pipeline
        toc = build_toc_tree_from_nodes(
            [
                TextNode(
                    id_="c_ipc",
                    text="IPC-6012E 3.6 孔壁最小铜厚为 25 μm。",
                    metadata={
                        "doc_node_id": "ipc",
                        "source_path": "IPC-6012E.pdf",
                        "parent_title": "3.6 孔壁铜厚",
                        "page_label": "18",
                        "node_level": "child",
                    },
                )
            ],
            revision="rev-p2",
        )
        fixture.pipeline.state["toc_tree"] = toc

        monkeypatch.setattr(api, "API_TOKEN", "test-mcp-token-123456")
        monkeypatch.setattr(api, "get_pipeline", lambda: fixture.pipeline)
        monkeypatch.setattr(api, "_app_state", fixture.pipeline.state)

        client = TestClient(api.app)
        auth = {"Authorization": "Bearer test-mcp-token-123456"}

        # 未鉴权拒绝
        assert client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "ping"}).status_code == 401

        # GET /mcp 能力探针
        info = client.get("/mcp", headers=auth)
        assert info.status_code == 200
        assert info.json()["stateless"] is True
        assert "2026-07-28" in info.json()["supportedProtocolVersions"]

        # 2026 无状态 server/discover
        disc = client.post(
            "/mcp",
            headers={**auth, "MCP-Protocol-Version": "2026-07-28"},
            json={"jsonrpc": "2.0", "id": 1, "method": "server/discover"},
        )
        assert disc.status_code == 200
        assert disc.headers["MCP-Protocol-Version"] == "2026-07-28"
        tool_names = {t["name"] for t in disc.json()["result"]["tools"]}
        assert "browse_document_tree" in tool_names

        # 调用新工具 browse_document_tree (outline + search)
        outline_res = client.post(
            "/mcp",
            headers=auth,
            json={
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "browse_document_tree", "arguments": {"action": "outline"}},
            },
        )
        assert outline_res.status_code == 200
        assert outline_res.json()["result"]["structuredContent"]["documents"][0]["title"] == "IPC-6012E"

        search_res = client.post(
            "/mcp",
            headers=auth,
            json={
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "browse_document_tree",
                    "arguments": {"action": "search", "query": "IPC-6012E 3.6 孔壁铜厚"},
                },
            },
        )
        assert search_res.status_code == 200
        assert search_res.json()["result"]["structuredContent"]["hits"][0]["chunk_id"] == "c_ipc"

        # JSON-RPC Batch 与通知 202
        batch = client.post(
            "/mcp",
            headers=auth,
            json=[
                {"jsonrpc": "2.0", "id": 10, "method": "ping"},
                {"jsonrpc": "2.0", "method": "notifications/initialized"},
            ],
        )
        assert batch.status_code == 200
        assert batch.json() == [{"jsonrpc": "2.0", "id": 10, "result": {}}]

        notif = client.post("/mcp", headers=auth, json={"jsonrpc": "2.0", "method": "notifications/initialized"})
        assert notif.status_code == 202

        # 未知协议版本返回标准 -32022 错误码
        bad_ver = client.post(
            "/mcp",
            headers={**auth, "MCP-Protocol-Version": "2099-01-01"},
            json={"jsonrpc": "2.0", "id": 9, "method": "ping"},
        )
        assert bad_ver.status_code == 400
        assert bad_ver.json()["error"]["code"] == -32022
        assert bad_ver.json()["error"]["data"]["supportedProtocolVersions"] == list(SUPPORTED_PROTOCOL_VERSIONS)

        # _meta 未知版本同样返回 -32022
        srv = PCBRagMCPServer()
        meta_err = srv.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 11,
                "method": "ping",
                "params": {"_meta": {"io.modelcontextprotocol/protocolVersion": "1999-01-01"}},
            }
        )
        assert meta_err["error"]["code"] == -32022


class TestMilvus26MultiVectorAndVisualRAG:
    def test_collection_schema_upsert_and_api_clients(self, monkeypatch):
        mv_client = _FakeMVClient(has_mv=False)
        assert has_multivector_support(mv_client, "pcb_mv") is False
        assert ensure_multivector_collection(mv_client, "pcb_mv", dim=4, metric_type="MAX_SIM_COSINE") is True
        assert ensure_multivector_collection(mv_client, "pcb_mv", dim=4) is False
        assert mv_client.created["index_params"].items[0]["field_name"] == "patches[vec]"
        assert mv_client.created["index_params"].items[0]["metric_type"] == "MAX_SIM_COSINE"

        written = upsert_multivector_items(
            mv_client,
            "pcb_mv",
            [{"id": "p1", "text": "叠层图", "source_path": "a.pdf", "page_label": "3", "tenant_id": "acme"}],
            [[[0.1, 0.2, 0.3, 0.4], [0.5, 0.6, 0.7, 0.8]]],
        )
        assert written == 1
        assert len(mv_client.upserted[0]["patches"]) == 2

        posted = []

        class _Resp:
            def __init__(self, body):
                self._body = body

            def raise_for_status(self):
                return None

            def json(self):
                return self._body

        def fake_post(url, json=None, headers=None, timeout=None):
            posted.append((url, json))
            if "jina" in url:
                return _Resp({"data": [{"index": 0, "embeddings": [[0.1, 0.2], [0.3, 0.4]]}]})
            return _Resp({"embeddings": [[[0.5, 0.6], [0.7, 0.8]]]})

        monkeypatch.setattr("requests.post", fake_post)

        jina_mv = JinaV4MultiVectorClient(api_key="jk", dim=2)
        q_vecs = jina_mv.embed_query_multivector("6 层板叠层")
        assert len(q_vecs) == 2
        assert posted[-1][1]["output_type"] == "multi_vector"
        assert posted[-1][1]["task"] == "retrieval.query"

        img_vecs = jina_mv.embed_images_multivector([b"\x89PNG\r\n"])
        assert len(img_vecs) == 1
        assert posted[-1][1]["input"][0]["image"].startswith("data:image/png;base64,")

        col_client = ColVisionApiClient(api_url="https://colvision.internal/embed", dim=2)
        assert len(col_client.embed_query_multivector("阻抗曲线")) == 2

    def test_selective_visual_pages_and_pipeline_multivector_route(self, offline_pipeline):
        pages = [
            {
                "page": 1,
                "text": "纯文字前言内容" * 30,
                "triage": triage_pdf_page("纯文字前言内容" * 30),
                "png_bytes": b"p1",
            },
            {
                "page": 2,
                "text": "图 3 叠层剖面",
                "triage": triage_pdf_page("图 3 叠层剖面", image_count=1, image_coverage=0.6),
                "png_bytes": b"p2",
            },
        ]
        visual = select_visual_pages("guide.pdf", page_extractor=lambda _p: pages)
        assert [v["page"] for v in visual] == [2]

        client = _FakeMVClient(has_mv=True)
        embed = SimpleNamespace(embed_query_multivector=lambda q: [[0.1, 0.2], [0.3, 0.4]])
        retriever = MilvusMultiVectorRetriever(client, "pcb_mv", embed, similarity_top_k=4)
        hits = retriever.retrieve("6 层板叠层结构")
        assert [h.node.id_ for h in hits] == ["mv_p12"]
        assert client.search_calls[0]["anns_field"] == "patches[vec]"
        assert client.search_calls[0]["search_params"] == {"metric_type": "MAX_SIM_COSINE"}

        fixture = offline_pipeline
        fixture.pipeline.state["store"] = SimpleNamespace(client=client, collection_name="pcb_kb")
        fixture.pipeline.state["multivector_client"] = embed
        fixture.pipeline.config = replace(
            fixture.pipeline.config,
            multivector_enabled=True,
            multivector_collection="pcb_mv",
            multivector_weight=0.7,
        )
        run = fixture.pipeline.retrieve("6 层板叠层", top_k=3)
        assert run.routes.get("multivector") == "ok"
        assert any(item.node.id_ == "mv_p12" for item in run.nodes)
