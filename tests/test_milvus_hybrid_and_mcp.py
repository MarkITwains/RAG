"""Milvus 2.6 原生 BM25/Hybrid 适配与 RAG-as-MCP Server 协议回归测试。"""

from __future__ import annotations

import io
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from pcb_rag.mcp_server import PCBRagMCPServer
from pcb_rag.milvus_hybrid import (
    MilvusBM25Retriever,
    MilvusHybridRetriever,
    compile_milvus_filter_expr,
    ensure_bm25_hybrid_collection,
    has_native_bm25_support,
)


class _FakeMilvusClient:
    def __init__(self, *, has_bm25: bool = True):
        self.has_bm25 = has_bm25
        self.created = None
        self.search_calls: list[dict] = []
        self.hybrid_calls: list[dict] = []

    def has_collection(self, collection_name: str) -> bool:
        return self.created is not None and self.created["collection_name"] == collection_name

    def create_schema(self, **kwargs):
        return SimpleNamespace(
            kwargs=kwargs, fields=[], functions=[], add_field=lambda **f: None, add_function=lambda fn: None
        )

    def prepare_index_params(self):
        items: list[dict] = []
        return SimpleNamespace(items=items, add_index=lambda **kw: items.append(kw))

    def create_collection(self, **kwargs):
        self.created = kwargs

    def describe_collection(self, collection_name: str):
        if not self.has_bm25:
            return {"fields": [{"name": "id"}, {"name": "text"}, {"name": "embedding"}]}
        return {
            "fields": [
                {"name": "id"},
                {"name": "text"},
                {"name": "embedding"},
                {"name": "sparse_bm25"},
            ],
            "functions": [{"name": "text_bm25_emb", "output_field_names": ["sparse_bm25"]}],
        }

    def search(self, **kwargs):
        self.search_calls.append(kwargs)
        return [
            [
                {
                    "id": "m1",
                    "distance": 4.2,
                    "entity": {
                        "id": "m1",
                        "text": "镀金层厚度应不小于 0.05 μm。",
                        "source_path": "GBT4677-2002.txt",
                        "tenant_id": "acme",
                    },
                }
            ]
        ]

    def hybrid_search(self, **kwargs):
        self.hybrid_calls.append(kwargs)
        return [
            [
                {
                    "id": "h1",
                    "distance": 0.92,
                    "entity": {
                        "id": "h1",
                        "text": "外层铜厚应不小于 35 μm。",
                        "source_path": "IPC-6012E.txt",
                    },
                }
            ]
        ]


class TestMilvus26HybridAdapter:
    def test_compile_nested_acl_filter_expression(self):
        li = pytest.importorskip("llama_index.core.vector_stores.types")
        from pcb_rag.security import merge_filters

        biz = li.MetadataFilters(
            filters=[li.MetadataFilter(key="vendor", value="JLCPCB", operator=li.FilterOperator.EQ)]
        )
        acl = li.MetadataFilters(
            filters=[
                li.MetadataFilter(key="tenant_id", value="acme", operator=li.FilterOperator.EQ),
                li.MetadataFilter(key="visibility", value="public", operator=li.FilterOperator.EQ),
            ],
            condition=li.FilterCondition.OR,
        )
        expr = compile_milvus_filter_expr(merge_filters(biz, acl))
        assert 'vendor == "JLCPCB"' in expr
        assert 'tenant_id == "acme" or visibility == "public"' in expr
        assert " and " in expr

    def test_detects_and_creates_bm25_hybrid_collection(self):
        legacy_client = _FakeMilvusClient(has_bm25=False)
        assert has_native_bm25_support(legacy_client, "pcb_kb") is False

        modern_client = _FakeMilvusClient(has_bm25=True)
        assert has_native_bm25_support(modern_client, "pcb_kb") is True

        captured_fields: list[dict] = []
        captured_fns: list[object] = []

        class _SchemaClient(_FakeMilvusClient):
            def create_schema(self, **kwargs):
                return SimpleNamespace(
                    kwargs=kwargs,
                    add_field=lambda **f: captured_fields.append(f),
                    add_function=lambda fn: captured_fns.append(fn),
                )

        sc = _SchemaClient()
        assert ensure_bm25_hybrid_collection(sc, "pcb_hybrid", dim=1024, analyzer="chinese") is True
        assert ensure_bm25_hybrid_collection(sc, "pcb_hybrid", dim=1024) is False
        text_field = next(f for f in captured_fields if f["field_name"] == "text")
        assert text_field["enable_analyzer"] is True
        assert text_field["analyzer_params"] == {"type": "chinese"}
        assert len(captured_fns) == 1
        assert any(idx["metric_type"] == "BM25" for idx in sc.created["index_params"].items)

    def test_bm25_and_hybrid_retrievers_push_filters_and_hydrate_nodes(self):
        li = pytest.importorskip("llama_index.core.vector_stores.types")
        client = _FakeMilvusClient(has_bm25=True)
        filters = li.MetadataFilters(
            filters=[li.MetadataFilter(key="tenant_id", value="acme", operator=li.FilterOperator.EQ)]
        )

        bm25 = MilvusBM25Retriever(client, "pcb_kb", similarity_top_k=5, filters=filters)
        out = bm25.retrieve("镀金层厚度")
        assert [item.node.id_ for item in out] == ["m1"]
        assert client.search_calls[0]["anns_field"] == "sparse_bm25"
        assert client.search_calls[0]["search_params"] == {"metric_type": "BM25"}
        assert client.search_calls[0]["filter"] == 'tenant_id == "acme"'

        embed = SimpleNamespace(get_query_embedding=lambda q: [0.1, 0.2, 0.3])
        hybrid = MilvusHybridRetriever(client, "pcb_kb", embed, similarity_top_k=5, filters=filters, ranker="weighted")
        hout = hybrid.retrieve("外层铜厚")
        assert [item.node.id_ for item in hout] == ["h1"]
        assert len(client.hybrid_calls) == 1
        reqs = client.hybrid_calls[0]["reqs"]
        assert [r.anns_field for r in reqs] == ["embedding", "sparse_bm25"]
        assert all(r.expr == 'tenant_id == "acme"' for r in reqs)

    def test_pipeline_supports_milvus_bm25_and_auto_fallback(self, offline_pipeline):
        fixture = offline_pipeline
        client = _FakeMilvusClient(has_bm25=True)
        fixture.pipeline.state["store"] = SimpleNamespace(client=client, collection_name="pcb_kb")
        fixture.pipeline.config = replace(
            fixture.pipeline.config,
            lexical_enabled=True,
            lexical_backend="milvus_bm25",
            mode="bm25",
        )
        res = fixture.pipeline.retrieve("镀金层", top_k=2)
        assert [item.node.id_ for item in res.nodes] == ["m1"]

        # 旧集合在 auto 模式下平滑回退到本地 BM25，不报错
        fixture.pipeline.state["store"] = SimpleNamespace(
            client=_FakeMilvusClient(has_bm25=False), collection_name="pcb_kb"
        )
        fixture.pipeline.state["bm25_index"] = fixture.build_lexical(fixture.docs)
        fixture.pipeline.config = replace(fixture.pipeline.config, lexical_backend="auto")
        fallback_res = fixture.pipeline.retrieve("铜厚", top_k=2)
        assert fallback_res.nodes

    def test_pipeline_resolves_store_from_index_and_supports_single_rpc_hybrid(self, offline_pipeline, monkeypatch):
        from pcb_rag.milvus_hybrid import prepare_milvus_collection

        fixture = offline_pipeline
        client = _FakeMilvusClient(has_bm25=True)
        # 模拟线上初始化路径：未显式写 state["store"]，只挂在 index.storage_context.vector_store
        fixture.pipeline.state.pop("store", None)
        fixture.pipeline.state["index"].storage_context = SimpleNamespace(
            vector_store=SimpleNamespace(client=client, collection_name="pcb_kb")
        )
        fixture.pipeline.state["embed_model"] = SimpleNamespace(get_query_embedding=lambda q: [0.1, 0.2, 0.3])
        fixture.pipeline.config = replace(
            fixture.pipeline.config,
            lexical_enabled=True,
            lexical_backend="milvus_hybrid",
            mode="production",
        )
        res = fixture.pipeline.retrieve("外层铜厚", top_k=2)
        assert [item.node.id_ for item in res.nodes] == ["h1"]
        assert len(client.hybrid_calls) == 1
        assert res.routes.get("milvus_hybrid") == "ok"
        assert res.routes.get("bm25") == "merged_into_milvus_hybrid"

        # prepare_milvus_collection 按开关决定是否建原生 BM25 集合
        sc_fields: list[dict] = []

        class _SchemaClient(_FakeMilvusClient):
            def create_schema(self, **kwargs):
                return SimpleNamespace(
                    kwargs=kwargs,
                    add_field=lambda **f: sc_fields.append(f),
                    add_function=lambda fn: None,
                )

        sc = _SchemaClient()
        monkeypatch.setenv("MILVUS_NATIVE_BM25_SCHEMA", "0")
        assert prepare_milvus_collection(sc, "pcb_new", dim=512) is False
        monkeypatch.setenv("MILVUS_NATIVE_BM25_SCHEMA", "1")
        assert prepare_milvus_collection(sc, "pcb_new", dim=512, dense_field="vec") is True
        assert any(f["field_name"] == "vec" for f in sc_fields)


class TestPCBRagMCPServer:
    def test_mcp_protocol_handshake_tools_resources_and_stdio(self, offline_pipeline):
        from pcb_rag.engine import KnowledgeBase
        from pcb_rag.graph_rag import KnowledgeGraph, Triple

        fixture = offline_pipeline
        graph = KnowledgeGraph()
        graph.add_triple(Triple("黑盘", "发生在", "化学镍金", chunk_id="real", weight=2.0))
        graph.add_triple(Triple("化学镍金", "对应标准", "IPC-4552", chunk_id="low", weight=2.0))
        fixture.pipeline.state["graph"] = graph

        kb = KnowledgeBase(auto_init=False, pipeline=fixture.pipeline)
        server = PCBRagMCPServer(kb_factory=lambda: kb)

        init_resp = server.handle_message(
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}}
        )
        assert init_resp["result"]["serverInfo"]["name"] == "pcb-rag"
        assert server.handle_message({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None

        tools_resp = server.handle_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        tool_names = {t["name"] for t in tools_resp["result"]["tools"]}
        assert {
            "search_knowledge",
            "ask_knowledge",
            "verify_citations",
            "explore_entity",
            "check_fact_conflicts",
            "knowledge_status",
        } <= tool_names

        # verify_citations 工具调用
        verify_resp = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "verify_citations",
                    "arguments": {
                        "answer": "外层铜厚应不小于 35 μm[1]。",
                        "evidences": [{"index": 1, "text": "外层最小铜厚应不小于 35 μm。"}],
                    },
                },
            }
        )
        assert verify_resp["result"]["isError"] is False
        assert verify_resp["result"]["structuredContent"]["summary"]["supported"] == 1

        # check_fact_conflicts 工具调用
        conflict_resp = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "check_fact_conflicts",
                    "arguments": {"text": "IPC-6012D 铜厚不小于 18 μm。\nIPC-6012E 铜厚不小于 35 μm。"},
                },
            }
        )
        assert conflict_resp["result"]["structuredContent"]["conflict_count"] == 1

        # explore_entity 附带 HippoRAG PPR 多跳实体
        explore_resp = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {"name": "explore_entity", "arguments": {"entity": "黑盘", "include_ppr": True}},
            }
        )
        explore_data = explore_resp["result"]["structuredContent"]
        assert explore_data["found"] is True
        assert any(row["entity"] == "IPC-4552" for row in explore_data["ppr_entities"])

        # stdio 帧收发与错误码
        stdin = io.StringIO(
            json.dumps({"jsonrpc": "2.0", "id": 10, "method": "ping"})
            + "\n"
            + json.dumps(
                {"jsonrpc": "2.0", "id": 11, "method": "resources/read", "params": {"uri": "pcb-rag://health"}}
            )
            + "\n"
            + json.dumps({"jsonrpc": "2.0", "id": 12, "method": "unknown/method"})
            + "\nnot-valid-json\n"
        )
        stdout = io.StringIO()
        assert server.serve_stdio(stdin=stdin, stdout=stdout) == 0
        lines = [json.loads(line) for line in stdout.getvalue().splitlines() if line.strip()]
        assert lines[0] == {"jsonrpc": "2.0", "id": 10, "result": {}}
        assert lines[1]["id"] == 11 and lines[1]["result"]["contents"][0]["uri"] == "pcb-rag://health"
        assert lines[2]["error"]["code"] == -32601
        assert lines[3]["error"]["code"] == -32700
