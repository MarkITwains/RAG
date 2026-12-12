"""HippoRAG 2 式实体-段落二部图 Personalized PageRank 多跳检索单元测试。"""

from __future__ import annotations

import ast
import importlib

import pytest

pytest.importorskip("llama_index.core")
from llama_index.core.schema import TextNode  # noqa: E402

from pcb_rag.graph_ppr import build_entity_passage_graph, hipporag_ppr_retrieve  # noqa: E402
from pcb_rag.graph_rag import KnowledgeGraph, Triple  # noqa: E402
from pcb_rag.graph_semantic import GraphEvidenceRetriever  # noqa: E402


def _multi_hop_graph() -> KnowledgeGraph:
    graph = KnowledgeGraph()
    graph.add_triple(Triple("黑盘", "发生在", "化学镍金", chunk_id="hop1", weight=2.0, revision="r1"))
    graph.add_triple(Triple("化学镍金", "对应标准", "IPC-4552", chunk_id="hop2", weight=2.0, revision="r1"))
    graph.add_triple(Triple("IPC-4552", "要求", "磷含量7%~10%", chunk_id="hop3", weight=2.0, revision="r1"))
    graph.add_triple(Triple("阻焊油墨", "颜色", "绿色", chunk_id="unrelated", weight=2.0, revision="r1"))
    return graph


class TestHippoRagPPRCore:
    def test_ppr_discovers_multi_hop_passages_and_excludes_unrelated_component(self):
        graph = _multi_hop_graph()
        adj, _, _ = build_entity_passage_graph(graph)
        assert ("E", "黑盘") in adj and ("P", "hop3") in adj

        result = hipporag_ppr_retrieve(graph, {"黑盘": 1.0}, top_k=5)
        assert result.converged is True
        ids = [item["chunk_id"] for item in result.passages]
        assert ids[:3] == ["hop1", "hop2", "hop3"]
        assert "unrelated" not in ids
        assert result.passages[1]["route"] == "hipporag_ppr"
        assert "IPC-4552" in result.passages[1]["activated_entities"]

    def test_passage_seeds_anchor_hipporag2_diffusion(self):
        graph = _multi_hop_graph()
        # 仅给 hop2 作为语义段落种子，PPR 应能经由化学镍金/IPC-4552 联想到 hop1 与 hop3
        result = hipporag_ppr_retrieve(graph, {}, passage_seeds={"hop2": 1.0}, passage_seed_weight=1.0, top_k=5)
        ids = {item["chunk_id"] for item in result.passages}
        assert {"hop1", "hop2", "hop3"} <= ids
        assert "unrelated" not in ids

    def test_graph_ppr_module_has_no_heavy_toplevel_imports(self):
        module = importlib.import_module("pcb_rag.graph_ppr")
        tree = ast.parse(open(module.__file__, encoding="utf-8").read())
        imports: list[str] = []
        for node in tree.body:
            if isinstance(node, ast.Import):
                imports.extend(a.name for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imports.append(node.module)
        heavy = {"torch", "llama_index", "pymilvus", "transformers", "sentence_transformers"}
        assert not [imp for imp in imports if imp.split(".")[0] in heavy]


class TestGraphSemanticPPRIntegration:
    def test_retrieve_sources_uses_ppr_to_recover_multi_hop_evidence(self):
        graph = _multi_hop_graph()
        nodes = {
            cid: TextNode(id_=cid, text=f"正文-{cid}", metadata={"revision": "r1"})
            for cid in ("hop1", "hop2", "hop3", "unrelated")
        }
        retriever = GraphEvidenceRetriever(graph)
        results = retriever.retrieve_sources("黑盘原因分析", lambda ids: [nodes[i] for i in ids if i in nodes], top_k=3)
        by_id = {item.node.id_: item.node for item in results}
        assert "hop1" in by_id
        assert "hop2" in by_id
        assert by_id["hop1"].metadata["graph_route"] == "entity_name"
        assert by_id["hop2"].metadata["graph_route"] == "hipporag_ppr"
        assert "unrelated" not in by_id

    def test_retrieve_ppr_enforces_acl_and_revision(self):
        graph = _multi_hop_graph()
        nodes = {
            "hop1": TextNode(id_="hop1", text="公开", metadata={"revision": "r1", "allowed": True}),
            "hop2": TextNode(id_="hop2", text="私密", metadata={"revision": "r1", "allowed": False}),
            "hop3": TextNode(id_="hop3", text="旧版", metadata={"revision": "r0", "allowed": True}),
        }
        retriever = GraphEvidenceRetriever(graph)
        results = retriever.retrieve_ppr(
            "黑盘",
            lambda ids: [nodes[i] for i in ids if i in nodes],
            top_k=5,
            allowed=lambda items: [n for n in items if n.metadata.get("allowed")],
        )
        assert [item.node.id_ for item in results] == ["hop1"]
        assert results[0].node.metadata["graph_route"] == "hipporag_ppr"
