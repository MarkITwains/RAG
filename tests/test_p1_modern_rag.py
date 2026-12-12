"""P1 现代 RAG 能力回归测试：分流 PDF 解析、PageIndex 目录树、语境向量化、Voyage/指令精排、CRAG 与 Prompt Caching。"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

from llama_index.core.schema import TextNode

from pcb_rag import api_clients
from pcb_rag.contextual_embeddings import (
    JinaV4Embedding,
    VoyageContextEmbedding,
    embed_nodes_grouped_by_parent,
)
from pcb_rag.crag import assess_retrieval_confidence
from pcb_rag.embedding_contract import resolve_embedding_provider
from pcb_rag.evidence import build_generation_request, split_prompt_for_cache
from pcb_rag.ingestion import run_ingestion
from pcb_rag.pdf_parser import parse_pdf_documents, triage_pdf_page
from pcb_rag.revisions import RevisionStore, pipeline_fingerprints
from pcb_rag.toc_tree import TocTreeIndex, build_toc_tree_from_nodes, parse_section_hierarchy
from pcb_rag.usage import finish_usage, model_complete


class TestSmartPDFParser:
    def test_triage_separates_fast_text_and_complex_pages(self):
        fast = triage_pdf_page("这是一页标准的纯数字 PCB 设计规范正文内容，包含足够的文字长度且没有扫描图或表格。" * 4)
        assert fast.route == "fast_text"
        assert fast.reasons == ()

        scanned = triage_pdf_page("图 1", image_count=1, image_coverage=0.72)
        assert scanned.route == "complex_layout"
        assert "scanned_or_image_heavy" in scanned.reasons
        assert "high_image_coverage" in scanned.reasons

        formula_table = triage_pdf_page("Z_0 = 50 Ω, Z_diff = 100 Ω, ε_r = 4.2, tan δ = 0.02", table_count=1)
        assert formula_table.route == "complex_layout"
        assert "structured_table" in formula_table.reasons
        assert "dense_formula" in formula_table.reasons

    def test_vlm_triage_routes_only_complex_pages_and_falls_back(self):
        pages = [
            {
                "page": 1,
                "text": "纯文本目录说明" * 20,
                "triage": triage_pdf_page("纯文本目录说明" * 20),
                "png_bytes": b"p1",
            },
            {
                "page": 2,
                "text": "图2",
                "triage": triage_pdf_page("图2", image_count=1, image_coverage=0.8),
                "png_bytes": b"p2",
            },
        ]
        vlm_calls: list[bytes] = []

        def fake_vlm(png: bytes) -> str:
            vlm_calls.append(png)
            return "| 铜厚 | 最小要求 |\n| --- | --- |\n| 外层 | ≥35 μm |"

        docs = parse_pdf_documents(
            "IPC-6012E.pdf",
            mode="vlm_triage",
            page_extractor=lambda _p: pages,
            vlm_caller=fake_vlm,
        )
        assert len(docs) == 2
        assert vlm_calls == [b"p2"]
        assert docs[0].metadata["pdf_parser_backend"] == "pymupdf"
        assert docs[1].metadata["pdf_parser_backend"] == "vlm_ocr"
        assert "≥35 μm" in docs[1].text

    def test_auto_mode_prefers_docling_then_mineru_on_complex_pdf(self):
        pages = [
            {"page": 1, "text": "", "triage": triage_pdf_page("", image_count=1, image_coverage=0.9), "png_bytes": b"x"}
        ]
        dl_docs = parse_pdf_documents(
            "spec.pdf",
            mode="auto",
            page_extractor=lambda _p: pages,
            docling_parser=lambda _p: [
                {"page": 1, "text": "# 3.6 孔壁铜厚", "bboxes": [{"kind": "table", "bbox": [0, 0, 100, 50]}]}
            ],
        )
        assert len(dl_docs) == 1
        assert dl_docs[0].metadata["pdf_parser_backend"] == "docling"
        assert dl_docs[0].metadata["layout_bboxes"][0]["kind"] == "table"

        mineru_docs = parse_pdf_documents(
            "spec.pdf",
            mode="auto",
            page_extractor=lambda _p: pages,
            docling_parser=lambda _p: None,
            mineru_parser=lambda _p: "## 阻抗公式\n$$Z_0 = 50\\Omega$$",
        )
        assert len(mineru_docs) == 1
        assert mineru_docs[0].metadata["pdf_parser_backend"] == "mineru"
        assert "Z_0" in mineru_docs[0].text


class TestTocTreePageIndex:
    def _sample_nodes(self):
        return [
            TextNode(
                id_="c1",
                text="IPC-6012E 第 3.6 节规定 3 级板孔壁最小铜厚为 25 μm，详测方法见 4.2.1。",
                metadata={
                    "doc_node_id": "doc_ipc",
                    "source_path": "IPC-6012E.pdf",
                    "parent_title": "3.6 孔壁铜厚要求",
                    "page_label": "18",
                    "node_level": "child",
                },
            ),
            TextNode(
                id_="c2",
                text="4.2.1 金相切片检测：采用 200 倍光学显微镜取三点均值，局部最小不得低于 20 μm。",
                metadata={
                    "doc_node_id": "doc_ipc",
                    "source_path": "IPC-6012E.pdf",
                    "parent_title": "4.2.1 金相切片检测方法",
                    "page_label": "31",
                    "node_level": "child",
                },
            ),
            TextNode(
                id_="c3",
                text="GB/T 4677-2002 规定印制板镀金层厚度应不小于 0.05 μm。",
                metadata={
                    "doc_node_id": "doc_gbt",
                    "source_path": "GBT4677-2002.pdf",
                    "parent_title": "5.1 镀金层厚度",
                    "page_label": "6",
                    "node_level": "child",
                },
            ),
        ]

    def test_hierarchy_parsing_save_load_and_cross_ref_navigation(self, tmp_path):
        assert parse_section_hierarchy("3.6.1 最小孔壁铜厚")[:2] == ("3.6.1", 3)
        assert parse_section_hierarchy("附录A 试验条件")[:2] == ("附录A", 1)

        toc = build_toc_tree_from_nodes(self._sample_nodes(), revision="rev1")
        saved = toc.save(tmp_path / "toc_tree.json")
        loaded = TocTreeIndex.load(saved)
        assert loaded is not None and loaded.revision == "rev1"
        outline = loaded.outline()
        assert len(outline) == 2
        ipc_doc = next(d for d in outline if d["title"] == "IPC-6012E")
        # 4.2.1 不应误挂到 3.6 子节点下，应与 3.6 同级挂在文档根下
        assert [c["section_code"] for c in ipc_doc["children"]] == ["3.6", "4.2.1"]

        hits = loaded.search("IPC-6012E 3.6 孔壁铜厚要求", top_k=4)
        ids = [h["chunk_id"] for h in hits]
        assert ids[0] == "c1"
        # 3.6 明确交叉引用“见 4.2.1”，应自动跟进召回 c2
        assert "c2" in ids
        c2_hit = next(h for h in hits if h["chunk_id"] == "c2")
        assert c2_hit["via_cross_ref"] is True

    def test_toc_route_integrates_with_pipeline_and_ingestion(self, offline_pipeline, tmp_path):
        fixture = offline_pipeline
        toc = build_toc_tree_from_nodes(fixture.docs, revision="rev-test")
        fixture.pipeline.state["toc_tree"] = toc
        fixture.pipeline.config = replace(fixture.pipeline.config, toc_enabled=True, toc_weight=0.6)
        run = fixture.pipeline.retrieve("镀金层厚度", top_k=3)
        assert run.routes.get("toc") in {"ok", "empty"}

        # run_ingestion 自动产出并发布 toc_tree.json 产物
        store = RevisionStore(tmp_path / "state.json")
        inserted = {}
        active = run_ingestion(
            [
                SimpleNamespace(
                    id_="d1",
                    text="3.6 孔壁铜厚不小于 25 μm。",
                    hash="h1",
                    metadata={"doc_node_id": "d1", "file_path": "IPC.txt"},
                )
            ],
            pipeline=pipeline_fingerprints({}),
            collection="pcb_toc",
            store=store,
            parse=lambda docs: [
                TextNode(
                    id_="ch1",
                    text=docs[0].text,
                    metadata={
                        "source_path": "IPC.txt",
                        "source_type": "standard",
                        "doc_node_id": "d1",
                        "section": "3.6 孔壁铜厚",
                        "page_label": "1",
                    },
                )
            ],
            insert=lambda batch: inserted.update({n.id_: n for n in batch}),
            verify=lambda ids: None,
        )
        assert "toc_tree" in active["artifacts"]
        assert TocTreeIndex.load(active["artifacts"]["toc_tree"]) is not None


class TestContextualEmbeddingsAndModernRerankers:
    def test_provider_detection_and_parent_grouped_contextual_embedding(self, monkeypatch):
        assert resolve_embedding_provider("auto", "https://api.voyageai.com/v1", "voyage-context-3") == "voyage_context"
        assert resolve_embedding_provider("auto", "https://api.jina.ai/v1", "jina-embeddings-v4") == "jina"
        assert resolve_embedding_provider("auto", "https://api.openai.com/v1", "text-embedding-3-small") == "openai"

        sent_payloads = []

        class _Resp:
            def __init__(self, body):
                self._body = body

            def raise_for_status(self):
                return None

            def json(self):
                return self._body

        def fake_post(url, json=None, headers=None, timeout=None):
            sent_payloads.append((url, json))
            if "contextualizedembeddings" in url:
                return _Resp(
                    {
                        "data": [
                            {
                                "index": i,
                                "data": [
                                    {"index": j, "embedding": [float(i + 1), float(j + 1)]} for j, _ in enumerate(group)
                                ],
                            }
                            for i, group in enumerate(json["inputs"])
                        ],
                        "usage": {"total_tokens": 20},
                    }
                )
            return _Resp(
                {
                    "data": [{"index": i, "embedding": [0.5, float(i)]} for i, _ in enumerate(json["input"])],
                    "usage": {"total_tokens": 12},
                }
            )

        monkeypatch.setattr("requests.post", fake_post)

        voyage = VoyageContextEmbedding(api_key="vk", output_dimension=2)
        n1 = TextNode(id_="n1", text="段 1", metadata={"parent_id": "pA"})
        n2 = TextNode(id_="n2", text="段 2", metadata={"parent_id": "pA"})
        n3 = TextNode(id_="n3", text="段 3", metadata={"parent_id": "pB"})
        count = embed_nodes_grouped_by_parent([n1, n2, n3], voyage)
        assert count == 3
        assert n1.embedding == [1.0, 1.0] and n2.embedding == [1.0, 2.0] and n3.embedding == [2.0, 1.0]
        assert sent_payloads[0][1]["inputs"] == [["段 1", "段 2"], ["段 3"]]
        assert voyage.get_query_embedding("阻抗") == [1.0, 1.0]

        jina = JinaV4Embedding(api_key="jk", dimensions=2, late_chunking=True)
        vecs = jina.get_contextualized_document_embeddings([["A", "B"]])[0]
        assert vecs == [[0.5, 0.0], [0.5, 1.0]]
        assert sent_payloads[-1][1]["late_chunking"] is True
        assert sent_payloads[-1][1]["task"] == "retrieval.passage"
        jina.get_query_embedding("铜厚")
        assert sent_payloads[-1][1]["task"] == "retrieval.query"

    def test_voyage_reranker_and_instruction_prefix(self, tmp_path, monkeypatch):
        monkeypatch.setenv("RERANK_CONTROL_DB", str(tmp_path / "ctrl.sqlite3"))
        monkeypatch.setenv("RERANK_MIN_INTERVAL", "0")
        monkeypatch.delenv("RAG_USAGE_LEDGER", raising=False)
        assert api_clients.resolve_rerank_provider("auto", "https://api.voyageai.com/v1/rerank") == "voyage"

        captured = []

        class _Resp:
            status_code = 200
            headers = {}

            def json(self):
                return {"data": [{"index": 1, "relevance_score": 0.91}, {"index": 0, "relevance_score": 0.42}]}

        def fake_post(url, json=None, headers=None, timeout=None, allow_redirects=None):
            captured.append(json)
            return _Resp()

        monkeypatch.setattr("requests.post", fake_post)
        reranker = api_clients.VoyageApiReranker(
            api_url="https://api.voyageai.com/v1/rerank",
            api_key="vk",
            model="rerank-3",
            top_n=2,
            instruction="优先匹配包含 IPC 标准条款与具体数值的段落",
        )
        scores = reranker._request_scores("孔壁铜厚", ["文档A", "文档B"])
        assert scores == [0.42, 0.91]
        assert captured[0]["top_k"] == 2
        assert captured[0]["truncation"] is True
        assert captured[0]["query"].startswith("Instruct: 优先匹配包含 IPC")


class TestCRAGAndPromptCaching:
    def test_crag_three_states_and_pipeline_retry(self, offline_pipeline):
        good = [
            SimpleNamespace(node=SimpleNamespace(text="IPC-6012E 规定孔壁铜厚不小于 25 μm。", metadata={}), score=0.92)
        ]
        verdict_ok = assess_retrieval_confidence("IPC-6012E 孔壁铜厚要求", good, score_kind="rerank")
        assert verdict_ok.status == "correct" and verdict_ok.action == "pass"

        bad = [SimpleNamespace(node=SimpleNamespace(text="表面涂覆包装防潮要求。", metadata={}), score=0.12)]
        verdict_bad = assess_retrieval_confidence(
            "IPC-6012E 孔壁铜厚要求", bad, score_kind="rerank", has_business_filters=True
        )
        assert verdict_bad.status == "incorrect" and verdict_bad.action == "relax_filters"
        assert "missing_requested_standard" in verdict_bad.reasons

        fixture = offline_pipeline
        fixture.pipeline.config = replace(fixture.pipeline.config, crag_enabled=True)
        run = fixture.pipeline.retrieve("IPC-99999 不存在的规范测试", top_k=2)
        assert "crag" in run.routes

    def test_prompt_cache_split_and_cached_token_accounting(self, monkeypatch):
        template = "你是 PCB 专家。\n要求：严格引用。\n\n参考文档：\n{context}\n\n用户问题：{query}\n回答："
        node = SimpleNamespace(
            node=TextNode(id_="d1", text="铜厚不小于 35 μm。", metadata={"source_path": "a.txt"}), score=0.9
        )
        req = build_generation_request(
            [node], template, query="铜厚要求？", context_budget=2000, request_limit=8000, output_reserve=512
        )
        assert req.system_prompt.startswith("你是 PCB 专家")
        assert req.user_prompt.startswith("参考文档：")
        sys_p, usr_p = split_prompt_for_cache(req.prompt)
        assert sys_p == req.system_prompt and usr_p == req.user_prompt

        chat_calls = []

        class _ChatLLM:
            model = "deepseek-chat"

            def chat(self, messages, **kwargs):
                chat_calls.append(messages)
                return SimpleNamespace(
                    message=SimpleNamespace(content="答：35 μm[1]。"),
                    raw={"usage": {"prompt_tokens": 500, "prompt_cache_hit_tokens": 384}},
                )

            def complete(self, prompt, **kwargs):
                return SimpleNamespace(text="complete-path")

        monkeypatch.setenv("PROMPT_CACHE_SPLIT", "1")
        resp = model_complete(_ChatLLM(), req.prompt, system_prompt=req.system_prompt, user_prompt=req.user_prompt)
        assert len(chat_calls) == 1
        assert resp.text == "答：35 μm[1]。"

        ticket = {"id": "t1"}
        finished = finish_usage(ticket, resp)
        assert finished["cached_tokens"] == 384
