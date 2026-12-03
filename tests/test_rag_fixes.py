"""针对入库清洗、多模态表格/ACL、去重、分词与软过滤优化的回归测试。"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from eval.metrics import is_refusal_answer, refusal_accuracy
from pcb_rag import multimodal
from pcb_rag.compression import dedupe_nodes
from pcb_rag.multimodal import augment_documents_with_multimodal, text_tables_to_markdown
from pcb_rag.pcb_facts import extract_qualified_facts, table_context
from pcb_rag.preprocess_docs import normalize_ocr_section_numbers


def _node(text: str, node_id: str = "", metadata: dict | None = None) -> SimpleNamespace:
    return SimpleNamespace(text=text, node_id=node_id, metadata=metadata or {})


class TestOcrSectionNormalization:
    def test_repairs_corrupted_gb_section_numbers(self):
        raw = "\n".join(
            [
                "6，1铜箔",
                "6 · 2 E玻纤布",
                "4 · 3 · 1标识体系",
                "4 · 3．2层压板标称厚度代码",
                "7 · 1外观",
            ]
        )
        lines = normalize_ocr_section_numbers(raw).splitlines()
        assert lines == [
            "6.1 铜箔",
            "6.2 E玻纤布",
            "4.3.1 标识体系",
            "4.3.2 层压板标称厚度代码",
            "7.1 外观",
        ]

    def test_does_not_corrupt_measurements_headings_or_tables(self):
        raw = "\n".join(
            [
                "1.5 mm 标称板厚",
                "3,5 mm 间距",
                "0.8 μm 镀层厚度",
                "6.2 剥离强度",
                "6,1 | 铜箔要求",
            ]
        )
        assert normalize_ocr_section_numbers(raw) == raw


class TestTableMarkdownAndMultimodalAcl:
    def test_double_conversion_is_idempotent(self):
        raw = "项目        要求        试验方法\n镀层厚度    >=0.8um     GB/T 4677\n附着力      无脱落      IPC-TM-650"
        once = text_tables_to_markdown(raw)
        twice = text_tables_to_markdown(once)
        assert "| 项目 | 要求 | 试验方法 |" in once
        assert once == twice
        assert once.count("| --- | --- | --- |") == 1

    def test_image_docs_inherit_acl_and_revision_metadata(self, monkeypatch, tmp_path):
        pdf = tmp_path / "secret.pdf"
        pdf.write_bytes(b"%PDF-1.4\n")
        monkeypatch.setattr(multimodal, "MULTIMODAL_ENABLED", True)
        monkeypatch.setattr(multimodal, "TABLE_MARKDOWN_ENABLED", False)
        monkeypatch.setattr(multimodal, "is_vision_configured", lambda: False)
        monkeypatch.setattr(
            multimodal,
            "extract_pdf_images",
            lambda _path: [{"page": 1, "index": 0, "width": 400, "height": 300, "ext": "png", "data": b"png"}],
        )
        doc = SimpleNamespace(
            text="正文",
            metadata={
                "source_path": str(pdf),
                "source_type": "standard_national",
                "doc_node_id": "doc-1",
                "revision": "rev-9",
                "tenant_id": "acme",
                "visibility": "private",
                "acl_groups": "|pcb|",
                "owner_id": "alice",
            },
        )
        out = augment_documents_with_multimodal([doc])
        assert len(out) == 2
        img_meta = out[1].metadata
        assert img_meta["modality"] == "image"
        assert img_meta["tenant_id"] == "acme"
        assert img_meta["visibility"] == "private"
        assert img_meta["acl_groups"] == "|pcb|"
        assert img_meta["owner_id"] == "alice"
        assert img_meta["revision"] == "rev-9"


class TestOffsetNearDuplicateDedupe:
    def test_small_batch_catches_shifted_overlap(self):
        core = (
            "高速差分信号走线应尽量保持等长与对称耦合，参考平面不得跨分割区域，"
            "差分阻抗一般控制在100欧姆加减百分之十以内，过孔处应放置伴随回流地孔以减小阻抗突变。"
        )
        chunk_a = "前言引入说明段落：" + core + "尾部附加说明一。"
        chunk_b = "另一章节开头文字：" + core + "尾部附加说明二。"
        kept = dedupe_nodes([_node(chunk_a, "a"), _node(chunk_b, "b")], threshold=0.70, min_chars=50)
        assert len(kept) == 1
        assert kept[0].node_id == "a"

    def test_large_batch_lsh_catches_shifted_overlap(self):
        core = (
            "多层印制板层压工艺需严格控制升温速率、压合压力与固化保温时间，"
            "确保半固化片树脂充分流动填胶且不产生分层、空洞、白斑或严重翘曲缺陷。"
        )
        items = [
            _node(f"独立段落编号{i:03d}：测试条目内容涵盖不同材料与参数规格第{i}项要求详情。" * 3, f"u{i}")
            for i in range(135)
        ]
        items.append(_node("版本甲开头前缀：" + core + "版本甲结尾。", "dup1"))
        items.append(_node("版本乙开头前缀：" + core + "版本乙结尾。", "dup2"))

        kept = dedupe_nodes(items, threshold=0.70, min_chars=50)
        ids = {n.node_id for n in kept}
        assert "dup1" in ids
        assert "dup2" not in ids


class TestRefusalMetric:
    def test_unanswerable_requires_refusal(self):
        assert is_refusal_answer("根据提供的文档无法回答该问题。") is True
        assert refusal_accuracy("根据提供的文档无法回答该问题。", unanswerable=True) == 1.0
        assert refusal_accuracy("标准规定该参数为 1.25 mm。", unanswerable=True) == 0.0

    def test_answerable_penalizes_false_refusal(self):
        assert refusal_accuracy("镀金层厚度应不小于 0.8 μm。[1]", unanswerable=False) == 1.0
        assert refusal_accuracy("文档中没有相关信息。", unanswerable=False) == 0.0


class TestIngestNormalizationAndEdaFixes:
    def test_eda_alias_does_not_mislabel_cadence_as_altium(self):
        ingest = pytest.importorskip("pcb_rag.ingest")
        assert (
            ingest._infer_metadata("data/clear_docs/Cadence Allegro 17.4 电子设计速成实战宝典.txt")["eda"] == "allegro"
        )
        assert ingest._infer_metadata("data/clear_docs/Candence高速电路板设计与仿真.txt")["eda"] == "allegro"
        assert ingest._infer_metadata("data/clear_docs/Altium Designer 17 原理图与PCB 设计教程.txt")["eda"] == "altium"
        assert ingest._infer_metadata("data/clear_docs/AD17_PCB教程.txt")["eda"] == "altium"
        assert "eda" not in ingest._infer_metadata(
            "data/clear_docs/GBT4722-2017印制电路用刚性覆铜结层压板试验方法1.txt"
        )

    def test_normalize_preserves_aligned_and_markdown_tables_for_fact_extraction(self, monkeypatch):
        ingest = pytest.importorskip("pcb_rag.ingest")
        monkeypatch.setattr(ingest, "CLEAN_OCR_GARBAGE", True)
        monkeypatch.setenv("STRUCTURED_FLATTEN", "1")
        monkeypatch.setattr(multimodal, "TABLE_MARKDOWN_ENABLED", True)

        aligned = (
            "IPC-6012E\n"
            "6，1铜厚要求\n"
            "类别        最小铜厚 (μm)        孔径 (mm)\n"
            "外层        ≥35                  0.20\n"
            "内层        ≥18                  0.15\n"
            "注：在规定的温度条件下测量。"
        )
        normalized = ingest._normalize_text_for_embed(aligned)
        assert "6.1 铜厚要求" in normalized
        ctx = table_context(normalized)
        assert len(ctx["table_headers"]) == 1
        facts = extract_qualified_facts(normalized)
        assert any(f["value"] == "35" and f["unit"] == "μm" for f in facts)
        assert any(f["value"] == "18" and f["unit"] == "μm" for f in facts)

        # 已有标准 Markdown 表格也不应被 STRUCTURED_FLATTEN 拆出空行
        md_table = (
            "IPC-6012E\n"
            "| 类别 | 最小铜厚 (μm) | 孔径 (mm) |\n"
            "| --- | --- | --- |\n"
            "| 外层 | ≥35 | 0.20 |\n"
            "| 内层 | ≥18 | 0.15 |"
        )
        normalized_md = ingest._normalize_text_for_embed(md_table)
        assert len(table_context(normalized_md)["table_headers"]) == 1
        assert normalized_md.count("| --- | --- | --- |") == 1


class TestQueryAndRetrievalFixes:
    def test_lexical_metadata_keys_include_parent_and_neighbor_links(self):
        query_mod = pytest.importorskip("pcb_rag.query")
        all_keys = set(query_mod.LEXICAL_METADATA_KEYS) | set(query_mod.LEXICAL_REQUIRED_KEYS)
        assert {"parent_id", "prev_id", "next_id", "chunk_index", "parent_title", "doc_node_id"} <= all_keys

    def test_legacy_build_context_uses_none_metadata_mode(self):
        query_mod = pytest.importorskip("pcb_rag.query")
        from llama_index.core.schema import NodeWithScore, TextNode

        node = TextNode(
            id_="n1",
            text="铜厚应不小于 35 μm。",
            metadata={"source_path": "spec.txt", "internal_secret_field": "DO_NOT_LEAK_META"},
        )
        context, _ = query_mod.build_context_with_sources(
            [NodeWithScore(node=node, score=0.9)], max_docs=1, max_chars=200
        )
        assert "DO_NOT_LEAK_META" not in context
        assert "铜厚应不小于 35 μm。" in context

    def test_standard_code_tokenization_normalizes_separators(self):
        query_mod = pytest.importorskip("pcb_rag.query")
        t1 = set(query_mod._tokenize("GB/T 4588.4—2017 刚性多层印制板"))
        t2 = set(query_mod._tokenize("GBT4588.4-2017 要求"))
        assert "gbt4588.4-2017" in t1
        assert "gbt4588.4-2017" in t2
        assert "4588.4" in t1 and "4588.4" in t2

        t3 = set(query_mod._tokenize("IPC-6012E 规范"))
        assert "ipc6012e" in t3 and "ipc6012" in t3

    def test_colloquial_hints_are_soft_while_explicit_are_hard(self, monkeypatch):
        query_mod = pytest.importorskip("pcb_rag.query")
        monkeypatch.delenv("QUERY_COLLOQUIAL_HARD_FILTER", raising=False)

        clean_q, filters, hints = query_mod.extract_query_filters_and_hints(
            "Allegro 4层 PCB 阻抗控制怎么设置？", include_acl=False
        )
        assert filters is None
        assert hints == {"eda": "allegro", "layer_count": 4}
        assert "Allegro" in clean_q

        # 对比两个 EDA 时不产生单一偏置
        _, comp_filters, comp_hints = query_mod.extract_query_filters_and_hints(
            "Altium 和 Allegro 布线有什么区别？", include_acl=False
        )
        assert comp_filters is None
        assert "eda" not in comp_hints

        # 显式键值始终作为硬过滤
        clean_q2, hard_filters, hints2 = query_mod.extract_query_filters_and_hints(
            "eda=allegro 差分线等长设置", include_acl=False
        )
        assert hard_filters is not None
        assert "eda=allegro" not in clean_q2
        assert "eda" not in hints2

        # 开启开关后可恢复口语硬过滤
        monkeypatch.setenv("QUERY_COLLOQUIAL_HARD_FILTER", "1")
        _, opt_hard, opt_hints = query_mod.extract_query_filters_and_hints("Allegro 4层 PCB 阻抗", include_acl=False)
        assert opt_hard is not None
        assert opt_hints == {}

    def test_soft_boost_promotes_matching_eda_without_mutating_inputs(self):
        query_mod = pytest.importorskip("pcb_rag.query")
        from llama_index.core.schema import NodeWithScore, TextNode

        n_other = NodeWithScore(node=TextNode(id_="a", text="a", metadata={"eda": "altium"}), score=0.52)
        n_match = NodeWithScore(
            node=TextNode(id_="b", text="b", metadata={"eda": "allegro", "source_path": "Cadence Allegro.txt"}),
            score=0.50,
        )
        ranked = query_mod.apply_metadata_soft_boost([n_other, n_match], {"eda": "allegro"}, boost_factor=0.2)
        assert ranked[0].node.id_ == "b"
        assert ranked[0].score == pytest.approx(0.60)
        assert n_match.score == pytest.approx(0.50)

    def test_pipeline_soft_boost_keeps_general_standards_and_promotes_eda_hit(self, offline_pipeline):
        fixture = offline_pipeline
        std = fixture.node("std", "通用阻抗控制规范")
        allegro = fixture.node("alg", "Allegro 阻抗约束设置", eda="allegro")
        fixture.index.rows = [fixture.score(std, 0.52), fixture.score(allegro, 0.50)]

        result = fixture.pipeline.retrieve("Allegro 阻抗控制怎么设置？", top_k=2)

        assert [item.node.id_ for item in result.nodes] == ["alg", "std"]
        assert "business_filter_relaxed" not in result.degraded
