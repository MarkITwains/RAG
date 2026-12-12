"""CiteFix / VERICITE 句级引用支撑校验与自动纠偏单元测试。"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from pcb_rag.citation_verify import (
    auto_repair_citations,
    extract_cited_claims,
    verify_answer_citations,
    verify_claim_against_evidence,
)
from pcb_rag.evidence import build_evidence_bundle


def _doc(key: str, text: str, **metadata):
    return SimpleNamespace(
        node=SimpleNamespace(id_=key, text=text, metadata={"source_path": key + ".txt", **metadata}),
        score=0.9,
    )


class TestClaimExtraction:
    def test_splits_sentences_without_breaking_decimals_or_standard_codes(self):
        answer = "依据 GB/T 4588.4-2017，镀金层厚度应不小于 0.05 μm[1]。差分阻抗控制在 100 Ω[2][3]。"
        claims = extract_cited_claims(answer)
        assert len(claims) == 2
        assert claims[0].citation_ids == (1,)
        assert "0.05 μm" in claims[0].clean_text
        assert claims[1].citation_ids == (2, 3)

    def test_parses_comma_separated_citation_groups(self):
        claims = extract_cited_claims("孔壁铜厚不小于 20 μm [1, 2]。")
        assert len(claims) == 1
        assert claims[0].citation_ids == (1, 2)


class TestDeterministicVerification:
    def test_matching_engineering_facts_are_supported_with_high_confidence(self):
        ev = "按 GB/T 4677-2002 测量，镀金层厚度应不小于 0.05 μm，镍层厚度为 3~6 μm。"
        res = verify_claim_against_evidence("依据 GB/T 4677-2002，镀金层厚度应不小于 0.05 μm。", ev)
        assert res["support_status"] == "supported"
        assert res["confidence"] == "high"

    def test_numeric_mismatch_is_flagged_as_contradicted(self):
        ev = "镀金层厚度应不小于 0.05 μm。"
        res = verify_claim_against_evidence("镀金层厚度应不小于 0.5 μm。", ev)
        assert res["support_status"] == "contradicted"
        assert "numeric_value_mismatch" in res["reason"]

    def test_comparator_inversion_is_flagged_as_contradicted(self):
        ev = "外层最小铜厚应不小于 35 μm。"
        res = verify_claim_against_evidence("外层铜厚应不超过 35 μm。", ev)
        assert res["support_status"] == "contradicted"
        assert "comparator_mismatch" in res["reason"]

    def test_standard_edition_mismatch_is_flagged_as_contradicted(self):
        ev = "IPC-6012D 规定内层最小铜厚为 18 μm。"
        res = verify_claim_against_evidence("IPC-6012E 规定内层最小铜厚为 18 μm。", ev)
        assert res["support_status"] == "contradicted"
        assert "standard_edition_mismatch" in res["reason"]

    def test_short_generic_claim_remains_unverified(self):
        ev = "镀金层厚度应不小于 0.05 μm。"
        res = verify_claim_against_evidence("要求", ev)
        assert res["support_status"] == "unverified"

    def test_llm_nli_fallback_resolves_paraphrased_claim(self):
        ev = "化学镍金焊盘表面若发生过度磷富集，易在焊接界面形成脆性裂纹导致焊点失效。"
        fake_llm = SimpleNamespace(
            complete=lambda prompt: SimpleNamespace(text='{"verdict": "supported", "reason": "语义等价"}')
        )
        res = verify_claim_against_evidence("ENIG 工艺出现黑盘会引起焊点脆断", ev, llm=fake_llm)
        assert res["support_status"] == "supported"
        assert res["method"] == "llm_nli"


class TestCiteFixSuggestionsAndBundleIntegration:
    def test_suggests_and_repairs_swapped_citations(self):
        entries = [
            {"index": 1, "text": "外层铜厚应不小于 35 μm。", "source_path": "copper.txt", "section": ""},
            {"index": 2, "text": "差分阻抗应控制在 100 Ω。", "source_path": "impedance.txt", "section": ""},
        ]
        answer = "外层铜厚应不小于 35 μm[2]。差分阻抗应控制在 100 Ω[1]。"
        report = verify_answer_citations(answer, entries)
        assert report["summary"]["total_claims"] == 2
        assert len(report["repair_suggestions"]) == 2
        assert report["repair_suggestions"][0]["to_citation_id"] == 1
        assert report["repair_suggestions"][1]["to_citation_id"] == 2

        repaired, applied = auto_repair_citations(answer, entries)
        assert len(applied) == 2
        assert "外层铜厚应不小于 35 μm[1]" in repaired
        assert "差分阻抗应控制在 100 Ω[2]" in repaired

    def test_evidence_bundle_citations_verify_mode_and_default_compat(self):
        bundle = build_evidence_bundle(
            [
                _doc("d1", "镀金层厚度应不小于 0.05 μm，按 GB/T 4677-2002 测试。"),
                _doc("d2", "阻焊开窗应比焊盘单边大 0.05 mm。"),
            ],
            6000,
        )
        answer = "镀金层厚度应不小于 0.05 μm[1]。阻焊开窗单边大 0.5 mm[2]。"
        # 默认 verify=False 保持既有契约
        legacy = bundle.citations(answer)
        assert all(item["support_status"] == "unverified" for item in legacy)

        # 启用 verify=True 后精确区分 supported 与 contradicted
        verified = bundle.citations(answer, verify=True)
        by_idx = {item["index"]: item for item in verified}
        assert by_idx[1]["support_status"] == "supported"
        assert by_idx[1]["confidence"] == "high"
        assert by_idx[2]["support_status"] == "contradicted"
        assert by_idx[2]["confidence"] == "high"

        full = bundle.verify_citations(answer)
        assert full["summary"]["supported"] == 1
        assert full["summary"]["contradicted"] == 1
        assert full["summary"]["support_rate"] == pytest.approx(0.5)


class TestCitationGuardSelfRepairLoop:
    def test_auto_repair_and_targeted_contradiction_rewrite(self):
        from pcb_rag.citation_verify import apply_citation_guard

        entries = [
            {
                "index": 1,
                "text": "镀金层厚度应不小于 0.05 μm，按 GB/T 4677-2002 测试。",
                "source_path": "gbt.txt",
                "section": "",
            },
            {"index": 2, "text": "差分阻抗应控制在 100 Ω。", "source_path": "imp.txt", "section": ""},
        ]
        # 句 1 数值矛盾（0.5 vs 0.05），句 2 角标错标（[1] 应为 [2]）
        bad_answer = "镀金层厚度应不小于 0.5 μm[1]。差分阻抗应控制在 100 Ω[1]。"

        calls = []

        def fake_complete(prompt):
            calls.append(prompt)
            return SimpleNamespace(text="镀金层厚度应不小于 0.05 μm[1]。差分阻抗应控制在 100 Ω[2]。")

        llm = SimpleNamespace(complete=fake_complete)
        res = apply_citation_guard(
            bad_answer,
            entries,
            llm=llm,
            auto_repair=True,
            rewrite_contradictions=True,
        )
        assert len(calls) == 1
        assert res["contradiction_rewritten"] is True
        assert res["rewrite_rejected"] is False
        assert res["report"]["summary"]["contradicted"] == 0
        assert res["report"]["summary"]["supported"] == 2
        assert "0.05 μm[1]" in res["answer"]
        assert "100 Ω[2]" in res["answer"]

    def test_rewrite_rejected_when_contradictions_do_not_decrease(self):
        from pcb_rag.citation_verify import apply_citation_guard

        entries = [{"index": 1, "text": "镀金层厚度应不小于 0.05 μm。", "source_path": "gbt.txt", "section": ""}]
        bad_answer = "镀金层厚度应不小于 0.5 μm[1]。"
        llm = SimpleNamespace(complete=lambda prompt: SimpleNamespace(text="镀金层厚度应不小于 0.8 μm[1]。"))
        res = apply_citation_guard(bad_answer, entries, llm=llm, rewrite_contradictions=True)
        assert res["contradiction_rewritten"] is False
        assert res["rewrite_rejected"] is True
        assert res["answer"] == bad_answer

    def test_self_rag_caps_score_when_deterministic_citation_contradiction_detected(self, monkeypatch):
        from pcb_rag import query as q

        monkeypatch.setattr(q, "SELF_RAG_ENABLED", True)
        monkeypatch.setenv("CITATION_AUTO_REPAIR", "1")
        monkeypatch.setenv("CITATION_REWRITE_CONTRADICTIONS", "0")

        docs = [_doc("g1", "镀金层厚度应不小于 0.05 μm。")]
        retriever = SimpleNamespace(retrieve=lambda _q: docs)

        def fake_complete(prompt):
            if "动作说明" in prompt:
                return SimpleNamespace(
                    text='{"sufficient": true, "action": "ANSWER", "next_query": "", "reason": "ok"}'
                )
            if "评估" in prompt or "relevance" in prompt:
                return SimpleNamespace(
                    text='{"relevance": 5, "completeness": 5, "accuracy": 5, "sufficiency": 5, "overall": 5, "needs_more_retrieval": false, "retrieval_suggestion": "", "reason": "looks good"}'
                )
            return SimpleNamespace(text="镀金层厚度应不小于 0.5 μm[1]。")

        llm = SimpleNamespace(complete=fake_complete)
        res = q.self_rag_query("镀金层厚度要求", retriever, llm=llm, max_iterations=1, threshold=4.0, verbose=False)
        info = res["self_rag_info"]
        # 即使 LLM 自评给 5 分，确定性引文核验检出 0.5 vs 0.05 矛盾后也必须压低总分并标记需补检
        assert info["final_score"] <= 2.0
        assert info["evaluation"]["needs_more_retrieval"] is True
        assert info["evaluation"]["citation_verification"]["contradicted"] == 1
