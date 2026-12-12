"""确定性 Corrective RAG (CRAG) 检索质量门控（毫秒级、零 LLM 成本）。

参考 CRAG (2024/2025) 在检索后立即做质量评估的范式：
在送入 LLM 生成之前，综合 Top-1 相关性得分、Top-K 得分区分度、以及 PCB 标准号/核心
词项覆盖率，把检索结果分为三态：

- ``correct``：高置信命中，直接进入生成；
- ``ambiguous``：部分命中或置信度偏低，触发一次轻量补充检索（如放宽业务过滤或 Step-back/改写）；
- ``incorrect``：明显跑偏或零命中，优先放宽硬过滤并重试召回。
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Any, Sequence

from pcb_rag.pcb_facts import STANDARD

__all__ = [
    "CRAGAssessment",
    "assess_retrieval_confidence",
]

_STOPWORDS = frozenset(
    {
        "什么",
        "哪些",
        "如何",
        "怎么",
        "怎样",
        "多少",
        "要求",
        "规定",
        "标准",
        "规范",
        "需要",
        "关注",
        "影响",
        "原因",
        "方法",
        "参数",
        "以及",
        "关于",
        "是否",
        "请问",
        "说明",
        "what",
        "how",
        "why",
        "the",
        "and",
        "for",
        "with",
        "are",
        "is",
    }
)


@dataclass(frozen=True)
class CRAGAssessment:
    status: str  # "correct" | "ambiguous" | "incorrect"
    action: str  # "pass" | "relax_filters" | "rewrite_and_retry"
    confidence: float
    top_score: float
    term_coverage: float
    standard_coverage: float
    reasons: tuple[str, ...] = ()


def _extract_query_signals(query: str) -> tuple[set[str], set[str]]:
    standards = {re.sub(r"[\s\-_/]+", "", m.group(0)).lower() for m in STANDARD.finditer(query or "")}
    terms: set[str] = set()
    for token in re.findall(r"[A-Za-z0-9_.\-/]+", (query or "").lower()):
        clean = token.strip(".,;:")
        if len(clean) >= 2 and clean not in _STOPWORDS and not re.fullmatch(r"\d+(?:\.\d+)?", clean):
            terms.add(clean)
    for run in re.findall(r"[\u4e00-\u9fff]+", query or ""):
        if len(run) < 2:
            continue
        for i in range(len(run) - 1):
            gram = run[i : i + 2]
            if gram not in _STOPWORDS:
                terms.add(gram)
    return terms, standards


def _node_text(item: Any) -> str:
    node = getattr(item, "node", item)
    md = getattr(node, "metadata", None) or {}
    text = getattr(node, "text", None)
    if text is None and hasattr(node, "get_content"):
        try:
            text = node.get_content()
        except Exception:
            text = ""
    return "\n".join(
        part
        for part in (
            str(md.get("source_path") or ""),
            str(md.get("section") or md.get("parent_title") or ""),
            str(text or ""),
        )
        if part
    )


def assess_retrieval_confidence(
    query: str,
    nodes: Sequence[Any],
    *,
    score_kind: str = "rerank",
    has_business_filters: bool = False,
    correct_threshold: float | None = None,
    ambiguous_threshold: float | None = None,
) -> CRAGAssessment:
    """对检索/精排后的候选列表执行毫秒级 CRAG 置信度评估。"""
    corr_thr = (
        float(os.getenv("CRAG_CORRECT_THRESHOLD", "0.55"))
        if correct_threshold is None
        else float(correct_threshold)
    )
    amb_thr = (
        float(os.getenv("CRAG_AMBIGUOUS_THRESHOLD", "0.28"))
        if ambiguous_threshold is None
        else float(ambiguous_threshold)
    )

    if not nodes:
        return CRAGAssessment(
            status="incorrect",
            action="relax_filters" if has_business_filters else "rewrite_and_retry",
            confidence=0.0,
            top_score=0.0,
            term_coverage=0.0,
            standard_coverage=0.0,
            reasons=("empty_candidates",),
        )

    top_items = list(nodes[:5])
    scores = [float(getattr(item, "score", 0.0) or 0.0) for item in top_items]
    top_score = scores[0]

    q_terms, q_standards = _extract_query_signals(query)
    combined = "\n".join(_node_text(item) for item in top_items)
    combined_low = combined.lower()
    combined_stds = {re.sub(r"[\s\-_/]+", "", m.group(0)).lower() for m in STANDARD.finditer(combined)}

    term_coverage = (
        sum(1 for term in q_terms if term in combined_low) / len(q_terms)
        if q_terms
        else 1.0
    )
    standard_coverage = (
        sum(1 for st in q_standards if st in combined_stds or any(st in cs or cs in st for cs in combined_stds))
        / len(q_standards)
        if q_standards
        else 1.0
    )

    reasons: list[str] = []
    # RRF 分数量纲在 ~0.01~0.08，不能直接拿 0~1 的 rerank 分数阈值衡量
    if score_kind == "rerank":
        score_signal = max(0.0, min(1.0, top_score))
        confidence = 0.55 * score_signal + 0.30 * term_coverage + 0.15 * standard_coverage
        if score_signal < amb_thr:
            reasons.append("low_rerank_score")
    else:
        confidence = 0.65 * term_coverage + 0.35 * standard_coverage

    if q_standards and standard_coverage == 0.0:
        reasons.append("missing_requested_standard")
        confidence = min(confidence, amb_thr + 0.05)
    if q_terms and term_coverage < 0.25:
        reasons.append("low_term_coverage")

    if confidence >= corr_thr and not reasons:
        return CRAGAssessment(
            status="correct",
            action="pass",
            confidence=round(confidence, 4),
            top_score=round(top_score, 6),
            term_coverage=round(term_coverage, 4),
            standard_coverage=round(standard_coverage, 4),
            reasons=(),
        )

    if confidence < amb_thr or ("missing_requested_standard" in reasons and term_coverage < 0.35):
        action = "relax_filters" if has_business_filters else "rewrite_and_retry"
        return CRAGAssessment(
            status="incorrect",
            action=action,
            confidence=round(confidence, 4),
            top_score=round(top_score, 6),
            term_coverage=round(term_coverage, 4),
            standard_coverage=round(standard_coverage, 4),
            reasons=tuple(reasons or ["low_confidence"]),
        )

    return CRAGAssessment(
        status="ambiguous",
        action="relax_filters" if has_business_filters else "rewrite_and_retry",
        confidence=round(confidence, 4),
        top_score=round(top_score, 6),
        term_coverage=round(term_coverage, 4),
        standard_coverage=round(standard_coverage, 4),
        reasons=tuple(reasons or ["borderline_confidence"]),
    )
