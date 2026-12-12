"""Final evidence selection, citation identity and serialized request budgets.

This module has no model, database or HTTP imports. Every consumer receives the
same ordered entries and the exact text the model saw, including truncation.
"""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Any, Callable, Sequence

from pcb_rag.context_budget import dedupe_by_key, estimate_tokens, render_sections


@dataclass(frozen=True)
class EvidenceBundle:
    context: str = ""
    entries: tuple[dict[str, Any], ...] = ()
    budget: dict[str, Any] = field(default_factory=dict)

    @property
    def sources(self) -> list[dict[str, Any]]:
        return [{k: v for k, v in row.items() if k not in {"node", "item", "metadata"}} for row in self.entries]

    @property
    def nodes(self) -> list[Any]:
        """Copies carrying only selected text; never mutate shared index nodes."""
        result = []
        for entry in self.entries:
            item = copy.deepcopy(entry["item"])
            node = getattr(item, "node", item)
            if hasattr(node, "text"):
                node.text = entry["text"]
            node.metadata = dict(entry["metadata"], citation_id=entry["index"])
            result.append(item)
        return result

    def citations(self, answer: str, *, verify: bool = False, llm: Any = None) -> list[dict[str, Any]]:
        ids = {int(value) for value in re.findall(r"\[(\d+)\]", answer)}
        verification = None
        if verify and ids:
            from pcb_rag.citation_verify import verify_answer_citations

            verification = verify_answer_citations(answer, self.entries, llm=llm)["by_citation"]
        results: list[dict[str, Any]] = []
        for entry in self.sources:
            idx = entry["index"]
            if idx not in ids:
                continue
            item = dict(
                entry,
                source=entry["source_path"],
                matched_text=f"[{idx}]",
                citation_valid=True,
                support_status="unverified",
                # Kept for older clients; a valid number does not prove support.
                confidence="unverified",
            )
            if verification is not None and idx in verification:
                info = verification[idx]
                item["support_status"] = info["support_status"]
                item["confidence"] = info["confidence"]
                item["claim_checks"] = info["claim_checks"]
                if info["suggested_citation_ids"]:
                    item["suggested_citation_ids"] = info["suggested_citation_ids"]
            results.append(item)
        return results

    def verify_citations(self, answer: str, *, llm: Any = None) -> dict[str, Any]:
        """运行句级引用支撑校验，返回声明明细、汇总指标与 CiteFix 纠偏建议。"""
        from pcb_rag.citation_verify import verify_answer_citations

        report = verify_answer_citations(answer, self.entries, llm=llm)
        return {
            "claims": report["claims"],
            "citations": self.citations(answer, verify=True, llm=llm),
            "invalid_citations": self.invalid_citations(answer),
            "repair_suggestions": report["repair_suggestions"],
            "summary": report["summary"],
        }

    def invalid_citations(self, answer: str) -> list[int]:
        ids = {int(value) for value in re.findall(r"\[(\d+)\]", answer)}
        return sorted(ids - {entry["index"] for entry in self.entries})


def _entry(item: Any) -> dict[str, Any]:
    node = getattr(item, "node", item)
    metadata = dict(getattr(node, "metadata", None) or {})
    text = getattr(node, "text", None)
    if text is None:
        try:
            text = node.get_content(metadata_mode="none")
        except (AttributeError, TypeError):
            text = node.get_content() if hasattr(node, "get_content") else str(node)
    source = str(metadata.get("source_path") or metadata.get("file_path") or "未知来源")
    return {
        "item": item,
        "node": node,
        "metadata": metadata,
        "text": str(text or "").strip(),
        "source_path": source,
        "source_name": PurePosixPath(source.replace("\\", "/")).stem,
        "section": str(metadata.get("parent_title") or metadata.get("chunk_section") or metadata.get("section") or ""),
        "page": str(metadata.get("page_label") or metadata.get("page") or ""),
        "table_context_page": str(metadata.get("table_context_page") or ""),
        "chunk_id": str(getattr(node, "id_", "") or metadata.get("chunk_id") or ""),
        "doc_id": str(metadata.get("doc_node_id") or ""),
        "revision": str(metadata.get("revision") or metadata.get("doc_revision") or ""),
        "score": float(getattr(item, "score", 0) or 0),
        "truncated": False,
    }


def build_evidence_bundle(
    items: Sequence[Any],
    budget: int,
    *,
    facts_ratio: float = 0.22,
    demote_low_value: bool = True,
    min_chunk_tokens: int = 0,
    count: Callable[[str], int] = estimate_tokens,
    counter_name: str = "utf8_bytes_upper_bound",
) -> EvidenceBundle:
    """Select against the complete serialization, including labels and sources."""
    budget = max(0, int(budget))
    rows = [_entry(item) for item in items]
    rows = dedupe_by_key(rows, lambda row: row["chunk_id"] or id(row["item"]))
    rows = [row for row in rows if row["text"]]
    if demote_low_value:
        rows.sort(key=lambda row: bool(row["metadata"].get("low_value")))
    facts_budget = max(0, int(budget * min(0.8, max(0.0, facts_ratio))))
    selected: list[dict[str, Any]] = []
    for row in rows:
        candidate = selected + [row]
        if count(render_sections(candidate, facts_budget)) <= budget:
            selected.append(row)
            continue
        # A useful original passage takes priority over a duplicate fact summary.
        if not selected and count(render_sections(candidate, 0)) <= budget:
            facts_budget = 0
            selected.append(row)
            continue
        original = row["text"]
        # Removing summaries can rescue a first large passage with long locators.
        if not selected:
            facts_budget = 0
        previous_tokens = count(render_sections(selected, facts_budget))
        remaining = max(0, budget - previous_tokens)
        if min_chunk_tokens > 0 and remaining < int(min_chunk_tokens):
            break
        lo, hi = 0, len(original)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            row["text"] = original[:mid].rstrip() + "…"
            if count(render_sections(candidate, facts_budget)) <= budget:
                lo = mid
            else:
                hi = mid - 1
        row["text"] = original[:lo].rstrip() + "…"
        if lo and count(render_sections(candidate, facts_budget)) <= budget:
            row["truncated"] = True
            selected.append(row)
            break
        # An oversized source name must not prevent a later short entry fitting.
    context = render_sections(selected, facts_budget)
    for index, row in enumerate(selected, 1):
        row.update(
            index=index,
            citation_id=index,
            tokens=count(row["text"]),
            char_count=len(row["text"]),
            snippet=row["text"][:200],
        )
    used = count(context)
    if used > budget:
        raise ValueError("serialized evidence exceeds its token budget")
    return EvidenceBundle(
        context,
        tuple(selected),
        {
            "context_limit": budget,
            "context_tokens": used,
            "counter": counter_name,
            "usage_kind": "estimated" if count is estimate_tokens else "tokenized",
        },
    )


def build_legacy_evidence_bundle(items, *, max_docs: int, max_chars: int, demote_low_value: bool = True) -> EvidenceBundle:
    """Preserve the explicit fixed-count fallback without token-budget truncation."""
    rows = [_entry(item) for item in items]
    rows = dedupe_by_key(rows, lambda row: row["chunk_id"] or id(row["item"]))
    rows = [row for row in rows if row["text"]]
    if demote_low_value:
        rows.sort(key=lambda row: bool(row["metadata"].get("low_value")))
    rows = rows[: max(0, max_docs)]
    for index, row in enumerate(rows, 1):
        if len(row["text"]) > max(0, max_chars):
            row["text"] = row["text"][: max(0, max_chars)] + "..."
            row["truncated"] = True
        row.update(
            index=index,
            citation_id=index,
            tokens=estimate_tokens(row["text"]),
            char_count=len(row["text"]),
            snippet=row["text"][:200],
        )
    context = "\n\n---\n\n".join(
        f"[{row['index']}] {row['source_name']}"
        + (f" · {row['section']}" if row["section"] else "")
        + f"\n{row['text']}"
        for row in rows
    )
    return EvidenceBundle(
        context,
        tuple(rows),
        {"legacy": True, "context_tokens": estimate_tokens(context), "counter": "utf8_bytes_upper_bound"},
    )


@dataclass(frozen=True)
class GenerationRequest:
    prompt: str
    evidence: EvidenceBundle
    system_prompt: str = ""
    user_prompt: str = ""


_CACHE_SPLIT_MARKERS = (
    "\n对话历史",
    "\n参考文档",
    "\n【事实摘要】",
    "\n【原文证据】",
    "\n用户问题",
)


def split_prompt_for_cache(prompt: str) -> tuple[str, str]:
    """将完整 Prompt 拆为「稳定静态前缀（System）+ 动态上下文/问题（User）」。

    静态系统指令与引用规范保持逐字节稳定，使支持 Prefix Caching 的 API
    （DeepSeek / Qwen / OpenAI / Anthropic / Gemini）可直接命中 KV 缓存。
    """
    text = prompt or ""
    cut = -1
    for marker in _CACHE_SPLIT_MARKERS:
        pos = text.find(marker)
        if pos > 0 and (cut < 0 or pos < cut):
            cut = pos
    if cut <= 0:
        return "", text
    return text[:cut].strip(), text[cut:].strip()


def build_generation_request(
    items: Sequence[Any],
    template: str,
    *,
    query: str,
    context_budget: int,
    request_limit: int,
    output_reserve: int,
    values: dict[str, Any] | None = None,
    count: Callable[[str], int] = estimate_tokens,
    bundle: EvidenceBundle | None = None,
    **bundle_options: Any,
) -> GenerationRequest:
    """Budget the exact template, query, history and output reserve together.

    Inputs are never silently shortened. Oversized question/history is an
    explicit error, so a caller can deliberately trim history or reject input.
    """
    values = dict(values or {}, query=query)
    fixed = template.format(**dict(values, context=""))
    available = int(request_limit) - max(0, int(output_reserve)) - count(fixed)
    if available < 0:
        raise ValueError("question/history and output reserve exceed the request window")
    legacy_fallback = bundle is not None and bundle.budget.get("legacy", False)
    allowed = available if legacy_fallback else min(max(0, context_budget), available)
    if legacy_fallback:
        bundle = build_evidence_bundle(
            [row["item"] for row in bundle.entries], allowed, count=count, **bundle_options
        )
    else:
        bundle = bundle if bundle is not None else build_evidence_bundle(items, allowed, count=count, **bundle_options)
    prompt = template.format(**dict(values, context=bundle.context))
    # Some tokenizers merge across context/template boundaries differently.
    while count(prompt) + output_reserve > request_limit and bundle.entries:
        allowed = max(0, allowed - max(1, count(prompt) + output_reserve - request_limit))
        if legacy_fallback:
            # Fixed-count mode keeps the selected documents; trim only the tail
            # to the exact window, using the same budgeted evidence structure.
            bundle = build_evidence_bundle(
                [row["item"] for row in bundle.entries], allowed, count=count, **bundle_options
            )
        else:
            bundle = build_evidence_bundle(items, allowed, count=count, **bundle_options)
        prompt = template.format(**dict(values, context=bundle.context))
    if count(prompt) + output_reserve > request_limit:
        raise ValueError("serialized request exceeds the model window")
    stats = dict(
        bundle.budget,
        request_limit=request_limit,
        prompt_tokens=count(prompt),
        output_reserve=output_reserve,
        request_tokens=count(prompt) + output_reserve,
    )
    sys_prompt, usr_prompt = split_prompt_for_cache(prompt)
    return GenerationRequest(prompt, EvidenceBundle(bundle.context, bundle.entries, stats), sys_prompt, usr_prompt)
