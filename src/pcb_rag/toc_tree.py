"""PageIndex 风格树状目录推理索引（Tree + Hybrid 双引擎）。

PCB 标准规范（IPC-6012E、GB/T 4677、EDA 手册）天然具有严格的树状章节层级与密集的
条款交叉引用（如“见 4.2.1”“见表 3-2 注 b”）。向量切块容易把目录层级和跨节引用切散。

本模块以零额外数据库的方式，在入库期为每份文档构建轻量 JSON 目录树（``toc_tree.json``），
纳入 ``RevisionStore`` 快照原子发布，在查询期提供：

1. **确定性树导航（毫秒级，零 LLM 成本）**：标准号/条款号/章节标题/交叉引用精确锁定分支；
2. **可选 Agentic LLM 树推理（PageIndex 模式，有界 ``max_hops`` 跳）**：按层级摘要逐步下钻，
   输出带完整 ``tree_path`` 推理路径的目标 ``chunk_ids``；
3. **双入口复用**：既可作为 ``RetrievalPipeline`` 的独立召回路（``toc``）参与配额 RRF 融合，
   也可通过 MCP 工具 ``browse_document_tree`` 直接暴露给外部 Agent。
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

from pcb_rag.pcb_facts import STANDARD
from pcb_rag.revisions import atomic_json

__all__ = [
    "TocNode",
    "TocTreeIndex",
    "build_toc_tree_from_nodes",
    "parse_section_hierarchy",
]

_NUM_SECTION_RE = re.compile(r"^\s*(\d+(?:\.\d+){0,4})\b[\s\.、:：\-]*(.*)$")
_CN_CHAPTER_RE = re.compile(r"^\s*第\s*([一二三四五六七八九十百\d]+)\s*([章节篇部分条])[\s、:：\-]*(.*)$")
_APPENDIX_RE = re.compile(r"^\s*(?:附录|Appendix)\s*([A-Za-z\d]+)[\s、:：\-]*(.*)$", re.IGNORECASE)
_MD_HEADING_RE = re.compile(r"^\s*(#{1,6})\s+(.+)$")
_CROSS_REF_RE = re.compile(
    r"(?:见|详见|参见|按|参照|依据|see)\s*(?:第\s*)?(\d+(?:\.\d+){1,3}|附录\s*[A-Za-z]|表\s*\d+(?:[-.]\d+)?)",
    re.IGNORECASE,
)
_QUERY_CLAUSE_RE = re.compile(r"(?:第\s*)?(\d+(?:\.\d+){1,3})(?:\s*[节条])?|附录\s*([A-Za-z])", re.IGNORECASE)

_LLM_TREE_NAV_PROMPT = """你是 PCB 工程规范目录导航专家。请根据用户问题，从下面的目录候选节点中选出最可能包含答案的节点 ID（最多 {max_select} 个）。

用户问题：{query}

当前层目录候选：
{candidates}

只输出 JSON：{{"selected_ids": ["node_id_1"], "reason": "简短理由"}}"""


@dataclass
class TocNode:
    node_id: str
    title: str
    level: int
    doc_id: str
    source_path: str = ""
    section_code: str = ""
    standards: list[str] = field(default_factory=list)
    start_page: str = ""
    end_page: str = ""
    summary: str = ""
    cross_refs: list[str] = field(default_factory=list)
    chunk_ids: list[str] = field(default_factory=list)
    children: list["TocNode"] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "title": self.title,
            "level": self.level,
            "doc_id": self.doc_id,
            "source_path": self.source_path,
            "section_code": self.section_code,
            "standards": list(self.standards),
            "start_page": self.start_page,
            "end_page": self.end_page,
            "summary": self.summary,
            "cross_refs": list(self.cross_refs),
            "chunk_ids": list(self.chunk_ids),
            "children": [child.to_dict() for child in self.children],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TocNode":
        return cls(
            node_id=str(data.get("node_id") or ""),
            title=str(data.get("title") or ""),
            level=int(data.get("level", 1) or 1),
            doc_id=str(data.get("doc_id") or ""),
            source_path=str(data.get("source_path") or ""),
            section_code=str(data.get("section_code") or ""),
            standards=list(data.get("standards") or []),
            start_page=str(data.get("start_page") or ""),
            end_page=str(data.get("end_page") or ""),
            summary=str(data.get("summary") or ""),
            cross_refs=list(data.get("cross_refs") or []),
            chunk_ids=list(data.get("chunk_ids") or []),
            children=[cls.from_dict(child) for child in (data.get("children") or [])],
        )


def parse_section_hierarchy(title: str) -> tuple[str, int, str]:
    """从章节标题解析 ``(section_code, level, clean_title)``。"""
    raw = (title or "").strip()
    if not raw:
        return "", 2, "未命名章节"

    md = _MD_HEADING_RE.match(raw)
    if md:
        hashes, rest = md.group(1), md.group(2).strip()
        code, sub_level, clean = parse_section_hierarchy(rest)
        return code, max(1, min(len(hashes), sub_level if code else len(hashes))), clean

    num = _NUM_SECTION_RE.match(raw)
    if num:
        code = num.group(1).strip()
        level = min(5, code.count(".") + 1)
        return code, level, raw

    app = _APPENDIX_RE.match(raw)
    if app:
        return f"附录{app.group(1).upper()}", 1, raw

    cn = _CN_CHAPTER_RE.match(raw)
    if cn:
        unit = cn.group(2)
        level = 1 if unit in {"篇", "部", "章"} else 2 if unit == "节" else 3
        return f"第{cn.group(1)}{unit}", level, raw

    return "", 2, raw


def _extract_summary(texts: Sequence[str], max_chars: int = 180) -> str:
    from pcb_rag.context_budget import extract_fact_sentences

    joined = "\n".join(t for t in texts if t)[:2400]
    fact = extract_fact_sentences(joined, limit=2, max_chars=max_chars)
    if fact:
        return fact
    return re.sub(r"\s+", " ", joined).strip()[:max_chars]


def _extract_cross_refs(text: str) -> list[str]:
    refs: list[str] = []
    for match in _CROSS_REF_RE.finditer(text or ""):
        ref = re.sub(r"\s+", "", match.group(1))
        if ref and ref not in refs:
            refs.append(ref)
    return refs[:8]


def _query_terms(text: str) -> set[str]:
    terms: set[str] = set()
    for token in re.findall(r"[A-Za-z0-9_.\-/]+", (text or "").lower()):
        if len(token) >= 2:
            terms.add(token)
    for run in re.findall(r"[\u4e00-\u9fff]+", text or ""):
        if len(run) >= 2:
            terms.add(run)
            for i in range(len(run) - 1):
                terms.add(run[i : i + 2])
    return terms


def _page_sort_key(page: str) -> tuple[int, str]:
    m = re.search(r"\d+", str(page or ""))
    return (int(m.group(0)) if m else 10**9, str(page or ""))


def _collect_subtree_chunks(node: TocNode) -> list[str]:
    out: list[str] = list(node.chunk_ids)
    for child in node.children:
        for cid in _collect_subtree_chunks(child):
            if cid not in out:
                out.append(cid)
    return out


class TocTreeIndex:
    """多文档树状目录索引（PageIndex 风格推理检索）。"""

    def __init__(self, documents: Sequence[TocNode] = (), *, revision: str = "") -> None:
        self.documents: list[TocNode] = list(documents)
        self.revision = revision

    @property
    def is_empty(self) -> bool:
        return not self.documents

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": 1,
            "revision": self.revision,
            "documents": [doc.to_dict() for doc in self.documents],
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "TocTreeIndex":
        docs = [TocNode.from_dict(item) for item in (payload.get("documents") or [])]
        return cls(docs, revision=str(payload.get("revision") or ""))

    def save(self, path: str | Path) -> str:
        target = Path(path)
        atomic_json(target, self.to_dict())
        return str(target.resolve())

    @classmethod
    def load(cls, path: str | Path) -> Optional["TocTreeIndex"]:
        target = Path(path)
        if not target.is_file():
            return None
        try:
            payload = json.loads(target.read_text(encoding="utf-8"))
        except Exception:
            return None
        if not isinstance(payload, dict):
            return None
        return cls.from_dict(payload)

    def outline(self, *, doc_filter: str = "", max_depth: int = 3) -> list[dict[str, Any]]:
        """返回供外部 Agent 浏览的紧凑目录树摘要。"""
        needle = (doc_filter or "").strip().lower()

        def _render(node: TocNode, depth: int) -> dict[str, Any]:
            item: dict[str, Any] = {
                "node_id": node.node_id,
                "title": node.title,
                "section_code": node.section_code,
                "pages": f"{node.start_page}-{node.end_page}".strip("-") if (node.start_page or node.end_page) else "",
                "standards": node.standards[:4],
                "summary": node.summary,
                "chunk_count": len(_collect_subtree_chunks(node)),
            }
            if node.cross_refs:
                item["cross_refs"] = node.cross_refs
            if depth < max_depth and node.children:
                item["children"] = [_render(c, depth + 1) for c in node.children]
            return item

        out = []
        for doc in self.documents:
            if needle and needle not in doc.title.lower() and needle not in doc.source_path.lower():
                if not any(needle in s.lower() for s in doc.standards):
                    continue
            out.append(_render(doc, 1))
        return out

    def _score_node(
        self,
        node: TocNode,
        q_terms: set[str],
        q_standards: set[str],
        q_clauses: set[str],
        path_prefix: str = "",
    ) -> float:
        score = 0.0
        node_stds = {re.sub(r"[\s\-_/]+", "", s).lower() for s in node.standards}
        if q_standards and (q_standards & node_stds):
            score += 4.5 * len(q_standards & node_stds)
        if q_clauses and node.section_code:
            norm_code = re.sub(r"\s+", "", node.section_code).lower()
            for clause in q_clauses:
                if norm_code == clause:
                    score += 6.0
                elif norm_code.startswith(clause + ".") or clause.startswith(norm_code + "."):
                    score += 2.5

        title_terms = _query_terms(f"{path_prefix} {node.title} {node.source_path}")
        summary_terms = _query_terms(node.summary)
        if q_terms:
            title_hits = len(q_terms & title_terms)
            summary_hits = len(q_terms & summary_terms)
            score += 2.2 * (title_hits / len(q_terms)) + 1.2 * (summary_hits / len(q_terms))
            score += 0.25 * min(title_hits, 6)
        return score

    def _llm_pick_nodes(self, query: str, candidates: Sequence[TocNode], llm: Any, max_select: int = 3) -> list[str]:
        from pcb_rag.usage import model_complete

        lines = [
            f"- id={n.node_id} | 标题={n.title} | 页码={n.start_page}-{n.end_page} | 摘要={n.summary[:120]}"
            for n in candidates[:12]
        ]
        prompt = _LLM_TREE_NAV_PROMPT.format(query=query[:500], candidates="\n".join(lines), max_select=max_select)
        try:
            resp = model_complete(llm, prompt)
            raw = resp.text if hasattr(resp, "text") else str(resp)
            raw = re.sub(r"<think>.*?</think>", "", raw or "", flags=re.DOTALL)
            match = re.search(r"\{.*\}", raw, re.DOTALL)
            if not match:
                return []
            data = json.loads(match.group(0))
            picked = data.get("selected_ids")
            if isinstance(picked, list):
                valid = {n.node_id for n in candidates}
                return [str(nid) for nid in picked if str(nid) in valid][:max_select]
        except Exception:
            return []
        return []

    def search(
        self,
        query: str,
        *,
        top_k: int = 6,
        max_hops: int = 3,
        llm: Any = None,
        follow_cross_refs: bool = True,
    ) -> list[dict[str, Any]]:
        """沿目录树定位最相关章节并返回带 ``tree_path`` 的证据 ``chunk_id`` 列表。"""
        if not query or not query.strip() or self.is_empty or top_k <= 0:
            return []

        q_terms = _query_terms(query)
        q_standards = {re.sub(r"[\s\-_/]+", "", m.group(0)).lower() for m in STANDARD.finditer(query)}
        q_clauses: set[str] = set()
        for m in _QUERY_CLAUSE_RE.finditer(query):
            if m.group(1):
                q_clauses.add(m.group(1).lower())
            elif m.group(2):
                q_clauses.add(f"附录{m.group(2).lower()}")

        # 收集同文档内 section_code -> node 映射用于交叉引用跳转
        by_doc_code: dict[tuple[str, str], TocNode] = {}

        def _index_codes(node: TocNode) -> None:
            if node.section_code:
                by_doc_code[(node.doc_id, re.sub(r"\s+", "", node.section_code).lower())] = node
            for ch in node.children:
                _index_codes(ch)

        for doc in self.documents:
            _index_codes(doc)

        scored_nodes: list[tuple[float, list[str], TocNode]] = []
        # 逐层推理导航（有界 max_hops）
        frontier: list[tuple[TocNode, list[str], float]] = [(doc, [doc.title], 0.0) for doc in self.documents]

        for _hop in range(max(1, int(max_hops))):
            if not frontier:
                break
            layer_scored: list[tuple[float, list[str], TocNode]] = []
            for node, path, parent_bonus in frontier:
                local_score = self._score_node(node, q_terms, q_standards, q_clauses, path_prefix=" ".join(path[:-1]))
                total = local_score + 0.35 * parent_bonus
                layer_scored.append((total, path, node))
            layer_scored.sort(key=lambda item: (-item[0], item[2].node_id))

            # 可选 Agentic LLM 树推理加权（PageIndex 模式）
            llm_boost_ids: set[str] = set()
            if llm is not None and len(layer_scored) > 1:
                llm_boost_ids = set(
                    self._llm_pick_nodes(query, [item[2] for item in layer_scored[:10]], llm, max_select=3)
                )

            next_frontier: list[tuple[TocNode, list[str], float]] = []
            for score, path, node in layer_scored[: max(top_k * 2, 8)]:
                adjusted = score + (3.0 if node.node_id in llm_boost_ids else 0.0)
                if adjusted <= 0.05 and not llm_boost_ids:
                    continue
                scored_nodes.append((adjusted, path, node))
                for child in node.children:
                    next_frontier.append((child, path + [child.title], adjusted))
            frontier = next_frontier

        # 按节点得分汇总 chunk，保留最优路径，并可选追踪同文档条款交叉引用
        chunk_hits: dict[str, dict[str, Any]] = {}
        scored_nodes.sort(key=lambda item: (-item[0], -len(item[1]), item[2].node_id))
        for score, path, node in scored_nodes:
            target_chunks = list(node.chunk_ids) or _collect_subtree_chunks(node)[:3]
            for rank_in_node, cid in enumerate(target_chunks):
                chunk_score = score / (1.0 + 0.12 * rank_in_node)
                prev = chunk_hits.get(cid)
                if prev is None or chunk_score > prev["score"]:
                    was_cross_ref = bool(prev["via_cross_ref"]) if prev else False
                    chunk_hits[cid] = {
                        "chunk_id": cid,
                        "doc_id": node.doc_id,
                        "node_id": node.node_id,
                        "title": node.title,
                        "tree_path": " > ".join(path),
                        "score": round(float(chunk_score), 6),
                        "via_cross_ref": was_cross_ref,
                    }
            if follow_cross_refs and node.cross_refs:
                for ref in node.cross_refs:
                    target = by_doc_code.get((node.doc_id, ref.lower()))
                    if target is None or target.node_id == node.node_id:
                        continue
                    for cid in (target.chunk_ids or _collect_subtree_chunks(target)[:2]):
                        ref_score = score * 0.72
                        prev = chunk_hits.get(cid)
                        if prev is None:
                            chunk_hits[cid] = {
                                "chunk_id": cid,
                                "doc_id": target.doc_id,
                                "node_id": target.node_id,
                                "title": target.title,
                                "tree_path": " > ".join(path) + f" -> [交叉引用 {ref}] {target.title}",
                                "score": round(float(ref_score), 6),
                                "via_cross_ref": True,
                            }
                        elif not prev["via_cross_ref"]:
                            prev["score"] = round(float(max(prev["score"], ref_score) + 0.15 * ref_score), 6)
                            prev["via_cross_ref"] = True
                            prev["tree_path"] = prev["tree_path"] + f" | [被 {node.title} 交叉引用 {ref}]"

        ranked = sorted(chunk_hits.values(), key=lambda item: (-item["score"], item["chunk_id"]))
        return ranked[:top_k]

    def retrieve_sources(
        self,
        query: str,
        fetch: Callable[[Sequence[str]], Sequence[Any]],
        *,
        top_k: int = 6,
        allowed: Optional[Callable[[Sequence[Any]], Sequence[Any]]] = None,
        llm: Any = None,
    ) -> list[Any]:
        """检索并回查可授权的原文 ``NodeWithScore``，直接参与主融合管道。"""
        from llama_index.core.schema import NodeWithScore

        hits = self.search(
            query,
            top_k=max(top_k * 3, 12),
            max_hops=int(os.getenv("TOC_TREE_MAX_HOPS", "3")),
            llm=llm,
        )
        if not hits:
            return []
        by_id = {hit["chunk_id"]: hit for hit in hits}
        fetched = [node for node in fetch([hit["chunk_id"] for hit in hits]) if getattr(node, "id_", None) in by_id]
        if allowed is not None:
            auth_ids = {node.id_ for node in allowed(fetched)}
            fetched = [node for node in fetched if node.id_ in auth_ids]
        out: list[Any] = []
        for node in fetched:
            hit = by_id[node.id_]
            node.metadata = dict(
                node.metadata,
                toc_tree_path=hit["tree_path"],
                toc_node_id=hit["node_id"],
                toc_via_cross_ref=hit["via_cross_ref"],
            )
            out.append(NodeWithScore(node=node, score=hit["score"]))
        out.sort(key=lambda item: (-float(item.score or 0.0), item.node.id_))
        return out[:top_k]


def build_toc_tree_from_nodes(nodes: Sequence[Any], *, revision: str = "") -> TocTreeIndex:
    """从入库切块（含 parent/child）构建多文档层级目录树（零 LLM 成本）。"""
    by_doc: dict[str, list[Any]] = {}
    for node in nodes:
        md = getattr(node, "metadata", None) or {}
        if md.get("node_level") == "parent":
            continue
        doc_id = str(md.get("doc_node_id") or md.get("source_path") or "unknown")
        by_doc.setdefault(doc_id, []).append(node)

    doc_roots: list[TocNode] = []
    for doc_id, doc_nodes in sorted(by_doc.items()):
        first_md = getattr(doc_nodes[0], "metadata", None) or {}
        source_path = str(first_md.get("source_path") or first_md.get("file_path") or doc_id)
        doc_title = Path(source_path).stem or doc_id

        # 按出现顺序聚合相同章节
        section_order: list[str] = []
        section_buckets: dict[str, list[Any]] = {}
        doc_standards: list[str] = []
        for std in STANDARD.findall(source_path):
            s = std.strip()
            if s and s not in doc_standards:
                doc_standards.append(s)

        for node in doc_nodes:
            md = getattr(node, "metadata", None) or {}
            title = str(md.get("parent_title") or md.get("chunk_section") or md.get("section") or "").strip()
            if not title:
                first_line = (getattr(node, "text", "") or "").strip().splitlines()[0][:60] if getattr(node, "text", "") else "正文"
                title = first_line or "正文"
            if title not in section_buckets:
                section_order.append(title)
                section_buckets[title] = []
            section_buckets[title].append(node)
            for std in STANDARD.findall(getattr(node, "text", "") or ""):
                s = std.strip()
                if s and s not in doc_standards and len(doc_standards) < 12:
                    doc_standards.append(s)

        root_pages = sorted(
            {
                str((getattr(n, "metadata", None) or {}).get("page_label") or (getattr(n, "metadata", None) or {}).get("page") or "")
                for n in doc_nodes
                if (getattr(n, "metadata", None) or {}).get("page_label") or (getattr(n, "metadata", None) or {}).get("page")
            },
            key=_page_sort_key,
        )
        root = TocNode(
            node_id=f"doc:{doc_id}",
            title=doc_title,
            level=0,
            doc_id=doc_id,
            source_path=source_path,
            standards=doc_standards,
            start_page=root_pages[0] if root_pages else "",
            end_page=root_pages[-1] if root_pages else "",
            summary=_extract_summary([getattr(n, "text", "") for n in doc_nodes[:4]]),
        )

        # 用栈根据章节层级挂树（如 3 -> 3.6 -> 3.6.1）
        stack: list[TocNode] = [root]
        for idx, raw_title in enumerate(section_order, 1):
            bucket = section_buckets[raw_title]
            code, level, clean_title = parse_section_hierarchy(raw_title)
            pages = sorted(
                {
                    str((getattr(n, "metadata", None) or {}).get("page_label") or (getattr(n, "metadata", None) or {}).get("page") or "")
                    for n in bucket
                    if (getattr(n, "metadata", None) or {}).get("page_label") or (getattr(n, "metadata", None) or {}).get("page")
                },
                key=_page_sort_key,
            )
            texts = [str(getattr(n, "text", "") or "") for n in bucket]
            sec_stds: list[str] = list(doc_standards[:3])
            for t in texts:
                for m in STANDARD.findall(t):
                    s = m.strip()
                    if s and s not in sec_stds and len(sec_stds) < 8:
                        sec_stds.append(s)
            refs: list[str] = []
            for t in texts:
                for ref in _extract_cross_refs(t):
                    if ref not in refs:
                        refs.append(ref)
            sec_node = TocNode(
                node_id=f"{doc_id}:s{idx}",
                title=clean_title,
                level=max(1, level),
                doc_id=doc_id,
                source_path=source_path,
                section_code=code,
                standards=sec_stds,
                start_page=pages[0] if pages else "",
                end_page=pages[-1] if pages else "",
                summary=_extract_summary(texts),
                cross_refs=refs[:8],
                chunk_ids=[str(getattr(n, "id_", "") or "") for n in bucket if getattr(n, "id_", "")],
            )
            while len(stack) > 1:
                top = stack[-1]
                if top.level >= sec_node.level:
                    stack.pop()
                    continue
                # 数字条款号只挂在前缀一致的父节下（防止 4.2.1 误挂到 3.6 下方）
                if (
                    sec_node.section_code
                    and top.section_code
                    and sec_node.section_code[0].isdigit()
                    and top.section_code[0].isdigit()
                    and not sec_node.section_code.startswith(top.section_code + ".")
                ):
                    stack.pop()
                    continue
                break
            stack[-1].children.append(sec_node)
            stack.append(sec_node)

        doc_roots.append(root)

    return TocTreeIndex(doc_roots, revision=revision)
