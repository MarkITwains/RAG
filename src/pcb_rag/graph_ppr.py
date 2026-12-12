"""HippoRAG 2 风格的实体-段落二部图 Personalized PageRank (PPR) 多跳检索。

纯标准库实现（零重型依赖，纯 CPU 毫秒级运行），在不发起额外 LLM 调用的前提下，
把知识图谱的实体关系与原始证据段落统一建图并通过 PPR 扩散概率质量，解决固定 1 跳
邻域容易漏掉 2~3 跳关联条款（如 缺陷 -> 工艺 -> 规范 -> 参数指标）的问题。
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Mapping


@dataclass(frozen=True)
class PPRResult:
    """Personalized PageRank 扩散检索结果。"""

    passages: list[dict[str, Any]] = field(default_factory=list)
    entities: list[tuple[str, float]] = field(default_factory=list)
    iterations: int = 0
    converged: bool = False


def _source_records(edge: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "chunk_id": source["chunk_id"],
            "doc_id": source.get("doc_id", ""),
            "revision": source.get("revision", ""),
            "qualifiers": source.get("qualifiers", {}),
        }
        for source in edge.get("contributions", [])
        if source.get("chunk_id") and not source.get("needs_backfill")
    ]


def build_entity_passage_graph(
    graph: Any,
    *,
    passage_edge_weight: float = 0.5,
) -> tuple[dict[tuple[str, str], dict[tuple[str, str], float]], dict[str, dict[str, Any]], dict[str, set[str]]]:
    """从 ``KnowledgeGraph`` 构建加权无向「实体-段落异构图」。

    节点类型：
    - ``("E", entity_name)``：知识图谱实体节点
    - ``("P", chunk_id)``：原始证据段落节点（来自非 backfill 的 edge contributions）

    边结构：
    - 实体 ↔ 实体：按知识图谱三元组边权累加
    - 实体 ↔ 段落：连接三元组两端实体与对应的证据段落，按 ``passage_edge_weight`` 缩放
    """
    adjacency: dict[tuple[str, str], dict[tuple[str, str], float]] = defaultdict(lambda: defaultdict(float))
    passage_meta: dict[str, dict[str, Any]] = {}
    passage_entities: dict[str, set[str]] = defaultdict(set)

    edges = getattr(graph, "edges", None) or {}
    p_weight = max(0.05, float(passage_edge_weight))

    for edge in edges.values():
        head = str(edge.get("h") or "").strip()
        tail = str(edge.get("t") or "").strip()
        if not head or not tail:
            continue
        weight = max(0.1, float(edge.get("w", 1.0) or 1.0))
        h_node = ("E", head)
        t_node = ("E", tail)
        if h_node != t_node:
            adjacency[h_node][t_node] += weight
            adjacency[t_node][h_node] += weight
        else:
            adjacency.setdefault(h_node, defaultdict(float))

        for source in _source_records(edge):
            cid = str(source["chunk_id"])
            p_node = ("P", cid)
            passage_meta.setdefault(cid, source)
            passage_entities[cid].add(head)
            passage_entities[cid].add(tail)
            # 实体与证据段落双向相连，支持「实体->多跳实体->段落」与「种子段落->实体->关联段落」
            adjacency[h_node][p_node] += p_weight
            adjacency[p_node][h_node] += p_weight
            if t_node != h_node:
                adjacency[t_node][p_node] += p_weight
                adjacency[p_node][t_node] += p_weight

    return adjacency, passage_meta, passage_entities


def hipporag_ppr_retrieve(
    graph: Any,
    entity_seeds: Mapping[str, float],
    passage_seeds: Mapping[str, float] | None = None,
    *,
    damping: float = 0.85,
    max_iter: int = 100,
    tol: float = 1e-6,
    passage_edge_weight: float = 0.5,
    passage_seed_weight: float = 0.15,
    top_k: int = 20,
    top_entities: int = 12,
) -> PPRResult:
    """运行 HippoRAG 2 风格的实体-段落联合 Personalized PageRank 检索。

    Args:
        graph: ``pcb_rag.graph_rag.KnowledgeGraph`` 实例。
        entity_seeds: 实体名 -> 初始激活权重（如实体链接分 + 实体描述余弦相似度）。
        passage_seeds: 可选段落 ``chunk_id`` -> 初始激活权重（HippoRAG 2 段落联合锚定）。
        damping: 阻尼系数 ``alpha``（默认 0.85，越大越鼓励多跳扩散）。
        max_iter: 最大幂迭代轮次。
        tol: L1 收敛阈值。
        passage_edge_weight: 实体-段落连接边权重系数。
        passage_seed_weight: 段落种子相对实体种子的缩放系数（保持图谱实体主导多跳推理）。
        top_k: 返回的最高分段落数量。
        top_entities: 返回的最高分激活实体数量（便于解释多跳路径）。
    """
    if top_k <= 0:
        return PPRResult()

    adjacency, passage_meta, passage_entities = build_entity_passage_graph(
        graph,
        passage_edge_weight=passage_edge_weight,
    )
    if not adjacency:
        return PPRResult()

    personalization: dict[tuple[str, str], float] = {}
    for name, score in (entity_seeds or {}).items():
        val = float(score or 0.0)
        node = ("E", str(name))
        if val > 0 and node in adjacency:
            personalization[node] = personalization.get(node, 0.0) + val

    p_scale = max(0.0, float(passage_seed_weight))
    if passage_seeds and p_scale > 0:
        for cid, score in passage_seeds.items():
            val = float(score or 0.0) * p_scale
            node = ("P", str(cid))
            if val > 0 and node in adjacency:
                personalization[node] = personalization.get(node, 0.0) + val

    total_seed = sum(personalization.values())
    if total_seed <= 0:
        return PPRResult()
    personalization = {node: val / total_seed for node, val in personalization.items()}

    nodes = list(adjacency.keys())
    out_weights = {node: sum(neighbors.values()) for node, neighbors in adjacency.items()}
    dangling_nodes = [node for node in nodes if out_weights[node] <= 0.0]

    alpha = min(0.99, max(0.05, float(damping)))
    ranks: dict[tuple[str, str], float] = {node: personalization.get(node, 0.0) for node in nodes}

    converged = False
    iterations = 0
    for step in range(1, max(1, int(max_iter)) + 1):
        iterations = step
        dangling_mass = sum(ranks[node] for node in dangling_nodes)
        base_factor = (1.0 - alpha) + alpha * dangling_mass
        next_ranks: dict[tuple[str, str], float] = {
            node: base_factor * personalization.get(node, 0.0) for node in nodes
        }
        for src, neighbors in adjacency.items():
            src_rank = ranks[src]
            out_w = out_weights[src]
            if src_rank <= 0.0 or out_w <= 0.0:
                continue
            share = alpha * src_rank / out_w
            for dst, edge_w in neighbors.items():
                next_ranks[dst] += share * edge_w

        diff = sum(abs(next_ranks[node] - ranks[node]) for node in nodes)
        ranks = next_ranks
        if diff <= tol:
            converged = True
            break

    entity_ranking = sorted(
        ((node[1], score) for node, score in ranks.items() if node[0] == "E" and score > 0),
        key=lambda item: (-item[1], item[0]),
    )
    entity_score_map = dict(entity_ranking)

    passage_ranking = sorted(
        ((node[1], score) for node, score in ranks.items() if node[0] == "P" and score > 0),
        key=lambda item: (-item[1], item[0]),
    )[:top_k]

    passages: list[dict[str, Any]] = []
    for cid, score in passage_ranking:
        meta = passage_meta.get(cid, {"chunk_id": cid, "doc_id": "", "revision": "", "qualifiers": {}})
        linked = sorted(
            passage_entities.get(cid, ()),
            key=lambda ent: (-entity_score_map.get(ent, 0.0), ent),
        )[:6]
        passages.append(
            dict(
                meta,
                chunk_id=cid,
                score=float(score),
                route="hipporag_ppr",
                activated_entities=linked,
            )
        )

    return PPRResult(
        passages=passages,
        entities=[(name, round(score, 6)) for name, score in entity_ranking[: max(0, int(top_entities))]],
        iterations=iterations,
        converged=converged,
    )


__all__ = [
    "PPRResult",
    "build_entity_passage_graph",
    "hipporag_ppr_retrieve",
]
