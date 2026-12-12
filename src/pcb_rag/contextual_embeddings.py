"""API 原生语境向量化客户端（Voyage ``voyage-context-3`` & Jina v4 ``late_chunking``）。

无需本地 GPU，也不需要为每个 chunk 单独调用 LLM 生成上下文摘要：

- **Voyage Contextualized Chunk Embeddings (``voyage-context-3``)**：
  对接 ``POST /v1/contextualizedembeddings``，按父节/文档分组一次性发送
  ``inputs=[[chunk_1, chunk_2, ...]]``，服务端在 120K 上下文内原生编码每块带全局语境的向量。
- **Jina Embeddings v4 (``late_chunking=true``)**：
  对接 ``POST /v1/embeddings``，显式携带 ``task="retrieval.passage"`` / ``"retrieval.query"``
  与 ``late_chunking=true``，在 32K 长上下文内先编码全段再按块池化。
"""

from __future__ import annotations

import math
from typing import Any, List, Sequence

__all__ = [
    "JinaV4Embedding",
    "VoyageContextEmbedding",
    "embed_nodes_grouped_by_parent",
]


def _validate_vector_list(rows: Sequence[Any], expected_count: int, expected_dim: int = 0) -> List[List[float]]:
    if len(rows) != expected_count:
        raise ValueError(f"Contextual embedding count mismatch: expected {expected_count}, got {len(rows)}")
    vectors: List[List[float]] = []
    for vec in rows:
        if not isinstance(vec, list) or not vec:
            raise ValueError("Invalid contextual embedding vector payload")
        floats = [float(v) for v in vec]
        if any(not math.isfinite(v) for v in floats):
            raise ValueError("Non-finite float in contextual embedding vector")
        if expected_dim and len(floats) != expected_dim:
            raise ValueError(f"Expected embedding dim {expected_dim}, got {len(floats)}")
        vectors.append(floats)
    return vectors


class VoyageContextEmbedding:
    """Voyage AI ``voyage-context-3`` 分组语境向量化适配器（支持 LlamaIndex 嵌入协议）。"""

    def __init__(
        self,
        *,
        model_name: str = "voyage-context-3",
        api_base: str = "https://api.voyageai.com/v1",
        api_key: str = "",
        output_dimension: int = 1024,
        timeout: float = 120.0,
        embed_batch_size: int = 16,
    ) -> None:
        self.model_name = model_name
        self.api_base = api_base.rstrip("/")
        self.api_key = api_key
        self.output_dimension = int(output_dimension or 0)
        self.expected_dimension = self.output_dimension
        self.timeout = float(timeout)
        self.embed_batch_size = max(1, int(embed_batch_size))

    def _endpoint(self) -> str:
        if self.api_base.endswith("/contextualizedembeddings"):
            return self.api_base
        return f"{self.api_base}/contextualizedembeddings"

    def _call_api(self, groups: Sequence[Sequence[str]], *, input_type: str) -> List[List[List[float]]]:
        import requests
        from pcb_rag.usage import finish_usage, reserve_usage

        flat_texts = [text for group in groups for text in group]
        ticket = reserve_usage("embedding", flat_texts, self.model_name)
        payload: dict[str, Any] = {
            "inputs": [list(group) for group in groups],
            "model": self.model_name,
            "input_type": input_type,
        }
        if self.output_dimension > 0:
            payload["output_dimension"] = self.output_dimension
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        try:
            resp = requests.post(self._endpoint(), json=payload, headers=headers, timeout=self.timeout)
            resp.raise_for_status()
            data = resp.json()
        except BaseException:
            finish_usage(ticket, error=True)
            raise
        finish_usage(ticket, data)

        outer = data.get("data")
        if not isinstance(outer, list) or len(outer) != len(groups):
            raise ValueError("Invalid Voyage contextualized embeddings response")
        grouped_vectors: List[List[List[float]]] = []
        for group_idx, item in enumerate(sorted(outer, key=lambda x: int(x.get("index", 0)))):
            inner = item.get("data") if isinstance(item, dict) else None
            if not isinstance(inner, list):
                raise ValueError("Missing chunk embeddings inside Voyage contextualized group")
            ordered = sorted(inner, key=lambda x: int(x.get("index", 0)))
            raw_vecs = [entry.get("embedding") for entry in ordered]
            grouped_vectors.append(
                _validate_vector_list(raw_vecs, len(groups[group_idx]), self.output_dimension)
            )
        return grouped_vectors

    def get_contextualized_document_embeddings(self, groups: Sequence[Sequence[str]]) -> List[List[List[float]]]:
        """按文档/父节分组生成带全局语境的 chunk 向量。"""
        if not groups:
            return []
        out: List[List[List[float]]] = []
        for start in range(0, len(groups), self.embed_batch_size):
            batch = groups[start : start + self.embed_batch_size]
            out.extend(self._call_api(batch, input_type="document"))
        return out

    def get_query_embedding(self, query: str) -> List[float]:
        return self._call_api([[query]], input_type="query")[0][0]

    async def aget_query_embedding(self, query: str) -> List[float]:
        return self.get_query_embedding(query)

    def get_text_embedding(self, text: str) -> List[float]:
        return self._call_api([[text]], input_type="document")[0][0]

    def get_text_embedding_batch(self, texts: Sequence[str], show_progress: bool = False) -> List[List[float]]:
        if not texts:
            return []
        return self._call_api([list(texts)], input_type="document")[0]


class JinaV4Embedding:
    """Jina Embeddings v4 API 适配器（支持 ``late_chunking`` 与不对称 ``task`` 适配器）。"""

    def __init__(
        self,
        *,
        model_name: str = "jina-embeddings-v4",
        api_base: str = "https://api.jina.ai/v1",
        api_key: str = "",
        dimensions: int = 0,
        late_chunking: bool = True,
        timeout: float = 120.0,
        embed_batch_size: int = 16,
    ) -> None:
        self.model_name = model_name
        self.api_base = api_base.rstrip("/")
        self.api_key = api_key
        self.dimensions = int(dimensions or 0)
        self.expected_dimension = self.dimensions
        self.late_chunking = bool(late_chunking)
        self.timeout = float(timeout)
        self.embed_batch_size = max(1, int(embed_batch_size))

    def _endpoint(self) -> str:
        if self.api_base.endswith("/embeddings"):
            return self.api_base
        return f"{self.api_base}/embeddings"

    def _call_api(self, texts: Sequence[str], *, task: str, late_chunking: bool) -> List[List[float]]:
        import requests
        from pcb_rag.usage import finish_usage, reserve_usage

        ticket = reserve_usage("embedding", list(texts), self.model_name)
        payload: dict[str, Any] = {
            "model": self.model_name,
            "input": list(texts),
            "task": task,
        }
        if late_chunking and len(texts) > 1:
            payload["late_chunking"] = True
        if self.dimensions > 0:
            payload["dimensions"] = self.dimensions
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        try:
            resp = requests.post(self._endpoint(), json=payload, headers=headers, timeout=self.timeout)
            resp.raise_for_status()
            data = resp.json()
        except BaseException:
            finish_usage(ticket, error=True)
            raise
        finish_usage(ticket, data)

        rows = data.get("data")
        if not isinstance(rows, list):
            raise ValueError("Invalid Jina embeddings response")
        ordered = sorted(rows, key=lambda x: int(x.get("index", 0)))
        return _validate_vector_list([r.get("embedding") for r in ordered], len(texts), self.dimensions)

    def get_contextualized_document_embeddings(self, groups: Sequence[Sequence[str]]) -> List[List[List[float]]]:
        """对每个父节分组使用 ``late_chunking=True`` 一次性编码全部子块。"""
        return [
            self._call_api(list(group), task="retrieval.passage", late_chunking=self.late_chunking)
            for group in groups
            if group
        ]

    def get_query_embedding(self, query: str) -> List[float]:
        return self._call_api([query], task="retrieval.query", late_chunking=False)[0]

    async def aget_query_embedding(self, query: str) -> List[float]:
        return self.get_query_embedding(query)

    def get_text_embedding(self, text: str) -> List[float]:
        return self._call_api([text], task="retrieval.passage", late_chunking=False)[0]

    def get_text_embedding_batch(self, texts: Sequence[str], show_progress: bool = False) -> List[List[float]]:
        if not texts:
            return []
        out: List[List[float]] = []
        for start in range(0, len(texts), self.embed_batch_size):
            batch = list(texts[start : start + self.embed_batch_size])
            out.extend(self._call_api(batch, task="retrieval.passage", late_chunking=self.late_chunking))
        return out


def embed_nodes_grouped_by_parent(nodes: Sequence[Any], embed_model: Any) -> int:
    """当 embedder 支持分组语境编码时，按 ``parent_id``/``doc_node_id`` 预计算带上下文向量。

    将结果直接写入 ``node.embedding``，避免下游向量库逐条独立 embed 丢失段内上下文。
    返回成功预编码的节点数。
    """
    grouped_fn = getattr(embed_model, "get_contextualized_document_embeddings", None)
    if not callable(grouped_fn) or not nodes:
        return 0

    group_order: list[str] = []
    buckets: dict[str, list[Any]] = {}
    for idx, node in enumerate(nodes):
        md = getattr(node, "metadata", None) or {}
        group_key = str(md.get("parent_id") or md.get("doc_node_id") or md.get("source_path") or f"single:{idx}")
        if group_key not in buckets:
            group_order.append(group_key)
            buckets[group_key] = []
        buckets[group_key].append(node)

    ordered_groups = [buckets[key] for key in group_order]
    text_groups = [[str(getattr(n, "text", "") or "") for n in group] for group in ordered_groups]
    vec_groups = grouped_fn(text_groups)
    count = 0
    for group_nodes, group_vecs in zip(ordered_groups, vec_groups):
        for node, vec in zip(group_nodes, group_vecs):
            node.embedding = vec
            count += 1
    return count
