"""Milvus 2.5/2.6 原生 BM25 全文检索与单次 RPC Hybrid Search 适配器。

利用 Milvus 2.5+ 内置 ``FunctionType.BM25`` 与 ``SPARSE_FLOAT_VECTOR``（含中文 ``jieba``
分词器），可在向量库内核直接完成 Dense + BM25 + ACL/元数据过滤下推 + RRF/加权融合，
无需在应用进程维护独立的本地 JSONL 词法缓存；同时兼容无原生 BM25 字段的旧集合，
通过 ``has_native_bm25_support`` 自动探测并在 ``auto`` 模式下平滑回退到本地 BM25。
"""

from __future__ import annotations

import json
import os
from typing import Any, Sequence

DEFAULT_TEXT_FIELD = "text"
DEFAULT_DENSE_FIELD = "embedding"
DEFAULT_SPARSE_FIELD = "sparse_bm25"


def _escape_milvus_str(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"')


def _format_scalar(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    return f'"{_escape_milvus_str(str(value))}"'


def _op_name(op: Any) -> str:
    if op is None:
        return "=="
    if hasattr(op, "value"):
        return str(op.value).lower()
    return str(op).lower()


def compile_milvus_filter_expr(filters: Any) -> str:
    """将 LlamaIndex ``MetadataFilters``（含嵌套 AND/OR ACL 子树）编译为 Milvus filter 表达式。"""
    if filters is None:
        return ""
    if isinstance(filters, str):
        return filters.strip()

    sub_filters = getattr(filters, "filters", None)
    if sub_filters is not None:
        cond = getattr(filters, "condition", "and")
        cond_str = (cond.value if hasattr(cond, "value") else str(cond)).strip().lower()
        joiner = " or " if cond_str == "or" else " and "
        parts = [compile_milvus_filter_expr(item) for item in sub_filters]
        parts = [p for p in parts if p]
        if not parts:
            return ""
        if len(parts) == 1:
            return parts[0]
        return "(" + joiner.join(parts) + ")"

    key = str(getattr(filters, "key", "") or "").strip()
    if not key:
        return ""
    op = _op_name(getattr(filters, "operator", "=="))
    value = getattr(filters, "value", None)

    if op in {"==", "eq"}:
        return f"{key} == {_format_scalar(value)}"
    if op in {"!=", "ne"}:
        return f"{key} != {_format_scalar(value)}"
    if op in {">", "gt"}:
        return f"{key} > {_format_scalar(value)}"
    if op in {">=", "gte"}:
        return f"{key} >= {_format_scalar(value)}"
    if op in {"<", "lt"}:
        return f"{key} < {_format_scalar(value)}"
    if op in {"<=", "lte"}:
        return f"{key} <= {_format_scalar(value)}"
    if op in {"in", "any"} and isinstance(value, (list, tuple, set)):
        items = ", ".join(_format_scalar(v) for v in value)
        return f"{key} in [{items}]"
    if op in {"nin", "not_in"} and isinstance(value, (list, tuple, set)):
        items = ", ".join(_format_scalar(v) for v in value)
        return f"not ({key} in [{items}])"
    if op in {"text_match", "contains"}:
        escaped = _escape_milvus_str(str(value or ""))
        return f'{key} like "%{escaped}%"'
    return f"{key} == {_format_scalar(value)}"


def has_native_bm25_support(
    client: Any,
    collection_name: str,
    *,
    sparse_field: str = DEFAULT_SPARSE_FIELD,
) -> bool:
    """探测目标 Milvus 集合是否具备原生 BM25 稀疏字段（兼容旧集合平滑回退）。"""
    if client is None or not collection_name:
        return False
    try:
        info = client.describe_collection(collection_name)
    except Exception:
        return False
    if not isinstance(info, dict):
        return False

    fields = info.get("fields") or []
    for field in fields:
        name = field.get("name") if isinstance(field, dict) else getattr(field, "name", None)
        if name == sparse_field:
            return True

    functions = info.get("functions") or []
    for fn in functions:
        outputs = fn.get("output_field_names") if isinstance(fn, dict) else getattr(fn, "output_field_names", None)
        if outputs and sparse_field in outputs:
            return True
    return False


def ensure_bm25_hybrid_collection(
    client: Any,
    collection_name: str,
    dim: int,
    *,
    analyzer: str = "chinese",
    dense_field: str = DEFAULT_DENSE_FIELD,
    text_field: str = DEFAULT_TEXT_FIELD,
    sparse_field: str = DEFAULT_SPARSE_FIELD,
    metric_type: str = "COSINE",
    k1: float = 1.5,
    b: float = 0.75,
) -> bool:
    """创建支持 Milvus 2.5/2.6 原生 BM25 全文检索 + Dense 混合检索的集合。

    若集合已存在则直接返回 ``False``；新建成功返回 ``True``。
    """
    if client.has_collection(collection_name=collection_name):
        return False

    from pymilvus import DataType, Function, FunctionType

    schema = client.create_schema(auto_id=False, enable_dynamic_field=True)
    schema.add_field(field_name="id", datatype=DataType.VARCHAR, is_primary=True, max_length=128)
    schema.add_field(
        field_name=text_field,
        datatype=DataType.VARCHAR,
        max_length=65535,
        enable_analyzer=True,
        analyzer_params={"type": analyzer},
    )
    schema.add_field(field_name=dense_field, datatype=DataType.FLOAT_VECTOR, dim=int(dim))
    schema.add_field(field_name=sparse_field, datatype=DataType.SPARSE_FLOAT_VECTOR)
    schema.add_function(
        Function(
            name="text_bm25_emb",
            function_type=FunctionType.BM25,
            input_field_names=[text_field],
            output_field_names=[sparse_field],
        )
    )

    index_params = client.prepare_index_params()
    index_params.add_index(field_name=dense_field, index_type="AUTOINDEX", metric_type=metric_type)
    index_params.add_index(
        field_name=sparse_field,
        index_type="SPARSE_INVERTED_INDEX",
        metric_type="BM25",
        params={"bm25_k1": float(k1), "bm25_b": float(b)},
    )
    client.create_collection(
        collection_name=collection_name,
        schema=schema,
        index_params=index_params,
        consistency_level="Strong",
    )
    return True


def _hit_to_node_with_score(hit: dict[str, Any], *, text_field: str = DEFAULT_TEXT_FIELD) -> Any:
    from llama_index.core.schema import NodeWithScore, TextNode

    entity = hit.get("entity") if isinstance(hit.get("entity"), dict) else hit
    node_id = str(hit.get("id") or entity.get("id") or "")
    metadata = dict(entity)
    serialized = metadata.pop("_node_content", None)
    parsed: dict[str, Any] = {}
    if serialized:
        try:
            parsed = json.loads(serialized)
            base_meta = dict(parsed.get("metadata") or {})
            base_meta.update(metadata)
            metadata = base_meta
        except Exception:
            pass
    text = str(entity.get(text_field) or parsed.get("text") or "").strip()
    for internal in (text_field, "embedding", "sparse_bm25", "_node_type", "vector"):
        metadata.pop(internal, None)
    node = TextNode(id_=node_id or None, text=text, metadata=metadata)
    score = float(hit.get("distance", hit.get("score", 0.0)) or 0.0)
    return NodeWithScore(node=node, score=score)


class MilvusBM25Retriever:
    """基于 Milvus 2.5/2.6 原生 BM25 函数的词法检索器（可平滑替代本地 JSONL BM25）。"""

    def __init__(
        self,
        client: Any,
        collection_name: str,
        *,
        similarity_top_k: int = 10,
        filters: Any = None,
        sparse_field: str = DEFAULT_SPARSE_FIELD,
        text_field: str = DEFAULT_TEXT_FIELD,
        timeout: float = 30.0,
    ) -> None:
        self.client = client
        self.collection_name = collection_name
        self.similarity_top_k = max(1, int(similarity_top_k))
        self.filters = filters
        self.sparse_field = sparse_field
        self.text_field = text_field
        self.timeout = float(timeout)

    def retrieve(self, query_str: str) -> list[Any]:
        text = (query_str or "").strip()
        if not text:
            return []
        expr = compile_milvus_filter_expr(self.filters)
        kwargs: dict[str, Any] = {
            "collection_name": self.collection_name,
            "data": [text],
            "anns_field": self.sparse_field,
            "search_params": {"metric_type": "BM25"},
            "limit": self.similarity_top_k,
            "output_fields": ["*"],
            "timeout": self.timeout,
        }
        if expr:
            kwargs["filter"] = expr
        matches = self.client.search(**kwargs)
        rows = matches[0] if matches else []
        nodes = [_hit_to_node_with_score(hit, text_field=self.text_field) for hit in rows]
        return [item for item in nodes if item.node.text]


class MilvusHybridRetriever:
    """Milvus 2.5/2.6 单次 RPC ``hybrid_search`` 检索器（Dense + Native BM25 + 内核融合）。"""

    def __init__(
        self,
        client: Any,
        collection_name: str,
        embed_model: Any,
        *,
        similarity_top_k: int = 10,
        dense_top_k: int | None = None,
        sparse_top_k: int | None = None,
        filters: Any = None,
        ranker: str = "rrf",
        rrf_k: int = 60,
        weights: Sequence[float] = (0.7, 0.3),
        dense_field: str = DEFAULT_DENSE_FIELD,
        sparse_field: str = DEFAULT_SPARSE_FIELD,
        text_field: str = DEFAULT_TEXT_FIELD,
        dense_metric: str = "COSINE",
        timeout: float = 30.0,
    ) -> None:
        self.client = client
        self.collection_name = collection_name
        self.embed_model = embed_model
        self.similarity_top_k = max(1, int(similarity_top_k))
        self.dense_top_k = max(self.similarity_top_k, int(dense_top_k or similarity_top_k * 2))
        self.sparse_top_k = max(self.similarity_top_k, int(sparse_top_k or similarity_top_k * 2))
        self.filters = filters
        self.ranker = ranker.strip().lower()
        self.rrf_k = int(rrf_k)
        self.weights = tuple(float(w) for w in weights)
        self.dense_field = dense_field
        self.sparse_field = sparse_field
        self.text_field = text_field
        self.dense_metric = dense_metric
        self.timeout = float(timeout)

    def retrieve(self, query_str: str) -> list[Any]:
        from pymilvus import AnnSearchRequest, RRFRanker, WeightedRanker

        text = (query_str or "").strip()
        if not text:
            return []
        query_vec = self.embed_model.get_query_embedding(text)
        expr = compile_milvus_filter_expr(self.filters) or None

        dense_req = AnnSearchRequest(
            data=[query_vec],
            anns_field=self.dense_field,
            param={"metric_type": self.dense_metric},
            limit=self.dense_top_k,
            expr=expr,
        )
        bm25_req = AnnSearchRequest(
            data=[text],
            anns_field=self.sparse_field,
            param={"metric_type": "BM25"},
            limit=self.sparse_top_k,
            expr=expr,
        )
        if self.ranker == "weighted":
            w_dense = self.weights[0] if len(self.weights) > 0 else 0.7
            w_sparse = self.weights[1] if len(self.weights) > 1 else 0.3
            ranker_obj = WeightedRanker(w_dense, w_sparse)
        else:
            ranker_obj = RRFRanker(k=self.rrf_k)

        matches = self.client.hybrid_search(
            collection_name=self.collection_name,
            reqs=[dense_req, bm25_req],
            ranker=ranker_obj,
            limit=self.similarity_top_k,
            output_fields=["*"],
            timeout=self.timeout,
        )
        rows = matches[0] if matches else []
        nodes = [_hit_to_node_with_score(hit, text_field=self.text_field) for hit in rows]
        return [item for item in nodes if item.node.text]


def configured_lexical_backend() -> str:
    return os.getenv("LEXICAL_BACKEND", "local").strip().lower() or "local"


def native_bm25_schema_enabled() -> bool:
    """判断是否应为新建 Milvus 集合启用原生 BM25 稀疏字段。"""
    raw = os.getenv("MILVUS_NATIVE_BM25_SCHEMA", "").strip().lower()
    if raw:
        return raw not in {"0", "false", "no", "off"}
    return configured_lexical_backend() in {"milvus_bm25", "milvus_hybrid"}


def prepare_milvus_collection(
    client: Any,
    collection_name: str,
    dim: int,
    *,
    enable_native_bm25: bool | None = None,
    analyzer: str | None = None,
    dense_field: str = DEFAULT_DENSE_FIELD,
    text_field: str = DEFAULT_TEXT_FIELD,
    sparse_field: str = DEFAULT_SPARSE_FIELD,
    metric_type: str = "COSINE",
    k1: float | None = None,
    b: float | None = None,
) -> bool:
    """入库前按配置预建支持 Milvus 2.6 原生 BM25 的混合集合。

    返回 ``True`` 表示本次新建了带原生 BM25 函数的集合；返回 ``False`` 表示未启用
    或目标集合已存在（保持既有集合向后兼容）。
    """
    enabled = native_bm25_schema_enabled() if enable_native_bm25 is None else bool(enable_native_bm25)
    if not enabled or client is None or not collection_name:
        return False
    resolved_analyzer = (analyzer or os.getenv("MILVUS_BM25_ANALYZER", "chinese")).strip() or "chinese"
    resolved_k1 = float(os.getenv("BM25_K1", "1.5")) if k1 is None else float(k1)
    resolved_b = float(os.getenv("BM25_B", "0.75")) if b is None else float(b)
    return ensure_bm25_hybrid_collection(
        client,
        collection_name,
        int(dim),
        analyzer=resolved_analyzer,
        dense_field=dense_field,
        text_field=text_field,
        sparse_field=sparse_field,
        metric_type=metric_type,
        k1=resolved_k1,
        b=resolved_b,
    )


__all__ = [
    "DEFAULT_DENSE_FIELD",
    "DEFAULT_SPARSE_FIELD",
    "DEFAULT_TEXT_FIELD",
    "MilvusBM25Retriever",
    "MilvusHybridRetriever",
    "compile_milvus_filter_expr",
    "configured_lexical_backend",
    "ensure_bm25_hybrid_collection",
    "has_native_bm25_support",
    "native_bm25_schema_enabled",
    "prepare_milvus_collection",
]
