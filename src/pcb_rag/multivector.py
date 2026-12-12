"""Milvus 2.6 原生 Multi-Vector（``Array of Structs`` + ``MAX_SIM``）与零显卡视觉/文本多向量检索。

利用 Milvus 2.6 原生实体级多向量能力（``MAX_SIM_COSINE`` / ``MAX_SIM_IP``），无需本地
PyTorch/ColBERT 显存即可完成 ColBERT / ColPali / ColQwen 风格的迟交互（Late Interaction）检索：

- **零本地 GPU 路线**：通过 ``JinaV4MultiVectorClient`` 调用 ``jina-embeddings-v4`` API
  （``output_type="multi_vector"``），同时支持**文本块**与 **PDF 渲染页图**输出 128 维多向量；
- **云端/开源视觉模型路线**：通过 ``ColVisionApiClient`` 对接云端或自建的 **ColQwen2.5 / ColPali**
  推理服务，不锁定单一供应商；
- **ViDoRAG 选择性页级视觉索引**：``select_visual_pages`` 仅挑选含叠层图、阻抗曲线、原理图或复杂大表的
  PDF 页面渲染建库，避免纯文字页膨胀多向量存储。
"""

from __future__ import annotations

import base64
import math
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from pcb_rag.milvus_hybrid import compile_milvus_filter_expr

__all__ = [
    "ColVisionApiClient",
    "DEFAULT_MV_ARRAY_FIELD",
    "DEFAULT_MV_METRIC",
    "DEFAULT_MV_VEC_FIELD",
    "JinaV4MultiVectorClient",
    "MilvusMultiVectorRetriever",
    "build_multivector_client",
    "ensure_multivector_collection",
    "has_multivector_support",
    "select_visual_pages",
    "upsert_multivector_items",
]

DEFAULT_MV_ARRAY_FIELD = "patches"
DEFAULT_MV_VEC_FIELD = "vec"
DEFAULT_MV_METRIC = "MAX_SIM_COSINE"


def _validate_multivector(matrix: Any, expected_dim: int = 0) -> List[List[float]]:
    if not isinstance(matrix, list) or not matrix:
        raise ValueError("Multi-vector payload must be a non-empty list of vectors")
    out: List[List[float]] = []
    for vec in matrix:
        if not isinstance(vec, list) or not vec:
            raise ValueError("Invalid token/patch vector inside multi-vector payload")
        floats = [float(v) for v in vec]
        if any(not math.isfinite(v) for v in floats):
            raise ValueError("Non-finite float in multi-vector payload")
        if expected_dim and len(floats) != expected_dim:
            raise ValueError(f"Expected multi-vector dim {expected_dim}, got {len(floats)}")
        out.append(floats)
    return out


class JinaV4MultiVectorClient:
    """Jina Embeddings v4 API 多向量客户端（支持文本与 PDF 页面图像，零本地 GPU）。"""

    def __init__(
        self,
        *,
        api_url: str = "https://api.jina.ai/v1/embeddings",
        api_key: str = "",
        model: str = "jina-embeddings-v4",
        dim: int = 128,
        timeout: float = 120.0,
    ) -> None:
        self.api_url = api_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.dim = int(dim)
        self.timeout = float(timeout)

    def _post(self, items: Sequence[dict[str, Any]], *, task: str) -> List[List[List[float]]]:
        import requests
        from pcb_rag.usage import finish_usage, reserve_usage

        ticket = reserve_usage("embedding", [str(it.get("text", "image"))[:500] for it in items], self.model)
        payload: dict[str, Any] = {
            "model": self.model,
            "input": list(items),
            "task": task,
            "output_type": "multi_vector",
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        try:
            resp = requests.post(self.api_url, json=payload, headers=headers, timeout=self.timeout)
            resp.raise_for_status()
            data = resp.json()
        except BaseException:
            finish_usage(ticket, error=True)
            raise
        finish_usage(ticket, data)

        rows = data.get("data")
        if not isinstance(rows, list) or len(rows) != len(items):
            raise ValueError("Invalid Jina v4 multi-vector response")
        ordered = sorted(rows, key=lambda x: int(x.get("index", 0)))
        result: List[List[List[float]]] = []
        for entry in ordered:
            matrix = entry.get("embeddings") or entry.get("multi_vector") or entry.get("embedding")
            result.append(_validate_multivector(matrix, self.dim))
        return result

    def embed_query_multivector(self, query: str) -> List[List[float]]:
        return self._post([{"text": query}], task="retrieval.query")[0]

    def embed_texts_multivector(self, texts: Sequence[str]) -> List[List[List[float]]]:
        if not texts:
            return []
        return self._post([{"text": t} for t in texts], task="retrieval.passage")

    def embed_images_multivector(self, images: Sequence[bytes], *, mime: str = "image/png") -> List[List[List[float]]]:
        if not images:
            return []
        items = [{"image": f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"} for raw in images]
        return self._post(items, task="retrieval.passage")


class ColVisionApiClient:
    """通用 HTTP 多向量推理客户端（对接云端/自建 ColQwen2.5 / ColPali 服务）。"""

    def __init__(
        self,
        *,
        api_url: str,
        api_key: str = "",
        model: str = "colqwen2.5",
        dim: int = 128,
        timeout: float = 120.0,
    ) -> None:
        self.api_url = api_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.dim = int(dim)
        self.timeout = float(timeout)

    def _call(self, inputs: Sequence[Any], *, input_type: str) -> List[List[List[float]]]:
        import requests
        from pcb_rag.usage import finish_usage, reserve_usage

        ticket = reserve_usage("embedding", [f"{input_type}:{i}" for i in range(len(inputs))], self.model)
        payload = {"model": self.model, "input_type": input_type, "inputs": list(inputs)}
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        try:
            resp = requests.post(self.api_url, json=payload, headers=headers, timeout=self.timeout)
            resp.raise_for_status()
            data = resp.json()
        except BaseException:
            finish_usage(ticket, error=True)
            raise
        finish_usage(ticket, data)

        rows = data.get("embeddings") or data.get("data")
        if not isinstance(rows, list) or len(rows) != len(inputs):
            raise ValueError("Invalid ColVision multi-vector response")
        out: List[List[List[float]]] = []
        for item in rows:
            matrix = item.get("embeddings") if isinstance(item, dict) else item
            out.append(_validate_multivector(matrix, self.dim))
        return out

    def embed_query_multivector(self, query: str) -> List[List[float]]:
        return self._call([query], input_type="query")[0]

    def embed_texts_multivector(self, texts: Sequence[str]) -> List[List[List[float]]]:
        return self._call(list(texts), input_type="text") if texts else []

    def embed_images_multivector(self, images: Sequence[bytes], *, mime: str = "image/png") -> List[List[List[float]]]:
        if not images:
            return []
        encoded = [f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}" for raw in images]
        return self._call(encoded, input_type="image")


def build_multivector_client() -> Optional[Any]:
    """按环境变量构造零显卡多向量客户端（``jina_v4`` / ``colvision``）。"""
    provider = os.getenv("MULTIVECTOR_PROVIDER", "jina_v4").strip().lower()
    api_url = os.getenv("MULTIVECTOR_API_URL", "").strip()
    api_key = os.getenv("MULTIVECTOR_API_KEY", "").strip() or os.getenv("EMBED_API_KEY", "").strip()
    model = os.getenv("MULTIVECTOR_MODEL", "").strip()
    dim = int(os.getenv("MULTIVECTOR_DIM", "128"))
    if provider == "colvision":
        if not api_url:
            return None
        return ColVisionApiClient(api_url=api_url, api_key=api_key, model=model or "colqwen2.5", dim=dim)
    url = api_url or "https://api.jina.ai/v1/embeddings"
    if not api_key and not api_url:
        return None
    return JinaV4MultiVectorClient(api_url=url, api_key=api_key, model=model or "jina-embeddings-v4", dim=dim)


def has_multivector_support(
    client: Any,
    collection_name: str,
    *,
    array_field: str = DEFAULT_MV_ARRAY_FIELD,
) -> bool:
    """探测目标 Milvus 集合是否具备实体级多向量 Struct Array 字段。"""
    if client is None or not collection_name:
        return False
    try:
        info = client.describe_collection(collection_name)
    except Exception:
        return False
    if not isinstance(info, dict):
        return False
    for group_key in ("struct_array_fields", "fields"):
        for field in info.get(group_key) or []:
            name = field.get("name") if isinstance(field, dict) else getattr(field, "name", None)
            if name == array_field:
                return True
    return False


def ensure_multivector_collection(
    client: Any,
    collection_name: str,
    dim: int = 128,
    *,
    max_patches: int = 1024,
    array_field: str = DEFAULT_MV_ARRAY_FIELD,
    vec_field: str = DEFAULT_MV_VEC_FIELD,
    metric_type: str = DEFAULT_MV_METRIC,
) -> bool:
    """创建 Milvus 2.6 实体级多向量集合（``Array of Structs`` + ``MAX_SIM``）。"""
    if client.has_collection(collection_name=collection_name):
        return False

    from pymilvus import DataType

    schema = client.create_schema(auto_id=False, enable_dynamic_field=True)
    schema.add_field(field_name="id", datatype=DataType.VARCHAR, is_primary=True, max_length=128)
    schema.add_field(field_name="text", datatype=DataType.VARCHAR, max_length=65535)
    schema.add_field(field_name="source_path", datatype=DataType.VARCHAR, max_length=1024)
    schema.add_field(field_name="doc_node_id", datatype=DataType.VARCHAR, max_length=128)
    schema.add_field(field_name="page_label", datatype=DataType.VARCHAR, max_length=32)
    schema.add_field(field_name="modality", datatype=DataType.VARCHAR, max_length=32)
    schema.add_field(field_name="revision", datatype=DataType.VARCHAR, max_length=64)

    struct_factory = getattr(client, "create_struct_field_schema", None)
    if callable(struct_factory):
        struct_schema = struct_factory()
        struct_schema.add_field(field_name=vec_field, datatype=DataType.FLOAT_VECTOR, dim=int(dim))
        schema.add_field(
            field_name=array_field,
            datatype=DataType.ARRAY,
            element_type=DataType.STRUCT,
            struct_schema=struct_schema,
            max_capacity=int(max_patches),
        )
    else:
        raise RuntimeError("Milvus 2.6 multi-vector requires pymilvus>=2.6 with create_struct_field_schema")

    index_params = client.prepare_index_params()
    index_params.add_index(
        field_name=f"{array_field}[{vec_field}]",
        index_name=f"{array_field}_maxsim_idx",
        index_type="HNSW",
        metric_type=metric_type,
        params={"M": 16, "efConstruction": 200},
    )
    client.create_collection(
        collection_name=collection_name,
        schema=schema,
        index_params=index_params,
        consistency_level="Strong",
    )
    return True


def upsert_multivector_items(
    client: Any,
    collection_name: str,
    items: Sequence[Dict[str, Any]],
    vectors_per_item: Sequence[Sequence[Sequence[float]]],
    *,
    array_field: str = DEFAULT_MV_ARRAY_FIELD,
    vec_field: str = DEFAULT_MV_VEC_FIELD,
) -> int:
    """将实体元数据与多向量列表批量写入 Milvus 2.6 Struct Array 集合。"""
    if len(items) != len(vectors_per_item):
        raise ValueError("items and vectors_per_item length mismatch")
    rows: list[dict[str, Any]] = []
    for item, matrix in zip(items, vectors_per_item):
        row = {
            "id": str(item["id"]),
            "text": str(item.get("text") or "")[:60000],
            "source_path": str(item.get("source_path") or "")[:1000],
            "doc_node_id": str(item.get("doc_node_id") or "")[:120],
            "page_label": str(item.get("page_label") or item.get("page") or "")[:30],
            "modality": str(item.get("modality") or "visual_page")[:30],
            "revision": str(item.get("revision") or "")[:60],
            array_field: [{vec_field: [float(v) for v in vec]} for vec in matrix],
        }
        for acl_key in ("tenant_id", "visibility", "owner_id", "acl_groups", "image_path", "section", "chunk_id"):
            if acl_key in item:
                row[acl_key] = item[acl_key]
        rows.append(row)
    if not rows:
        return 0
    for start in range(0, len(rows), 32):
        client.upsert(collection_name=collection_name, data=rows[start : start + 32])
    return len(rows)


def select_visual_pages(
    pdf_path: str | Path,
    *,
    max_pages: int = 20,
    dpi: int = 150,
    page_extractor: Optional[Callable[[str], Sequence[dict[str, Any]]]] = None,
) -> List[Dict[str, Any]]:
    """ViDoRAG 选择性视觉页筛选：仅提取含图/曲线/复杂表格的 PDF 页面渲染为 PNG。"""
    from pcb_rag.pdf_parser import _extract_pymupdf_pages

    pages = list(
        page_extractor(str(pdf_path))
        if page_extractor is not None
        else _extract_pymupdf_pages(str(pdf_path), render_dpi=dpi)
    )
    selected: List[Dict[str, Any]] = []
    for item in pages:
        if len(selected) >= max_pages:
            break
        triage = item["triage"]
        if triage.route != "complex_layout":
            continue
        renderer = item.get("render_png")
        png = renderer() if callable(renderer) else item.get("png_bytes")
        if not png:
            continue
        selected.append(
            {
                "page": item["page"],
                "text": str(item.get("text") or ""),
                "png_bytes": png,
                "reasons": list(triage.reasons),
                "source_path": str(pdf_path),
            }
        )
    return selected


class MilvusMultiVectorRetriever:
    """Milvus 2.6 原生 ``MAX_SIM`` 迟交互多向量检索器（支持 ACL/元数据过滤下推）。"""

    def __init__(
        self,
        client: Any,
        collection_name: str,
        embed_client: Any,
        *,
        similarity_top_k: int = 8,
        filters: Any = None,
        array_field: str = DEFAULT_MV_ARRAY_FIELD,
        vec_field: str = DEFAULT_MV_VEC_FIELD,
        metric_type: str = DEFAULT_MV_METRIC,
        timeout: float = 30.0,
    ) -> None:
        self.client = client
        self.collection_name = collection_name
        self.embed_client = embed_client
        self.similarity_top_k = max(1, int(similarity_top_k))
        self.filters = filters
        self.array_field = array_field
        self.vec_field = vec_field
        self.metric_type = metric_type
        self.timeout = float(timeout)

    def retrieve(self, query_str: str) -> List[Any]:
        from llama_index.core.schema import NodeWithScore, TextNode

        text = (query_str or "").strip()
        if not text:
            return []
        query_vectors = self.embed_client.embed_query_multivector(text)
        query_data: Any = [query_vectors]
        try:
            from pymilvus import EmbeddingList

            emb_list = EmbeddingList()
            for vec in query_vectors:
                emb_list.add(vec)
            query_data = [emb_list]
        except Exception:
            query_data = [query_vectors]

        expr = compile_milvus_filter_expr(self.filters)
        kwargs: dict[str, Any] = {
            "collection_name": self.collection_name,
            "data": query_data,
            "anns_field": f"{self.array_field}[{self.vec_field}]",
            "search_params": {"metric_type": self.metric_type},
            "limit": self.similarity_top_k,
            "output_fields": [
                "id",
                "text",
                "source_path",
                "doc_node_id",
                "page_label",
                "modality",
                "revision",
                "section",
                "image_path",
                "chunk_id",
                "tenant_id",
                "visibility",
                "owner_id",
                "acl_groups",
            ],
            "timeout": self.timeout,
        }
        if expr:
            kwargs["filter"] = expr
        matches = self.client.search(**kwargs)
        rows = matches[0] if matches else []
        out: List[Any] = []
        for hit in rows:
            entity = hit.get("entity") if isinstance(hit.get("entity"), dict) else hit
            node_id = str(entity.get("chunk_id") or hit.get("id") or entity.get("id") or "")
            body = str(entity.get("text") or "").strip()
            if not body and entity.get("source_path"):
                body = f"[视觉页面] {Path(str(entity['source_path'])).name} 第 {entity.get('page_label', '?')} 页"
            meta = {
                k: v
                for k, v in entity.items()
                if k not in {self.array_field, "text"}
            }
            meta.setdefault("retrieval_route", "multivector_maxsim")
            node = TextNode(id_=node_id or None, text=body, metadata=meta)
            score = float(hit.get("distance", hit.get("score", 0.0)) or 0.0)
            out.append(NodeWithScore(node=node, score=score))
        return out
