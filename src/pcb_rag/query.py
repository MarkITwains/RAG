import os

# 先加载仓库根目录的 .env：直接 `python -m pcb_rag.query` 时也能读到配置
# （必须早于下方任何环境变量读取）
from pcb_rag.config import env_bool
from pcb_rag.usage import model_complete
from pcb_rag.env_loader import load_project_env

load_project_env()

# 设置 HuggingFace 镜像端点（国内加速）- 必须在任何 HF 相关 import 之前
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import asyncio
import json
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

import warnings
import re
import site
import sys
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import dataclass, field
from math import log
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

def _bootstrap_local_venv() -> None:
    """允许模块运行时也能找到本项目 `.venv` 里的依赖（兼容 Windows / POSIX）。"""

    repo_dir = Path(__file__).resolve().parents[2]
    venv_dir = repo_dir / ".venv"

    # 无论能否找到 .venv，都把 src 目录加入 sys.path，保证可直接运行脚本
    src_dir = repo_dir / "src"
    if src_dir.is_dir() and str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    # 坏链接或无权访问时 is_dir() 会抛 OSError（Windows 上 .venv 指向另一个
    # 平台的路径时，stat 返回 WinError 1920）。这里只需要判断"能否用本地
    # venv"，取不到就当作没有 —— 不应让整个模块导入失败。
    try:
        if not venv_dir.is_dir():
            return
    except OSError:
        return

    version = f"python{sys.version_info.major}.{sys.version_info.minor}"
    candidates = [
        venv_dir / "Lib" / "site-packages",            # Windows
        venv_dir / "lib" / version / "site-packages",  # POSIX
    ]

    lib_dir = venv_dir / "lib"
    if lib_dir.is_dir():
        try:
            for name in sorted(os.listdir(lib_dir), reverse=True):
                if name.startswith("python"):
                    candidates.append(lib_dir / name / "site-packages")
        except OSError:
            pass

    for sp in candidates:
        sp_str = str(sp)
        if sp.is_dir() and sp_str not in sys.path:
            sys.path.insert(0, sp_str)
            site.addsitedir(sp_str)
            return


_bootstrap_local_venv()


def _sanitize_proxy_env_for_httpx() -> None:
    """修正服务器环境中不被 httpx 识别的代理 scheme。

    常见情况：某些环境会设置 ALL_PROXY=socks://127.0.0.1:10808/
    但 httpx 期望 socks5:// 或 socks5h://，否则会在 import 时直接 ValueError。

    这里做最小改动：
    - socks:// -> socks5://
    - 追加 NO_PROXY，避免本地服务（Ollama/Milvus）走代理
    """

    proxy_keys = [
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ]

    for key in proxy_keys:
        val = os.environ.get(key)
        if not val:
            continue
        v = val.strip()
        if v.lower().startswith("socks://"):
            os.environ[key] = "socks5://" + v[len("socks://") :]

    # 避免本地服务走代理（即使设置了代理，也应直连 localhost/127.0.0.1）
    no_proxy_key = "NO_PROXY" if "NO_PROXY" in os.environ else "no_proxy" if "no_proxy" in os.environ else "NO_PROXY"
    existing = os.environ.get(no_proxy_key, "")
    entries = [e.strip() for e in existing.split(",") if e.strip()]
    for host in ("127.0.0.1", "localhost"):
        if host not in entries:
            entries.append(host)
    os.environ[no_proxy_key] = ",".join(entries)


_sanitize_proxy_env_for_httpx()

# Suppress known tokenizer warnings from some reranker implementations
warnings.filterwarnings(
    "ignore",
    message=r"You're using a Qwen2TokenizerFast tokenizer\..*",
    category=UserWarning,
)
warnings.filterwarnings(
    "ignore",
    message=r"`max_length` is ignored when `padding`=`True` and there is no truncation strategy\..*",
    category=UserWarning,
)

from llama_index.core import Settings, StorageContext, VectorStoreIndex
from llama_index.vector_stores.milvus import MilvusVectorStore
from llama_index.core.base.base_retriever import BaseRetriever
from llama_index.core.schema import MetadataMode, NodeWithScore, QueryBundle, TextNode
from llama_index.core.bridge.pydantic import Field, PrivateAttr
from llama_index.core.postprocessor.types import BaseNodePostprocessor
from llama_index.core.vector_stores.types import (
    FilterCondition,
    FilterOperator,
    MetadataFilter,
    MetadataFilters,
)

# 统一模型客户端工厂：LLM / Embedding / Rerank 均支持 local（Ollama/HF）与 api 双后端
from pcb_rag import fusion
from pcb_rag.api_clients import (
    EMBED_BACKEND,
    LLM_BACKEND,
    OLLAMA_BASE as OLLAMA_BASE,
    OLLAMA_EMBED_MODEL,
    OLLAMA_LLM_MODEL as OLLAMA_LLM_MODEL,
    RERANK_API_MODEL,
    RERANK_API_URL,
    build_api_reranker,
    build_embed_model,
    build_llm,
    describe_backends as describe_backends,
    get_embedding_dim,
)

# P2：上下文压缩与去重（纯标准库，不消耗 LLM）
from pcb_rag.compression import (
    COMPRESSION_ENABLED,
    compress_pipeline,
    describe_compression as describe_compression,
)

# P1-2：GraphRAG（实体关系图检索）
from pcb_rag.graph_rag import (
    GRAPH_HOP,
    GRAPH_RAG_ENABLED,
    GRAPH_TOP_K,
    GRAPH_WEIGHT,
    GraphRetriever,
    KnowledgeGraph,
    describe_graph as describe_graph,
    expand_nodes_with_graph,
    fuse_with_graph,
)

# P2：可观测性（tracing / 指标 / 事件）
from pcb_rag.observability import (
    counter,
    describe_observability as describe_observability,
    record_event,
    span,
)

# P2：访问控制（多租户 / 角色 / 组）
from pcb_rag.security import (
    ACL_ENABLED,
    ACL_GROUPS_FIELD,
    ACL_OWNER_FIELD,
    ACL_TENANT_FIELD,
    ACL_VISIBILITY_FIELD,
    build_acl_filters,
    current_principal,
    describe_acl as describe_acl,
    filter_nodes,
    merge_filters,
    resolve_principal as resolve_principal,
)

try:
    import nest_asyncio

    nest_asyncio.apply()
except Exception:
    pass

MILVUS_URI = os.getenv("MILVUS_URI", "http://127.0.0.1:19530")
COLLECTION = os.getenv("COLLECTION", "pcb_kb")

HF_ENDPOINT = os.getenv("HF_ENDPOINT", "https://hf-mirror.com") 
# Huggingface国内代理

DEFAULT_NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "8192"))       # LLM 上下文窗口
EMBED_NUM_CTX   = int(os.getenv("EMBED_NUM_CTX",   "2048"))       # Embedding 上下文窗口
DEFAULT_TIMEOUT = float(os.getenv("OLLAMA_TIMEOUT", "300"))

LEXICAL_CACHE_PATH = os.getenv("LEXICAL_CACHE_PATH", "./data/lexical_corpus.jsonl")
LEXICAL_EXPORT_BATCH = int(os.getenv("LEXICAL_EXPORT_BATCH", "2000"))
LEXICAL_EXPORT_LIMIT = int(os.getenv("LEXICAL_EXPORT_LIMIT", "-1"))
LEXICAL_ENABLED = env_bool("LEXICAL_ENABLED", True)
LEXICAL_MAX_BYTES = int(os.getenv("LEXICAL_MAX_BYTES", "8000"))

# 层次化 Chunk 检索参数（group + expand 策略）
CHUNK_EXPAND_ENABLED = env_bool("CHUNK_EXPAND_ENABLED", True)
CHUNK_EXPAND_NEIGHBORS = int(os.getenv("CHUNK_EXPAND_NEIGHBORS", "1"))  # 扩展的邻居数量（前后各N个）
CHUNK_EXPAND_PARENT = env_bool("CHUNK_EXPAND_PARENT", True)  # 是否扩展父chunk（默认启用）
CHUNK_GROUP_BY_DOC = env_bool("CHUNK_GROUP_BY_DOC", True)  # 按文档分组

# Milvus 中，LlamaIndex 会把 Node 的 metadata 展平为“动态字段”（不是一个名为 `metadata` 的 JSON 列）。
# 为了让本地 BM25/评测能够使用到这些元信息，这里显式列出我们关心的字段并在导出时打包为 dict。
LEXICAL_METADATA_KEYS: list[str] = [
    "source_type",
    "source_path",
    # 章节与文体：BM25 路此前完全没有这两类字段，导致命中的 chunk 无法
    # 按章节分组、引用只能退化到文件名。向量路有、词法路没有，同一个
    # chunk 经不同路召回后元数据不一致，融合时排序与展示都会失真。
    "doc_type",
    "parent_title",
    "chunk_section",
    "section",
    "vendor",
    "eda",
    "layer_count",
    "copper_oz",
    "effective_date",
    # 父块与邻接块锚点：供 sources.expand_sources 对 BM25 命中做父块与上下文扩展
    "parent_id",
    "prev_id",
    "next_id",
    "chunk_index",
]

# 权限与版本字段：词法路必须带上。缺了权限字段，node_allowed 会把块当成
# 「没有标注的旧数据」放行（开 ACL 时越权，ACL_STRICT_LEGACY=1 时整路变空）；
# 缺了 revision / node_level / doc_node_id，_allowed 既剔不掉父块，也认不出
# 未发布或已下线的版本。字段名跟随 security 模块的可配置名。
LEXICAL_REQUIRED_KEYS: list[str] = list(
    dict.fromkeys(
        [
            ACL_TENANT_FIELD,
            ACL_VISIBILITY_FIELD,
            ACL_OWNER_FIELD,
            ACL_GROUPS_FIELD,
            "revision",
            "node_level",
            "doc_node_id",
        ]
    )
)
# 词法缓存格式版本。旧缓存没有上面的字段，靠旁路文件 <cache>.schema.json 识别。
LEXICAL_CACHE_SCHEMA = 2

# Rerank: 先高召回，再用 cross-encoder 精排，减少“看起来相关但其实不对”的段落
RERANK_ENABLED = env_bool("RERANK_ENABLED", True)
RERANK_MODEL = os.getenv("RERANK_MODEL", "Qwen/Qwen3-Reranker-4B")
RERANK_TOP_N = int(os.getenv("RERANK_TOP_N", "10"))  # 精排返回条数；API 输入另受候选上限约束
# rerank 后端：
# - api: HTTP rerank 接口（Jina / 硅基流动 / DashScope 等，推荐，无需本地显存）
# - sbert: SentenceTransformerRerank (cross-encoder)
# - hf: 直接用 HuggingFace Transformers 加载 rerank 模型
# - qwen3reranker: Qwen3-Reranker 专用（生成式 reranker，使用 yes/no 分类 logits）
# - none: 关闭精排
RERANK_BACKEND = os.getenv("RERANK_BACKEND", "qwen3reranker").strip().lower()

# HF rerank 相关（RERANK_BACKEND=hf 时生效）
HF_RERANK_MODEL = os.getenv("HF_RERANK_MODEL", "Qwen/Qwen3-Reranker-4B").strip()
HF_RERANK_MAX_LENGTH = int(os.getenv("HF_RERANK_MAX_LENGTH", "1024"))
HF_RERANK_BATCH_SIZE = int(os.getenv("HF_RERANK_BATCH_SIZE", "16"))
HF_RERANK_DEVICE = os.getenv("HF_RERANK_DEVICE", "auto").strip().lower()  # auto|cuda|cpu
HF_RERANK_DTYPE = os.getenv("HF_RERANK_DTYPE", "auto").strip().lower()  # auto|fp16|bf16|fp32

# 控制 HuggingFace 下载进度条刷新频率（秒）
HF_DOWNLOAD_MIN_INTERVAL = float(os.getenv("HF_DOWNLOAD_MIN_INTERVAL", "1"))
# 对大模型（如 Qwen3-Reranker）是否先 snapshot 预下载（进度可控、可续传）
HF_PREFETCH_SNAPSHOT = env_bool("HF_PREFETCH_SNAPSHOT", True)

# Qwen3 reranker（Qwen/Qwen3-Reranker-*）参数
QWEN3_RERANK_INSTRUCTION = os.getenv(
    "QWEN3_RERANK_INSTRUCTION",
    "Given a search query, retrieve relevant candidates that answer the query.",
).strip()
# Qwen3-Reranker 模型最大上下文长度（官方支持 32k，这里默认用 HF_RERANK_MAX_LENGTH 可单独覆盖）
QWEN3_MAX_LENGTH = int(os.getenv("QWEN3_MAX_LENGTH", str(HF_RERANK_MAX_LENGTH)))
QWEN3_ATTN_IMPL = os.getenv("QWEN3_ATTN_IMPL", "").strip()  # e.g. flash_attention_2

# Reranker GPU 指定（多卡时避免与 Ollama/Embedding 争夺 GPU 0）
# auto = 多卡时自动选 GPU 1，单卡用 GPU 0；也可指定 0/1/cpu
RERANK_GPU_ID = os.getenv("RERANK_GPU_ID", "auto").strip().lower()

# 召回条数（rerank 之前）；候选越多 reranker 越不容易漏掉正确答案
RECALL_TOP_K = int(os.getenv("RECALL_TOP_K", "200"))

# 查询扩展：PCB专业术语同义词和缩写（按优先级排序，越靠前权重越高）
QUERY_EXPANSION_DICT = {
    # 核心术语
    "pcb": ["印制板", "印制电路板", "线路板", "printed circuit board"],
    "印制板": ["PCB", "印制电路板", "线路板"],
    "fpc": ["柔性电路板", "挠性板", "flexible printed circuit"],
    "hdi": ["高密度互连", "high density interconnect"],

    # 工艺相关
    "测试": ["试验", "检验", "检测", "test", "测量"],
    "试验": ["测试", "检验", "检测", "测量"],
    "检测": ["测试", "试验", "检验"],
    "阻燃": ["防火", "耐燃", "抗燃", "flame retardant", "阻燃型"],
    "镀金": ["沉金", "ENIG", "化金"],
    "喷锡": ["HASL", "热风整平"],
    "沉银": ["immersion silver"],
    "osp": ["有机保焊膜", "有机涂覆"],
    "蚀刻": ["etching", "腐蚀", "化学蚀刻"],
    "电镀": ["plating", "镀覆", "镀层"],

    # 材料相关
    "覆铜板": ["CCL", "copper clad laminate", "基材", "铜板"],
    "层压板": ["laminate", "叠层板"],
    "介质": ["dielectric", "绝缘", "介电"],
    "半固化片": ["prepreg", "PP", "粘结片"],
    "铜箔": ["copper foil", "铜皮"],
    "聚酰亚胺": ["PI", "polyimide", "亚胺薄膜"],
    "绝缘": ["insulation", "介质", "绝缘材料"],

    # 结构相关
    "焊盘": ["pad", "land", "盘"],
    "孔环": ["annular ring", "环宽"],
    "过孔": ["via", "导通孔", "通孔"],
    "盲孔": ["blind via", "盲埋孔"],
    "埋孔": ["buried via"],
    "导线": ["trace", "走线", "线路", "导体"],
    "线宽": ["trace width", "走线宽度"],

    # 电气相关
    "阻抗": ["impedance", "特性阻抗"],
    "差分": ["differential", "diff", "差分对"],
    "单端": ["single ended", "single-ended"],
    "带状线": ["stripline"],
    "微带线": ["microstrip"],
    "电阻": ["resistance", "阻值"],
    "击穿": ["breakdown", "击穿电压"],
    "耐压": ["withstand voltage", "电压测试"],

    # 测试测量相关
    "温度": ["temperature", "热", "高温", "低温"],
    "湿度": ["humidity", "潮湿", "湿热"],
    "尺寸": ["dimension", "规格", "size"],
    "厚度": ["thickness", "板厚"],
    "剥离": ["peel", "剥离强度"],
    "翘曲": ["warpage", "弯曲", "变形"],
    
    # 标准格式相关
    "语句": ["statement", "指令", "命令"],
    "属性": ["attribute", "参数", "property"],
    "格式": ["format", "规格", "file format"],
    "定义": ["definition", "规定", "描述"],
    "要求": ["requirement", "规范", "标准"],
    "程序": ["procedure", "步骤", "流程", "方法"],
    
    # 标准相关
    "国标": ["GB", "GB/T", "国家标准"],
    "行标": ["行业标准", "SJ", "SJ/T"],
    "标志": ["mark", "标记", "标识", "marking"],
    "颜色": ["color", "色标"],
}
QUERY_EXPANSION_ENABLED = env_bool("QUERY_EXPANSION_ENABLED", True)
QUERY_EXPANSION_MAX_TERMS = int(os.getenv("QUERY_EXPANSION_MAX_TERMS", "6"))  # 最大扩展词数（增加覆盖面）

# =============================================================================
# Fusion + 多扩展查询 + Rerank 检索配置
# =============================================================================
# Fusion 融合算法：本实现**只有**加权 RRF（见 _weighted_rrf_fuse_three_routes，
# score(d) = Σ w_route / (k + rank)）。
#
# FUSION_MODE 仅为历史兼容与启动信息保留：设成 DIST_BASED_SCORE / RELATIVE_SCORE
# 等取值**不会**改变任何融合行为。历史上三份文档把 FUSION_MODE=DIST_BASED_SCORE
# 写成 v1.3 的核心变更，而代码里它只用来挑一个打印字符串 —— 典型文档与实现脱节，
# 现已在此处和文档中一并纠正。
FUSION_MODE = os.getenv("FUSION_MODE", "RECIPROCAL_RANK").strip().upper()
FUSION_MODE_EFFECTIVE = "RECIPROCAL_RANK"
FUSION_MODE_UNSUPPORTED = FUSION_MODE != FUSION_MODE_EFFECTIVE
# 权重：[向量检索权重, BM25权重]，平衡语义和精确匹配
FUSION_WEIGHTS = [float(x) for x in os.getenv("FUSION_WEIGHTS", "0.45,0.55").split(",")]
# 查询改写/扩展数量：多扩展查询核心参数，默认 4（平衡速度和召回覆盖）
FUSION_NUM_QUERIES = int(os.getenv("FUSION_NUM_QUERIES", "4"))
# 多扩展查询启用开关（默认启用，增加召回多样性）
MULTI_EXPAND_ENABLED = env_bool("MULTI_EXPAND_ENABLED", True)
# LLM 查询改写启用开关（使用 LLM 生成高质量查询变体）
LLM_QUERY_REWRITE_ENABLED = env_bool("LLM_QUERY_REWRITE_ENABLED", False)

# =============================================================================
# MultiPath Retriever + Late Interaction 配置 (Phase 3.1)
# =============================================================================
# 是否启用多路召回 + Late Interaction 模式（默认关闭，使用 Fusion+Expand+Rerank）
MULTIPATH_ENABLED = env_bool("MULTIPATH_ENABLED", False)
# ColBERT 风格 Late Interaction reranker（注意：不适用于生成式模型如 Qwen3-Reranker）
COLBERT_RERANK_ENABLED = env_bool("COLBERT_RERANK_ENABLED", False)
# 注意：ColBERT 需要真正的 late-interaction 模型（如 jinaai/jina-colbert-v2、colbert-ir/colbertv2.0）；
# cross-encoder 类模型（bge-reranker 等）输出单个相关性分数而非 token 级向量，不适用于本实现，
# 这类需求请改用 RERANK_BACKEND=api 或 hf。
COLBERT_MODEL = os.getenv("COLBERT_MODEL", "").strip()
COLBERT_MAX_LENGTH = int(os.getenv("COLBERT_MAX_LENGTH", "512"))
COLBERT_BATCH_SIZE = int(os.getenv("COLBERT_BATCH_SIZE", "16"))
# 多路召回参数
MULTIPATH_DENSE_TOP_K = int(os.getenv("MULTIPATH_DENSE_TOP_K", "100"))  # 向量召回数量
MULTIPATH_SPARSE_TOP_K = int(os.getenv("MULTIPATH_SPARSE_TOP_K", "100"))  # BM25召回数量
MULTIPATH_RERANK_CANDIDATES = int(os.getenv("MULTIPATH_RERANK_CANDIDATES", "50"))  # 送入 rerank 的候选数
MULTIPATH_RRF_K = int(os.getenv("MULTIPATH_RRF_K", "60"))  # RRF 融合参数 k

# =============================================================================
# HyDE + Query2Doc 查询增强配置 (Phase 3.3)
# =============================================================================
# 是否启用 HyDE (Hypothetical Document Embedding) 查询增强
HYDE_ENABLED = env_bool("HYDE_ENABLED", True)  # 默认启用
# HyDE 假设文档最大长度（字符数）
HYDE_MAX_LENGTH = int(os.getenv("HYDE_MAX_LENGTH", "300"))
# HyDE 路降权系数（用于三路 RRF 融合：原始向量=1.0，HyDE向量=HYDE_ROUTE_WEIGHT）
# 提升 HyDE 路权重，因为 HyDE 生成的假设文档能显著提升语义匹配
HYDE_ROUTE_WEIGHT = float(os.getenv("HYDE_ROUTE_WEIGHT", "0.85"))
# 三路 RRF 融合参数（k 越小越倾向 top 排名，k=40 对 PCB 领域更佳）
FUSION_RRF_K = int(os.getenv("FUSION_RRF_K", "40"))

# 融合策略：配额保底 + RRF 补齐
#
# 纯加权 RRF 假设各路 rank 都部分有效。某一路系统性失效时，它的高位结果仍会
# 拿到 w/(k+rank)，把另一路的真实信号挤出榜单（实测 BM25 单路 0.4891 > 融合 0.4811）。
# 配额制先给每路分配保底名额（轮转取数），剩余再按 RRF 分补齐 —— 与 LightRAG
# hybrid 模式 round-robin 的"名额隔离"同构，同时保留分数区分度。
FUSION_QUOTA_ENABLED = env_bool("FUSION_QUOTA_ENABLED", True)
# 每路保底条数（未显式配置 FUSION_QUOTAS 时生效）
FUSION_MIN_PER_ROUTE = int(os.getenv("FUSION_MIN_PER_ROUTE", "1"))
# 显式配额，逗号分隔；留空则按 FUSION_MIN_PER_ROUTE 均分。
# 推荐按路名写：vector=3,bm25=2,graph=1；旧的位置式 3,2,1 按 向量/HyDE/BM25(/Step-back) 解释
FUSION_QUOTAS_RAW = os.getenv("FUSION_QUOTAS", "").strip()


def _parse_fusion_quotas(route_names: Sequence[str]) -> Optional[list[int]]:
    """按路名取 FUSION_QUOTAS 配额；未配置时返回 None（改用均分配额）。

    早先按位置绑定、只校验「个数等于路数」：三路时既可能是 向量/HyDE/BM25，
    也可能是 向量/BM25/Step-back，个数对得上配额却给错了路。现在按路名绑定。
    """
    return fusion.quotas_for_routes(
        route_names, fusion.parse_route_quotas(FUSION_QUOTAS_RAW), FUSION_MIN_PER_ROUTE
    )

# HyDE few-shot 开关
HYDE_FEWSHOT_ENABLED = env_bool("HYDE_FEWSHOT_ENABLED", True)
# 是否启用 Query2Doc 查询增强
QUERY2DOC_ENABLED = env_bool("QUERY2DOC_ENABLED", False)  # 默认关闭（按当前策略禁用）
# Query2Doc 关键信息点最大数量
QUERY2DOC_MAX_POINTS = int(os.getenv("QUERY2DOC_MAX_POINTS", "5"))
# 短查询阈值（低于此长度才使用 HyDE/Query2Doc）
# 设置较高值使大多数查询都能受益于 HyDE 增强
SHORT_QUERY_THRESHOLD = int(os.getenv("SHORT_QUERY_THRESHOLD", "120"))
# 超过长度阈值、但词数不超过这个值的查询仍算短查询（与原实现的 `< 4` 一致）
SHORT_QUERY_MAX_WORDS = 3
# 查询增强是否对所有查询生效（默认开启；关闭后仅短查询启用）
QUERY_ENHANCE_ALL = env_bool("QUERY_ENHANCE_ALL", True)


def _gpu_free_mib() -> dict[int, int]:
    """返回各 GPU 空闲显存 (MiB)。失败时返回空 dict。"""
    try:
        import torch
        free: dict[int, int] = {}
        for i in range(torch.cuda.device_count()):
            f, _ = torch.cuda.mem_get_info(i)
            free[i] = int(f / (1024 * 1024))
        return free
    except Exception:
        return {}


def _try_build_reranker():
    if not RERANK_ENABLED or RERANK_BACKEND in {"none", "off", "disabled"}:
        return None
    from pcb_rag.api_clients import assert_api_only

    assert_api_only()

    # ── API 精排（Jina / 硅基流动 / DashScope 等，无需本地显存）─────────────
    if RERANK_BACKEND == "api":
        try:
            reranker = build_api_reranker(top_n=RERANK_TOP_N)
            print(
                f"[RERANK] API 精排就绪: url={RERANK_API_URL}, "
                f"model={RERANK_API_MODEL or '(service default)'}, top_n={RERANK_TOP_N}, "
                f"wire={type(reranker).__name__}"
            )
            return reranker
        except Exception as e:
            print(f"[RERANK] API 精排初始化失败: {e}")
            raise RuntimeError("Required API reranker failed to initialize; refusing silent fallback") from e

    if RERANK_BACKEND in {"hf", "qwen3reranker"} or "qwen3-reranker" in HF_RERANK_MODEL.lower():
        model_id = HF_RERANK_MODEL
        # Qwen3-Reranker 是生成式 CausalLM 模型，使用 yes/no logits 评分；需走专用 reranker 逻辑
        if RERANK_BACKEND == "qwen3reranker" or "qwen3-reranker" in model_id.lower():
            # 预检 GPU 显存
            free = _gpu_free_mib()
            if free:
                best_gpu = max(free, key=free.get)  # type: ignore[arg-type]
                best_free = free[best_gpu]
                print("[RERANK] GPU 显存: " + ", ".join(f"GPU{k}={v}MiB free" for k, v in sorted(free.items())))
                if best_free < 4000:  # <4GB 连 4B 模型都放不下
                    print(f"[RERANK] ⚠️ 所有 GPU 均无足够显存 (最大空闲 {best_free}MiB < 4000MiB)")
                    print("[RERANK] 提示: 运行 `ollama ps` 检查，`ollama stop <model>` 释放显存")
                    return None
            try:
                return Qwen3Reranker(
                    top_n=RERANK_TOP_N,
                    model=model_id,
                    max_length=QWEN3_MAX_LENGTH,
                    instruction=QWEN3_RERANK_INSTRUCTION,
                    attn_implementation=QWEN3_ATTN_IMPL or None,
                )
            except Exception as e:
                import traceback
                print(f"[RERANK] Error loading Qwen3Reranker: {e}")
                traceback.print_exc()
                # 显示 GPU 状态帮助诊断 OOM
                free_after = _gpu_free_mib()
                if free_after:
                    print("[RERANK] 当前 GPU 显存: " + ", ".join(f"GPU{k}={v}MiB" for k, v in sorted(free_after.items())))
                    print("[RERANK] 提示: 运行 `ollama stop <model>` 释放显存后重试")
                return None

    if RERANK_BACKEND == "hf":
        try:
            return TransformersRerank(
                top_n=RERANK_TOP_N,
                model=HF_RERANK_MODEL,
                max_length=HF_RERANK_MAX_LENGTH,
                batch_size=HF_RERANK_BATCH_SIZE,
                device=HF_RERANK_DEVICE,
                dtype=HF_RERANK_DTYPE,
            )
        except Exception:
            return None

    # 默认：SentenceTransformer cross-encoder rerank
    try:
        from llama_index.core.postprocessor import SentenceTransformerRerank

        return SentenceTransformerRerank(top_n=RERANK_TOP_N, model=RERANK_MODEL)
    except Exception:
        return None


class TransformersRerank(BaseNodePostprocessor):
    model: str = Field(description="HuggingFace model id")
    top_n: int = Field(description="Number of nodes to return sorted by score.")
    max_length: int = Field(default=512, description="Tokenizer max_length")
    batch_size: int = Field(default=16, description="Batch size for rerank scoring")
    device: str = Field(default="auto", description="auto|cuda|cpu")
    dtype: str = Field(default="auto", description="auto|fp16|bf16|fp32")
    trust_remote_code: bool = Field(default=True, description="Whether to trust remote code.")

    _tokenizer: Any = PrivateAttr()
    _model: Any = PrivateAttr()
    _torch_device: Any = PrivateAttr()

    def __init__(
        self,
        top_n: int,
        model: str,
        max_length: int = 512,
        batch_size: int = 16,
        device: str = "auto",
        dtype: str = "auto",
        trust_remote_code: bool = True,
    ):
        super().__init__(
            top_n=top_n,
            model=model,
            max_length=max_length,
            batch_size=batch_size,
            device=device,
            dtype=dtype,
            trust_remote_code=trust_remote_code,
        )

        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except Exception as e:
            raise ImportError(
                "Cannot import transformers/torch for HF rerank. "
                "Please `pip install transformers torch accelerate`"
            ) from e

        # pick device
        if device == "cuda":
            torch_device = torch.device("cuda")
        elif device == "cpu":
            torch_device = torch.device("cpu")
        else:
            torch_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # pick dtype
        if torch_device.type == "cuda":
            if dtype == "bf16":
                torch_dtype = torch.bfloat16
            elif dtype in {"fp32", "float32"}:
                torch_dtype = torch.float32
            else:
                torch_dtype = torch.float16
        else:
            torch_dtype = torch.float32

        self._torch_device = torch_device
        self._tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=trust_remote_code)

        # NOTE: 对于某些 reranker/VL reranker，可能需要 trust_remote_code 才能 load。
        # 这里优先按 sequence-classification 的 cross-encoder 方式加载；失败由外层回退。
        self._model = AutoModelForSequenceClassification.from_pretrained(
            model,
            trust_remote_code=trust_remote_code,
            torch_dtype=torch_dtype,
        )
        self._model.eval()
        self._model.to(torch_device)

    @classmethod
    def class_name(cls) -> str:
        return "TransformersRerank"

    def _score_pairs(self, pairs: list[tuple[str, str]]) -> list[float]:
        import torch

        scores: list[float] = []
        bs = max(int(self.batch_size), 1)
        for i in range(0, len(pairs), bs):
            batch = pairs[i : i + bs]
            q_list = [q for q, _ in batch]
            p_list = [p for _, p in batch]
            enc = self._tokenizer(
                q_list,
                p_list,
                padding=True,
                truncation=True,
                max_length=int(self.max_length),
                return_tensors="pt",
            )
            enc = {k: v.to(self._torch_device) for k, v in enc.items()}
            with torch.no_grad():
                out = self._model(**enc)
                logits = getattr(out, "logits", None)
                if logits is None:
                    raise RuntimeError("HF rerank model output missing logits")
                # logits: [B, 1] or [B, 2] typically
                if logits.dim() == 2 and logits.size(-1) == 1:
                    batch_scores = logits.squeeze(-1)
                elif logits.dim() == 2 and logits.size(-1) >= 2:
                    batch_scores = logits[:, 1]
                else:
                    batch_scores = logits.reshape(logits.size(0), -1).max(dim=-1).values
                scores.extend(batch_scores.detach().float().cpu().tolist())
        return [float(s) for s in scores]

    def _postprocess_nodes(
        self,
        nodes: list[NodeWithScore],
        query_bundle: Optional[QueryBundle] = None,
    ) -> list[NodeWithScore]:
        if query_bundle is None:
            raise ValueError("Missing query bundle in extra info.")
        if not nodes:
            return []

        query_and_nodes = [
            (
                query_bundle.query_str,
                node.node.get_content(metadata_mode=MetadataMode.NONE),
            )
            for node in nodes
        ]
        scores = self._score_pairs(query_and_nodes)
        if len(scores) != len(nodes):
            raise RuntimeError("HF rerank scores length mismatch")

        for node, score in zip(nodes, scores):
            node.score = score
        return sorted(nodes, key=lambda x: -x.score if x.score else 0)[: self.top_n]


def _snapshot_prefetch(repo_id: str) -> str:
    """用 snapshot_download 预下载整个 repo，并把进度刷新频率固定为每秒一次。"""

    from huggingface_hub import snapshot_download
    from tqdm.auto import tqdm as _tqdm

    class _Tqdm1s(_tqdm):
        def __init__(self, *args, **kwargs):
            kwargs.setdefault("mininterval", HF_DOWNLOAD_MIN_INTERVAL)
            super().__init__(*args, **kwargs)

    return snapshot_download(
        repo_id=repo_id,
        tqdm_class=_Tqdm1s,
    )


class Qwen3Reranker(BaseNodePostprocessor):
    """Qwen3-Reranker 生成式 reranker。

    使用 AutoModelForCausalLM 加载模型，通过对最后一个 token 的 "yes"/"no" logits
    计算相关性分数（官方 Transformers 推理方式，需 transformers>=4.51.0）。
    """

    model: str = Field(description="Qwen3 reranker model id")
    top_n: int = Field(description="Number of nodes to return sorted by score.")
    max_length: int = Field(default=8192, description="Max token length for reranker")
    instruction: str = Field(default=QWEN3_RERANK_INSTRUCTION, description="Rerank instruction")
    attn_implementation: Optional[str] = Field(default=None, description="Attention implementation")

    _tokenizer: Any = PrivateAttr()
    _model: Any = PrivateAttr()
    _device: Any = PrivateAttr()
    _input_device: Any = PrivateAttr()  # embedding 层所在设备，用于推理时移动输入 tensor
    _prefix_tokens: Any = PrivateAttr()
    _suffix_tokens: Any = PrivateAttr()
    _token_true_id: int = PrivateAttr()
    _token_false_id: int = PrivateAttr()

    def __init__(
        self,
        top_n: int,
        model: str,
        max_length: int = 8192,
        instruction: str = QWEN3_RERANK_INSTRUCTION,
        attn_implementation: Optional[str] = None,
    ):
        super().__init__(
            top_n=top_n,
            model=model,
            max_length=max_length,
            instruction=instruction,
            attn_implementation=attn_implementation,
        )

        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as e:
            raise ImportError(
                "Cannot import transformers/torch for Qwen3Reranker. "
                "Please `pip install 'transformers>=4.51.0' torch accelerate`"
            ) from e

        # ---------- GPU 选择 ----------
        # device_map 取值：
        #   "auto"          → 自动选择空闲显存最多的 GPU 单卡加载
        #   "cuda:<id>"     → 强制单卡
        #   "cpu"           → CPU
        target_gpu_id: int | None = None
        if torch.cuda.is_available():
            gpu_spec = RERANK_GPU_ID
            if gpu_spec == "cpu":
                pass
            elif gpu_spec == "auto":
                free = _gpu_free_mib()
                if free:
                    target_gpu_id = max(free, key=free.get)
                    print("[RERANK] GPU 显存: " + ", ".join(f"GPU{k}={v}MiB free" for k, v in sorted(free.items())))
                    print(f"[RERANK] 选择空闲显存最多的 GPU {target_gpu_id} ({free[target_gpu_id]}MiB free)")
                else:
                    target_gpu_id = 0
                    print("[RERANK] 无法获取显存信息，默认加载到 GPU 0")
            elif gpu_spec.isdigit():
                target_gpu_id = int(gpu_spec)
                print(f"[RERANK] 将 Reranker 加载到 GPU {target_gpu_id}")
            elif ":" in gpu_spec:  # cuda:1
                target_gpu_id = int(gpu_spec.split(":")[-1])
                print(f"[RERANK] 将 Reranker 加载到 GPU {target_gpu_id}")
            else:
                target_gpu_id = 0
                print("[RERANK] 将 Reranker 加载到 GPU 0")

        # ---------- 预下载 ----------
        model_path = model
        if HF_PREFETCH_SNAPSHOT and not os.path.isdir(model):
            model_path = _snapshot_prefetch(model)

        # ---------- 构建加载参数 ----------
        load_kwargs: dict[str, Any] = {}
        if attn_implementation:
            load_kwargs["attn_implementation"] = attn_implementation

        if not torch.cuda.is_available():
            torch_dtype = torch.float32
            device_map = "cpu"
        elif target_gpu_id is not None:
            torch_dtype = torch.bfloat16
            device_map = f"cuda:{target_gpu_id}"
        else:
            torch_dtype = torch.float32
            device_map = "cpu"

        self._tokenizer = AutoTokenizer.from_pretrained(model_path, padding_side="left")
        self._model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch_dtype,
            device_map=device_map,
            **load_kwargs,
        ).eval()

        self._device = self._model.device
        self._input_device = next(self._model.parameters()).device

        # ---------- 构建 prefix/suffix tokens（官方模板） ----------
        # prefix: system prompt + user turn 开头
        # suffix: assistant 回复引导（含 <think></think> 短路思维链占位）
        prefix = (
            "<|im_start|>system\nJudge whether the Document meets the requirements based on the "
            'Query and the Instruct provided. Note that the answer can only be "yes" or "no".'
            "<|im_end|>\n<|im_start|>user\n"
        )
        suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        self._prefix_tokens = self._tokenizer.encode(prefix, add_special_tokens=False)
        self._suffix_tokens = self._tokenizer.encode(suffix, add_special_tokens=False)
        self._token_true_id = self._tokenizer.convert_tokens_to_ids("yes")
        self._token_false_id = self._tokenizer.convert_tokens_to_ids("no")

    @classmethod
    def class_name(cls) -> str:
        return "Qwen3Reranker"

    def _format_pair(self, query: str, doc: str) -> str:
        """将 instruction/query/doc 格式化为模型输入文本（body 部分）。"""
        return (
            f"<Instruct>: {self.instruction}\n"
            f"<Query>: {query}\n"
            f"<Document>: {doc}"
        )

    def _score_pairs(self, pairs: list[tuple[str, str]], batch_size: int = 8) -> list[float]:
        """批量计算 (query, doc) 对的相关性分数。"""
        import torch

        scores: list[float] = []
        max_len = int(self.max_length)
        body_max = max_len - len(self._prefix_tokens) - len(self._suffix_tokens)

        for i in range(0, len(pairs), batch_size):
            batch = pairs[i: i + batch_size]
            texts = [self._format_pair(q, d) for q, d in batch]

            # tokenize body（留出 prefix/suffix 的 token 空间）
            encoded = self._tokenizer(
                texts,
                padding=False,
                truncation="longest_first",
                return_attention_mask=False,
                max_length=body_max,
            )
            # 手动拼接 prefix_tokens + body_tokens + suffix_tokens
            for j, ids in enumerate(encoded["input_ids"]):
                encoded["input_ids"][j] = self._prefix_tokens + ids + self._suffix_tokens

            # pad 成等长 batch tensor
            inputs = self._tokenizer.pad(
                encoded,
                padding=True,
                return_tensors="pt",
                max_length=max_len,
            )
            inputs = {k: v.to(self._input_device) for k, v in inputs.items()}

            with torch.no_grad():
                logits = self._model(**inputs).logits[:, -1, :]  # [B, vocab]
                # device_map 多卡时 logits 在最后层所在卡，统一移回 input_device 做后续运算
                logits = logits.to(self._input_device)

            true_vec = logits[:, self._token_true_id]
            false_vec = logits[:, self._token_false_id]
            stacked = torch.stack([false_vec, true_vec], dim=1)
            log_probs = torch.nn.functional.log_softmax(stacked, dim=1)
            batch_scores = log_probs[:, 1].exp().tolist()
            scores.extend(batch_scores)

        return [float(s) for s in scores]

    def _postprocess_nodes(
        self,
        nodes: list[NodeWithScore],
        query_bundle: Optional[QueryBundle] = None,
    ) -> list[NodeWithScore]:
        if query_bundle is None:
            raise ValueError("Missing query bundle in extra info.")
        if not nodes:
            return []

        pairs = [
            (
                query_bundle.query_str,
                node.node.get_content(metadata_mode=MetadataMode.NONE),
            )
            for node in nodes
        ]
        scores = self._score_pairs(pairs)
        if len(scores) != len(nodes):
            raise RuntimeError("Qwen3 rerank scores length mismatch")
        for node, score in zip(nodes, scores):
            node.score = float(score)
        return sorted(nodes, key=lambda x: -x.score if x.score else 0)[: self.top_n]


def _ollama_list_models(base_url: str) -> list[dict]:
    url = base_url.rstrip("/") + "/api/tags"
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            models = data.get("models")
            return models if isinstance(models, list) else []
    except Exception:
        return []


def _pick_llm_candidates(base_url: str) -> list[str]:
    # API 后端：只使用配置中指定的模型，无需探测本地模型列表
    if LLM_BACKEND == "api":
        env_model = (os.getenv("LLM_MODEL", "") or "").strip()
        return [env_model] if env_model else []

    env_model = os.getenv("OLLAMA_LLM_MODEL", "").strip()
    tags = _ollama_list_models(base_url)

    candidates: list[tuple[int, str]] = []
    for m in tags:
        name = (m.get("name") or m.get("model") or "").strip()
        if not name:
            continue
        if "embedding" in name.lower():
            continue
        size = m.get("size")
        try:
            size_int = int(size)
        except Exception:
            size_int = 1 << 62
        candidates.append((size_int, name))

    candidates.sort(key=lambda x: x[0])
    names = [n for _, n in candidates]

    # 若用户指定模型，强制置顶（即使不在 tags 列表里）
    if env_model:
        names = [env_model] + [n for n in names if n != env_model]
    return names


def _configure_llm(model_name: str) -> None:
    """按 LLM_BACKEND 配置全局 LLM（local=Ollama，api=OpenAI 兼容）。"""
    Settings.llm = build_llm(model_name)


def _preprocess_query(query: str) -> str:
    """预处理查询：清理特殊字符，提取核心信息。
    
    处理以下情况：
    1. XML/HTML 标签：<tag> -> tag
    2. 移除多余空白
    3. 统一标点符号
    """
    if not query:
        return query
    
    import re
    
    # 保留 XML 标签内的内容用于检索（如 <design_rule_area> -> design_rule_area）
    # 同时保留原始形式用于精确匹配
    processed = query
    
    # 提取 XML 标签名并添加为扩展（不替换原查询）
    xml_tags = re.findall(r'<([a-zA-Z_][a-zA-Z0-9_:.-]*)>', query)
    if xml_tags:
        # 将标签名添加到查询中（用于 BM25 匹配）
        tag_terms = ' '.join(set(xml_tags))
        processed = f"{query} {tag_terms}"
    
    # 清理多余空白
    processed = re.sub(r'\s+', ' ', processed).strip()
    
    return processed


def _expand_query(query: str) -> str:
    """智能查询扩展：添加同义词和缩写以提升召回。

    改进点：
    1. 按匹配位置排序：越靠前的匹配词扩展优先级越高
    2. 避免重复扩展：已在查询中的词不再添加
    3. 智能截断：根据查询长度动态调整扩展数量
    4. 保护专业术语：不对已有的专业术语进行替换

    例: "PCB测试" -> "PCB测试 印制板 试验 检验"
    """
    if not QUERY_EXPANSION_ENABLED or not query:
        return query

    expanded_terms: list[tuple[int, str]] = []  # (position, term)
    query_lower = query.lower()

    for term, expansions in QUERY_EXPANSION_DICT.items():
        # 查找术语在查询中的位置
        term_lower = term.lower()
        pos = query_lower.find(term_lower)
        if pos == -1 and term in query:
            pos = query.find(term)
        if pos == -1:
            continue

        # 为每个扩展词计算优先级（位置越靠前、扩展列表越靠前优先级越高）
        for idx, exp in enumerate(expansions):
            exp_lower = exp.lower()
            # 避免重复添加
            if exp_lower in query_lower or exp in query:
                continue
            # 避免添加已有扩展
            if any(exp_lower == e[1].lower() for e in expanded_terms):
                continue
            # 优先级 = 位置 * 100 + 扩展索引
            priority = pos * 100 + idx
            expanded_terms.append((priority, exp))

    if not expanded_terms:
        return query

    # 按优先级排序
    expanded_terms.sort(key=lambda x: x[0])

    # 根据原始查询长度动态调整扩展数量
    max_terms = QUERY_EXPANSION_MAX_TERMS
    if len(query) > 30:
        max_terms = min(max_terms, 3)  # 长查询少扩展
    elif len(query) < 10:
        max_terms = min(max_terms + 2, 7)  # 短查询多扩展

    selected = [t[1] for t in expanded_terms[:max_terms]]
    return query + " " + " ".join(selected)


# =============================================================================
# LLM 查询改写优化 (Phase 1.4)
# =============================================================================

# LLM 查询改写 Prompt 模板
QUERY_REWRITE_PROMPT = """你是 PCB 电路板领域的专家。用户提出了一个问题，请生成 {num_queries} 个语义相似但表达不同的查询，用于检索相关文档。

要求：
1. 保持原始查询的核心意图
2. 使用不同的表达方式（同义词、专业术语、口语化表达）
3. 考虑可能的上下文和背景知识
4. 每个查询独立成行
5. 不要添加编号或其他前缀

原始查询：{query}

生成的查询（每行一个）："""


def llm_rewrite_query(query: str, num_queries: int = 4, llm=None) -> list[str]:
    """使用 LLM 生成高质量的查询变体。
    
    通过 LLM 理解查询意图，生成语义相似但表达不同的查询变体，
    提升检索的召回多样性。
    
    Args:
        query: 原始查询
        num_queries: 生成的查询变体数量（不含原始查询）
        llm: LLM 实例（如果为 None，使用 Settings.llm）
        
    Returns:
        查询变体列表（包含原始查询）
    """
    if llm is None:
        llm = Settings.llm
    
    if not query or not query.strip():
        return [query]
    
    try:
        prompt = QUERY_REWRITE_PROMPT.format(num_queries=num_queries, query=query)
        response = model_complete(llm, prompt)
        response_text = response.text if hasattr(response, 'text') else str(response)
        
        # 解析生成的查询变体
        variants = [query]  # 原始查询放在第一位
        
        for line in response_text.strip().split('\n'):
            line = line.strip()
            if not line:
                continue
            # 去除可能的编号前缀（如 "1. ", "- ", "• " 等）
            cleaned = re.sub(r'^[\d\.\-\*\•\·\s]+', '', line).strip()
            if cleaned and cleaned != query and cleaned.lower() != query.lower():
                # 确保变体与原查询不完全相同
                if cleaned not in variants and cleaned.lower() not in [v.lower() for v in variants]:
                    variants.append(cleaned)
        
        # 如果 LLM 生成的变体不足，补充规则生成的变体
        if len(variants) < num_queries + 1:
            rule_variants = _build_rule_based_variants(query, num_queries + 1 - len(variants))
            for rv in rule_variants:
                if rv not in variants and rv.lower() not in [v.lower() for v in variants]:
                    variants.append(rv)
        
        return variants[:num_queries + 1]  # 返回原始查询 + num_queries 个变体
        
    except Exception as e:
        print(f"[LLM Rewrite] 查询改写失败: {e}")
        # 降级到规则生成
        return _build_rule_based_variants(query, num_queries + 1)


def _build_rule_based_variants(query: str, num_variants: int) -> list[str]:
    """基于规则生成查询变体（作为 LLM 改写的降级方案）。
    
    Args:
        query: 原始查询
        num_variants: 需要的变体数量
        
    Returns:
        查询变体列表
    """
    variants: list[str] = [query]
    query_lower = query.lower()
    
    # 1. 基于扩展词典生成变体
    for term, expansions in QUERY_EXPANSION_DICT.items():
        if len(variants) >= num_variants:
            break
        term_lower = term.lower()
        if term_lower in query_lower or term in query:
            for exp in expansions[:2]:
                if len(variants) >= num_variants:
                    break
                if term in query:
                    variant = query.replace(term, exp)
                else:
                    # 使用 IGNORECASE 替换，避免把整条查询降级为小写
                    variant = re.sub(re.escape(term_lower), exp, query, flags=re.IGNORECASE)
                if variant not in variants and variant.lower() not in [v.lower() for v in variants]:
                    variants.append(variant)
    
    # 2. 简化查询
    if len(variants) < num_variants:
        simplified = re.sub(r'(请问|请|帮我|我想|想要|想知道|如何|怎么|怎样)', '', query).strip()
        if simplified and simplified != query and simplified not in variants:
            variants.append(simplified)
    
    # 3. 关键词提取
    if len(variants) < num_variants:
        keywords = re.findall(r'[\u4e00-\u9fff]{2,}|[A-Za-z0-9]+', query)
        if keywords and len(keywords) >= 2:
            keyword_query = ' '.join(keywords[:5])
            if keyword_query not in variants:
                variants.append(keyword_query)
    
    return variants[:num_variants]


def _build_multi_expand_queries(query: str, num_queries: int = 7, llm=None) -> list[str]:
    """构建多扩展查询列表，用于Fusion检索。
    
    生成多种查询变体以提升召回多样性：
    - 如果启用 LLM 改写（LLM_QUERY_REWRITE_ENABLED=1），使用 LLM 生成高质量变体
    - 否则使用规则生成变体：
      1. 原始查询
      2. 预处理后的查询（处理 XML 标签等）
      3. 扩展后的查询（添加同义词）
      4. 基于扩展词典的变体查询
      5. 简化查询（去除修饰词）
      6. 关键词查询
      7. 核心实体查询（提取关键名词短语）
    
    Args:
        query: 原始查询
        num_queries: 生成的查询数量
        
    Returns:
        查询变体列表
    """
    if not query:
        return [query]
    
    # 如果启用 LLM 查询改写，使用 LLM 生成高质量变体
    if LLM_QUERY_REWRITE_ENABLED:
        try:
            variants = llm_rewrite_query(query, num_queries=num_queries - 1, llm=llm)
            if len(variants) >= 2:  # 至少有原始查询 + 1个变体
                print(f"[LLM Rewrite] 生成 {len(variants)} 个查询变体")
                return variants[:num_queries]
        except Exception as e:
            print(f"[LLM Rewrite] 降级到规则生成: {e}")
    
    # 规则生成模式
    variants: list[str] = [query]  # 原始查询
    query_lower = query.lower()
    
    # 0. 预处理后的查询（处理 XML 标签等特殊情况）
    preprocessed = _preprocess_query(query)
    if preprocessed != query and preprocessed not in variants:
        variants.append(preprocessed)
    
    # 1. 添加扩展后的查询
    expanded = _expand_query(query)
    if expanded != query and expanded not in variants:
        variants.append(expanded)
    
    # 2. 基于扩展词典生成变体查询
    for term, expansions in QUERY_EXPANSION_DICT.items():
        if len(variants) >= num_queries:
            break
        term_lower = term.lower()
        if term_lower in query_lower or term in query:
            for exp in expansions[:2]:  # 每个术语最多2个扩展变体
                if len(variants) >= num_queries:
                    break
                # 替换术语生成新变体（IGNORECASE 替换，保留原查询大小写）
                if term in query:
                    variant = query.replace(term, exp)
                else:
                    variant = re.sub(re.escape(term_lower), exp, query, flags=re.IGNORECASE)
                if variant not in variants and variant.lower() not in [v.lower() for v in variants]:
                    variants.append(variant)
    
    # 3. 添加简化版查询（去除常见修饰词）
    if len(variants) < num_queries:
        simplified = re.sub(r'(请问|请|帮我|我想|想要|想知道|如何|怎么|怎样|在|中|的|时)', '', query).strip()
        if simplified and simplified != query and len(simplified) >= 4 and simplified not in variants:
            variants.append(simplified)
    
    # 4. 添加关键词提取查询（提取核心名词）
    if len(variants) < num_queries:
        # 提取中文词组和英文单词
        keywords = re.findall(r'[\u4e00-\u9fff]{2,}|[A-Za-z0-9]+', query)
        if keywords and len(keywords) >= 2:
            keyword_query = ' '.join(keywords[:5])
            if keyword_query not in variants:
                variants.append(keyword_query)
    
    # 5. 核心实体聚焦查询：提取疑似专业名词和实体
    if len(variants) < num_queries:
        # 提取带引号、书名号或大写的实体
        entities = re.findall(r'[【】《》""'']+([^【】《》""'']+)[【】《》""'']+|([A-Z][A-Za-z0-9_-]+)', query)
        entity_list = [e[0] or e[1] for e in entities if e[0] or e[1]]
        if entity_list:
            entity_query = ' '.join(entity_list)
            if entity_query not in variants and len(entity_query) >= 3:
                variants.append(entity_query)
    
    return variants[:num_queries]


# =============================================================================
# HyDE + Query2Doc 查询增强实现 (Phase 3.3)
# =============================================================================

# HyDE Few-shot 示例（用于稳定生成质量，减少幻觉/发散）
HYDE_FEWSHOT_EXAMPLES = """示例1
问题：印制板导线电阻测试时，试样应满足哪些前处理条件？
输出：关键事实：试样应在(23±2)℃、相对湿度(50±10)%环境下预处理不少于24h；测试前检查导线无明显氧化、污染和机械损伤；按标准规定长度与截面积记录试样参数。

示例2
问题：挠性覆铜板选型时需要重点核对哪些参数？
输出：文档摘要：挠性覆铜板选型应核对基材类型（PI/PET）、铜箔厚度、胶层体系、剥离强度、耐热等级和尺寸稳定性；对动态弯折场景需优先验证弯折寿命与热冲击后电性能保持率。

示例3
问题：多层板层压后如何判定是否需要返工？
输出：关键事实：应检查层间对位偏差、孔位偏移、分层/空洞、板厚公差及翘曲度；若超出规范限值，需按工艺文件执行返工或报废判定，并保留过程记录。"""

# HyDE Prompt 模板（强约束：必须以“文档摘要：”或“关键事实：”开头）
HYDE_PROMPT_TEMPLATE = """你是 PCB 电路板领域的技术专家。请根据问题生成“用于检索”的高质量技术片段。

请严格遵守：
1) 输出只能是一段文本，且必须以“文档摘要：”或“关键事实：”开头。
2) 内容必须使用 PCB 领域专业术语，聚焦可验证的工艺/标准/参数事实。
3) 严禁编造具体标准号、具体数值、具体结论；若不确定，用“应核对相关标准条款/工艺文件”表达。
4) 长度控制在 100-220 字。

{fewshot_examples}

问题：{query}

输出："""


def _normalize_hyde_output(text: str) -> str:
    content = (text or "").strip()
    # 移除 Qwen3.5 可能残留的 <think>...</think> 标签
    content = re.sub(r"<think>.*?</think>\s*", "", content, flags=re.DOTALL)
    if not content:
        return ""

    content = re.sub(r"^\s*(输出|回答)\s*[:：]\s*", "", content)
    content = re.sub(r"^\s*(文档摘要|关键事实)\s*[:：]\s*", "", content)
    content = content.strip()
    if not content:
        return ""
    return f"关键事实：{content}"

# Query2Doc Prompt 模板
QUERY2DOC_PROMPT_TEMPLATE = """你是 PCB 电路板领域的技术专家。请分析以下问题，列出回答这个问题可能需要查找的关键信息点。

要求：
1. 每个信息点一行
2. 最多列出 {max_points} 个关键信息点
3. 使用专业术语
4. 只输出信息点，不要有编号或解释

问题：{query}

关键信息点："""


def _is_short_query(query: str) -> bool:
    """判断是否为短查询。
    
    短查询的特征：
    1. 字符长度不超过 SHORT_QUERY_THRESHOLD（默认 120，有意设大，见常量处注释）
    2. 或者词数不超过 SHORT_QUERY_MAX_WORDS 个

    词数：英文/数字串各算 1 个；中文没有空格，一段连续汉字按每 2 字 1 个词估算。
    早先把一整段连续汉字算成 1 个词，一句 200 字、只有两三个逗号的中文问题
    也会被判成短查询。
    """
    if len(query) <= SHORT_QUERY_THRESHOLD:
        return True
    words = sum(1 for _ in re.finditer(r"[A-Za-z0-9]+", query))
    words += sum(max(1, len(run) // 2) for run in re.findall(r"[\u4e00-\u9fff]{2,}", query))
    return words <= SHORT_QUERY_MAX_WORDS


def _reraise_control_errors(error: BaseException) -> None:
    """预算用完 / 请求超时是请求级的中止信号，不能被查询增强当成普通失败吞掉。"""
    from pcb_rag.runtime import DeadlineExceeded
    from pcb_rag.usage import UsageBudgetExceeded

    if isinstance(error, (DeadlineExceeded, UsageBudgetExceeded)):
        raise error


def hyde_expand_query(query: str, llm=None, *, force: bool = False, strict: bool = False) -> str:
    """HyDE (Hypothetical Document Embedding) 查询增强。
    
    通过 LLM 生成一个假设的文档片段，该片段可能包含问题的答案。
    然后将原始查询与假设文档结合，用于向量检索。
    
    原理：假设文档的 embedding 会更接近实际相关文档的 embedding，
    从而提升向量检索的召回效果。
    
    Args:
        query: 原始查询
        llm: LLM 实例（如果为 None，使用 Settings.llm）
        force: 调用方已按自己的配置决定要跑 HyDE（如 ``PipelineConfig.hyde``），
            跳过模块级的 ``HYDE_ENABLED`` / ``QUERY_ENHANCE_ALL`` 开关
        strict: LLM 出错时抛出而不是退回原查询，让调用方把这一路记成失败
        
    Returns:
        增强后的查询字符串
    """
    if not force:
        if not HYDE_ENABLED:
            return query

        # 仍检查 QUERY_ENHANCE_ALL 配置：关闭时只增强短查询
        if not QUERY_ENHANCE_ALL and not _is_short_query(query):
            return query
    
    try:
        if llm is None:
            llm = Settings.llm

        fewshot_examples = HYDE_FEWSHOT_EXAMPLES if HYDE_FEWSHOT_ENABLED else ""
        prompt = HYDE_PROMPT_TEMPLATE.format(query=query, fewshot_examples=fewshot_examples)
        response = model_complete(llm, prompt)
        hypothetical_doc = _normalize_hyde_output(response.text)
        if not hypothetical_doc:
            return query
        
        # 截断过长的假设文档
        if len(hypothetical_doc) > HYDE_MAX_LENGTH:
            hypothetical_doc = hypothetical_doc[:HYDE_MAX_LENGTH] + "..."
        
        # 结合原始查询和假设文档
        enhanced_query = f"{query}\n\n{hypothetical_doc}"
        return enhanced_query
        
    except Exception as e:
        _reraise_control_errors(e)
        if strict:
            raise
        print(f"[HyDE] 生成假设文档失败: {e}")
        return query


def query2doc_expand(query: str, llm=None, *, force: bool = False, strict: bool = False) -> str:
    """Query2Doc 查询增强。
    
    通过 LLM 提取回答问题所需的关键信息点，
    将这些信息点作为查询的补充，提升检索的精确度。
    
    与 HyDE 的区别：
    - HyDE 生成完整的假设文档，更适合语义检索
    - Query2Doc 生成关键词列表，更适合 BM25 检索
    
    Args:
        query: 原始查询
        llm: LLM 实例（如果为 None，使用 Settings.llm）
        force: 跳过模块级 ``QUERY2DOC_ENABLED`` / ``QUERY_ENHANCE_ALL`` 开关
        strict: LLM 出错时抛出而不是退回原查询
        
    Returns:
        增强后的查询字符串
    """
    if not force:
        if not QUERY2DOC_ENABLED:
            return query

        if not QUERY_ENHANCE_ALL and not _is_short_query(query):
            return query  # 仅在增强所有查询或短查询时启用
    
    try:
        if llm is None:
            llm = Settings.llm
        
        prompt = QUERY2DOC_PROMPT_TEMPLATE.format(
            query=query, 
            max_points=QUERY2DOC_MAX_POINTS
        )
        response = model_complete(llm, prompt)
        key_points = response.text.strip()
        
        # 清理关键信息点（去除编号、空行等）
        lines = [line.strip() for line in key_points.split('\n') if line.strip()]
        # 去除可能的编号
        cleaned_lines = []
        for line in lines[:QUERY2DOC_MAX_POINTS]:
            # 去除开头的数字、点、横线等
            cleaned = re.sub(r'^[\d\.\-\*\•\·\s]+', '', line).strip()
            if cleaned:
                cleaned_lines.append(cleaned)
        
        if cleaned_lines:
            key_points_str = ' '.join(cleaned_lines)
            enhanced_query = f"{query} {key_points_str}"
            return enhanced_query
        
        return query
        
    except Exception as e:
        _reraise_control_errors(e)
        if strict:
            raise
        print(f"[Query2Doc] 提取关键信息点失败: {e}")
        return query


def hybrid_query_enhance(query: str, llm=None, prefer_hyde: bool = True) -> tuple[str, str]:
    """混合查询增强：同时生成 HyDE 和 Query2Doc 增强版本。
    
    返回两个增强查询：
    1. 用于向量检索的增强查询（HyDE）
    2. 用于 BM25 检索的增强查询（Query2Doc）
    
    Args:
        query: 原始查询
        llm: LLM 实例
        prefer_hyde: 对于向量检索，是否优先使用 HyDE（否则使用原始查询）
        
    Returns:
        (向量检索查询, BM25检索查询)
    """
    should_enhance = QUERY_ENHANCE_ALL or _is_short_query(query)
    if not should_enhance:
        return query, query
    
    # 向量检索用 HyDE
    vector_query = hyde_expand_query(query, llm) if prefer_hyde and HYDE_ENABLED else query
    
    # BM25 检索用 Query2Doc
    bm25_query = query2doc_expand(query, llm) if QUERY2DOC_ENABLED else query
    
    return vector_query, bm25_query


# 融合实现已下沉到 pcb_rag/fusion.py（纯逻辑、无重型依赖、可单测）。
# 这里保留原名字作为薄封装：api_server / evaluate_recall / tests 都在按
# 旧名字导入，改名会造成无谓的破坏；同时确保"仓库里只有一份 RRF"。
def _node_id_key(node: NodeWithScore) -> str:
    return fusion.node_id_key(node)


def _weighted_rrf_fuse_three_routes(
    routes: list[tuple[list[NodeWithScore], float]],
    top_n: int,
    rrf_k: int = fusion.DEFAULT_RRF_K,
    route_names: Optional[Sequence[str]] = None,
) -> list[NodeWithScore]:
    """加权三路 RRF 融合（实现见 :mod:`pcb_rag.fusion`）。

    ``rrf_k`` 的默认值保持 60 只是为了和 :mod:`pcb_rag.fusion` 一致；
    线上两处调用点（query.py 主流程 / api_server）都显式传 ``FUSION_RRF_K``（默认 40），
    因此 CLI 与 API 的实际取值是 40，签名默认值不参与线上路径。

    ``FUSION_QUOTA_ENABLED=1``（默认）时走配额制：先按 ``FUSION_MIN_PER_ROUTE``
    给每路保底名额并轮转取数，剩余名额按加权 RRF 分补齐。关闭后退回纯 RRF，
    两条路径返回的 ``score`` 同为加权 RRF 分，可直接横向对比。

    ``route_names`` 与 ``routes`` 一一对应，用于按路名取 ``FUSION_QUOTAS``；
    不传时按 ``向量 / HyDE / BM25 / Step-back``（两路时 ``向量 / BM25``）推断。
    """
    if FUSION_QUOTA_ENABLED:
        if route_names is None:
            route_names = (
                ("vector", "bm25") if len(routes) == 2 else fusion.POSITIONAL_QUOTA_ROUTES[: len(routes)]
            )
        quotas = _parse_fusion_quotas(route_names)
        return fusion.quota_rrf_fuse(
            routes,
            top_n=top_n,
            rrf_k=rrf_k,
            min_per_route=FUSION_MIN_PER_ROUTE,
            quotas=quotas if quotas is not None and len(quotas) == len(routes) else None,
        )
    return fusion.weighted_rrf_fuse(routes, top_n=top_n, rrf_k=rrf_k)


class ThreeWayHyDEFusionRetriever(BaseRetriever):
    """三路召回：原始向量 + HyDE向量 + BM25+，使用加权 RRF 融合。"""

    def __init__(
        self,
        vector_retriever: BaseRetriever,
        bm25_retriever: BaseRetriever,
        similarity_top_k: int,
        vector_weight: float = 1.0,
        hyde_weight: float = 0.7,
        bm25_weight: float = 1.0,
        rrf_k: int = FUSION_RRF_K,
        llm: Any = None,
        use_hyde: bool = True,
        use_query2doc: bool = False,
        primed_queries: Optional[dict[str, tuple[str, str]]] = None,
        extra_queries: Optional[list[str]] = None,
        step_back_query: Optional[str] = None,
    ):
        super().__init__()
        self._vector = vector_retriever
        self._bm25 = bm25_retriever
        self._k = int(similarity_top_k)
        self._vector_weight = float(vector_weight)
        self._hyde_weight = float(hyde_weight)
        self._bm25_weight = float(bm25_weight)
        self._rrf_k = int(rrf_k)
        self._llm = llm
        self._use_hyde = bool(use_hyde)
        self._use_query2doc = bool(use_query2doc)
        self._primed_queries = primed_queries or {}
        # 查询分解出的子问题 / step-back 上位问题（Phase 4）
        self._extra_queries = list(extra_queries or [])
        self._step_back_query = (step_back_query or "").strip()

    def _enhance_queries(self, query_str: str) -> tuple[str, str]:
        if query_str in self._primed_queries:
            return self._primed_queries[query_str]

        should_enhance = QUERY_ENHANCE_ALL or _is_short_query(query_str)
        hyde_query = query_str
        bm25_query = query_str
        if should_enhance:
            if self._use_hyde:
                hyde_query = hyde_expand_query(query_str, llm=self._llm)
            if self._use_query2doc:
                bm25_query = query2doc_expand(query_str, llm=self._llm)
        return hyde_query, bm25_query

    def _retrieve(self, query_bundle: QueryBundle) -> list[NodeWithScore]:
        query_str = getattr(query_bundle, "query_str", str(query_bundle)).strip()
        if not query_str:
            return []

        hyde_query, bm25_query = self._enhance_queries(query_str)

        # ===== 多查询扩展：生成多个查询变体并聚合结果 =====
        if MULTI_EXPAND_ENABLED:
            # 生成查询变体
            raw_queries = _build_multi_expand_queries(query_str, num_queries=FUSION_NUM_QUERIES)
            bm25_queries = _build_multi_expand_queries(bm25_query, num_queries=FUSION_NUM_QUERIES)
            # 并入查询分解出的子问题
            if self._extra_queries:
                raw_queries = list(dict.fromkeys([*raw_queries, *self._extra_queries]))
                bm25_queries = list(dict.fromkeys([*bm25_queries, *self._extra_queries]))
            
            # 多查询向量检索（raw vec）
            all_raw_vec: list[NodeWithScore] = []
            seen_raw: set[str] = set()
            for q in raw_queries:
                for n in self._vector.retrieve(q)[: self._k]:
                    nid = _node_id_key(n)
                    if nid not in seen_raw:
                        seen_raw.add(nid)
                        all_raw_vec.append(n)
            raw_vec_nodes = all_raw_vec[: self._k * 2]  # 保留更多候选
            
            # 多查询 BM25 检索
            all_bm25: list[NodeWithScore] = []
            seen_bm25: set[str] = set()
            for q in bm25_queries:
                for n in self._bm25.retrieve(q)[: self._k]:
                    nid = _node_id_key(n)
                    if nid not in seen_bm25:
                        seen_bm25.add(nid)
                        all_bm25.append(n)
            bm25_nodes = all_bm25[: self._k * 2]
        else:
            raw_vec_nodes = self._vector.retrieve(query_str)[: self._k]
            bm25_nodes = self._bm25.retrieve(bm25_query)[: self._k]

            def _merge_nodes(base: list[NodeWithScore], extra: list[NodeWithScore]) -> list[NodeWithScore]:
                """按 node_id 去重合并（NodeWithScore 不可哈希，不能用 dict.fromkeys）。"""
                seen = {_node_id_key(n) for n in base}
                merged = list(base)
                for n in extra:
                    key = _node_id_key(n)
                    if key not in seen:
                        seen.add(key)
                        merged.append(n)
                return merged

            for extra_q in self._extra_queries:
                try:
                    raw_vec_nodes = _merge_nodes(raw_vec_nodes, self._vector.retrieve(extra_q)[: self._k])
                    bm25_nodes = _merge_nodes(bm25_nodes, self._bm25.retrieve(extra_q)[: self._k])
                except Exception:
                    continue

        # HyDE 向量检索
        hyde_vec_nodes: list[NodeWithScore] = []
        if self._use_hyde and hyde_query and hyde_query != query_str:
            hyde_vec_nodes = self._vector.retrieve(hyde_query)[: self._k]

        # Step-back 上位问题向量召回（补足背景知识）
        stepback_vec_nodes: list[NodeWithScore] = []
        if self._step_back_query:
            try:
                stepback_vec_nodes = self._vector.retrieve(self._step_back_query)[: self._k]
            except Exception:
                stepback_vec_nodes = []

        routes: list[tuple[list[NodeWithScore], float]] = [
            (raw_vec_nodes, self._vector_weight),
            (bm25_nodes, self._bm25_weight),
        ]
        route_names = ["vector", "bm25"]
        if hyde_vec_nodes:
            routes.insert(1, (hyde_vec_nodes, self._hyde_weight))
            route_names.insert(1, "hyde")
        if stepback_vec_nodes:
            routes.append((stepback_vec_nodes, self._vector_weight * float(STEPBACK_ROUTE_WEIGHT)))
            route_names.append("stepback")

        return _weighted_rrf_fuse_three_routes(
            routes,
            top_n=self._k,
            rrf_k=self._rrf_k,
            route_names=route_names,
        )


# =============================================================================
# 答案生成质量优化：RAG Prompt + 引用生成 (Phase 3.4)
# =============================================================================

# 优化后的 RAG Prompt，增强答案质量和引用规范
RAG_PROMPT_TEMPLATE = """你是 PCB 电路板领域的技术专家。请根据以下参考文档回答用户问题。

要求：
1. 只基于参考文档中的信息回答，不要编造
2. 如果文档中没有相关信息，明确说明"根据提供的文档无法回答"
3. 回答要准确、专业、简洁；数值保留原始单位、标准版本、适用条件，表格依据包含对应列头与脚注；不同版本或条件的要求分别说明，无法判定时明确说明证据不足
4. 参考文档带有编号 [1] [2]，引用某条信息时请在对应句子末尾标注同样的角标，例如：[1][2]
5. 参考文档分为「事实摘要」与「原文证据」两部分，编号一一对应。
   事实摘要给出该条证据的定位信息与关键参数，用于快速判断相关性；
   回答具体技术要求、数值、步骤时，以「原文证据」为准

参考文档：
{context}

用户问题：{query}

回答："""

# 环境变量控制引用功能
CITATION_ENABLED = env_bool("CITATION_ENABLED", True)
# 用于生成答案的最大文档数（仅在关闭预算模式时作为硬上限）
RAG_TOP_DOCS = int(os.getenv("RAG_TOP_DOCS", "5"))
# 每个文档内容的最大字符数（仅在关闭预算模式时生效）
RAG_DOC_MAX_CHARS = int(os.getenv("RAG_DOC_MAX_CHARS", "1000"))

# 上下文 token 预算
#
# 原实现是「固定 5 条 × 每条 1000 字符」，上限 5000 字符。但语料 chunk 的
# p90 长度已达 868 字符、max 976 —— 单块几乎吃满单槽且被截断，5 个槽位实际
# 只能容纳 4.5 个完整块，聚合类问题必然证据不足。
#
# 改为按 token 预算逐条填充：短块能多放，长块自动少放，总量与模型窗口匹配。
# 设为 0 时退回旧的固定条数逻辑（便于对比与回滚）。
RAG_CONTEXT_MAX_TOKENS = int(os.getenv("RAG_CONTEXT_MAX_TOKENS", "6000"))
# 事实摘要段占预算比例（其余留给原文证据与引用表）
RAG_FACTS_BUDGET_RATIO = float(os.getenv("RAG_FACTS_BUDGET_RATIO", "0.22"))
# 单条证据的最小 token 配额：低于此值说明预算已耗尽，停止填充
RAG_MIN_CHUNK_TOKENS = int(os.getenv("RAG_MIN_CHUNK_TOKENS", "120"))
# 中文 token 估算系数（字/token）。qwen 系中文约 1.5~1.7，取 1.5 偏保守
RAG_CHARS_PER_TOKEN = float(os.getenv("RAG_CHARS_PER_TOKEN", "1.5"))
# 低信息密度块（入库时 CHUNK_QUALITY_MODE=flag 标记的 low_value）是否降权到末尾
RAG_DEMOTE_LOW_VALUE = env_bool("RAG_DEMOTE_LOW_VALUE", True)

# 预算分配与三段式组装已下沉到 pcb_rag/context_budget.py（纯逻辑、可单测）。
# 这里只保留配置与适配层：把 NodeWithScore 规范化成 context_budget 期望的字典。
from pcb_rag.context_budget import (  # noqa: E402  (需在其配置项之后导入)
    dedupe_by_key as _cb_dedupe_by_key,
    estimate_tokens as _cb_estimate_tokens,
)


def estimate_tokens(text: str) -> int:
    """粗估 token 数（实现见 :func:`pcb_rag.context_budget.estimate_tokens`）。"""
    return _cb_estimate_tokens(text, RAG_CHARS_PER_TOKEN)


def _extract_fact_sentences(text: str, limit: int = 2, max_chars: int = 220) -> str:
    """抽取事实句（实现见 :func:`pcb_rag.context_budget.extract_fact_sentences`）。"""
    from pcb_rag.context_budget import extract_fact_sentences

    return extract_fact_sentences(text, limit=limit, max_chars=max_chars)


# =============================================================================
# Self-RAG (自反思 RAG) 配置
# =============================================================================
# 是否启用 Self-RAG 自反思机制
SELF_RAG_ENABLED = env_bool("SELF_RAG_ENABLED", False)
# 最大迭代次数（防止无限循环）
SELF_RAG_MAX_ITERATIONS = int(os.getenv("SELF_RAG_MAX_ITERATIONS", "3"))
# 自评分阈值（低于此分数触发重新检索，1-5 分）
SELF_RAG_THRESHOLD = float(os.getenv("SELF_RAG_THRESHOLD", "3.0"))
# 是否在详细模式下显示自反思过程
SELF_RAG_VERBOSE = env_bool("SELF_RAG_VERBOSE", True)

# Self-RAG 自评估 Prompt
SELF_RAG_EVALUATE_PROMPT = """你是一个严格的答案质量评估专家。请评估以下 RAG 系统的回答质量。

用户问题：{query}

检索到的参考文档：
{context}

系统生成的答案：
{answer}

请从以下维度评分（每项 1-5 分）：
1. 【相关性】答案是否回答了用户的问题？
2. 【完整性】答案是否完整，信息是否充分？
3. 【准确性】答案是否基于参考文档，没有编造？
4. 【可用性】检索到的文档是否足够支持回答？

请按以下 JSON 格式输出（只输出 JSON，不要其他内容）：
{{
    "relevance": <1-5>,
    "completeness": <1-5>,
    "accuracy": <1-5>,
    "sufficiency": <1-5>,
    "overall": <1-5>,
    "needs_more_retrieval": <true/false>,
    "retrieval_suggestion": "<如果需要重新检索，建议的新查询关键词>",
    "reason": "<简短的评估理由>"
}}"""

# Self-RAG 查询改写 Prompt（用于生成补充检索的查询）
SELF_RAG_REWRITE_PROMPT = """基于以下信息，生成一个新的检索查询来补充获取缺失的信息。

原始问题：{query}
已有答案：{answer}
缺失信息：{missing_info}

要求：
1. 新查询应该针对缺失的信息点
2. 使用 PCB 领域的专业术语
3. 只输出新的查询语句，不要其他解释

新检索查询："""


def extract_citations(answer: str, retrieved_docs, *, verify: Optional[bool] = None, llm=None) -> list[dict]:
    """Resolve explicit citations against final evidence, never original ranks."""
    from pcb_rag.evidence import EvidenceBundle

    bundle = retrieved_docs if isinstance(retrieved_docs, EvidenceBundle) else build_context_bundle(retrieved_docs)
    do_verify = env_bool("CITATION_VERIFY_ENABLED", True) if verify is None else bool(verify)
    return bundle.citations(answer, verify=do_verify, llm=llm)


def _doc_dedupe(retrieved_docs: list) -> list:
    """按 node id 去重，保留首次出现（分数最高）的那条（实现见 context_budget）。"""
    return _cb_dedupe_by_key(
        retrieved_docs or [],
        lambda item: getattr(
            item.node if hasattr(item, "node") else item, "id_", None
        ),
    )


def build_context_bundle(retrieved_docs: list, max_total_tokens: int = None):
    from pcb_rag.evidence import build_evidence_bundle, build_legacy_evidence_bundle

    if max_total_tokens is None and RAG_CONTEXT_MAX_TOKENS == 0:
        return build_legacy_evidence_bundle(
            retrieved_docs or [], max_docs=RAG_TOP_DOCS, max_chars=RAG_DOC_MAX_CHARS,
            demote_low_value=RAG_DEMOTE_LOW_VALUE,
        )
    return build_evidence_bundle(
        retrieved_docs or [],
        RAG_CONTEXT_MAX_TOKENS if max_total_tokens is None else max_total_tokens,
        facts_ratio=RAG_FACTS_BUDGET_RATIO,
        demote_low_value=RAG_DEMOTE_LOW_VALUE,
        min_chunk_tokens=RAG_MIN_CHUNK_TOKENS,
    )


def prepare_generation(query: str, retrieved_docs: list, llm=None, *, template=None, values=None):
    from pcb_rag.evidence import build_generation_request
    llm = llm or Settings.llm
    from pcb_rag.usage import request_limits
    request_limit, output_limit, reserve, count = request_limits(llm)
    options = {}
    tokenizer = getattr(llm, "tokenizer", None)
    if callable(tokenizer):
        options = {"count": count, "counter_name": "model_tokenizer"}
    return build_generation_request(
        retrieved_docs, template or RAG_PROMPT_TEMPLATE, query=query,
        context_budget=RAG_CONTEXT_MAX_TOKENS, request_limit=request_limit,
        output_reserve=reserve, values=values, facts_ratio=RAG_FACTS_BUDGET_RATIO,
        demote_low_value=RAG_DEMOTE_LOW_VALUE, min_chunk_tokens=RAG_MIN_CHUNK_TOKENS,
        bundle=build_context_bundle(retrieved_docs) if RAG_CONTEXT_MAX_TOKENS == 0 else None, **options,
    )


def build_context_with_budget(retrieved_docs: list, max_total_tokens: int = None) -> tuple[str, list[dict]]:
    bundle = build_context_bundle(retrieved_docs, max_total_tokens)
    return bundle.context, bundle.sources


def build_context_with_sources(retrieved_docs: list, max_docs: int = None, max_chars: int = None) -> tuple[str, list[dict]]:
    """构建带来源标注的上下文。
    
    Args:
        retrieved_docs: 检索到的文档列表
        max_docs: 最大文档数（显式传入时走旧的固定截断逻辑）
        max_chars: 每个文档最大字符数（显式传入时走旧的固定截断逻辑）
        
    Returns:
        (格式化的上下文文本, 来源信息列表)

    默认（两个参数都为 None）走 :func:`build_context_with_budget` 的 token 预算
    与三段式结构。显式传参则保留旧的「固定条数 × 固定字符」语义 —— 评测脚本与
    测试依赖这一行为做可控对比，不宜被默认值悄悄改变。
    """
    if max_docs is None and max_chars is None and RAG_CONTEXT_MAX_TOKENS > 0:
        return build_context_with_budget(retrieved_docs)

    max_docs = max_docs or RAG_TOP_DOCS
    max_chars = max_chars or RAG_DOC_MAX_CHARS
    
    context_texts = []
    sources_info = []
    
    for i, doc in enumerate(retrieved_docs[:max_docs]):
        node = doc.node if hasattr(doc, 'node') else doc

        # 获取文档内容（MetadataMode.NONE 避免旧库未设 excluded_embed_metadata_keys 时把元数据拼进上下文）
        if hasattr(node, 'get_content'):
            text = node.get_content(metadata_mode=MetadataMode.NONE)
        else:
            text = str(node)
        
        # 获取来源信息
        metadata = node.metadata if hasattr(node, 'metadata') else {}
        source_path = metadata.get('source_path', '未知来源')
        source_name = Path(source_path).stem if source_path and source_path != '未知来源' else source_path
        
        # 截断过长内容
        if len(text) > max_chars:
            text = text[:max_chars] + '...'
        
        # 章节 / chunk 定位信息（用于把引用溯源到具体 chunk）
        section = (
            metadata.get('parent_title')
            or metadata.get('chunk_section')
            or metadata.get('section')
            or ''
        )
        chunk_id = getattr(node, 'id_', None) or metadata.get('chunk_id', '')
        page = metadata.get('page_label') or metadata.get('page') or ''

        # 构建带编号与章节的上下文（编号供 LLM 用 [n] 角标引用）
        label = f"[{i+1}] {source_name}"
        if section:
            label += f" · {section}"
        context_texts.append(f"{label}\n{text}")

        sources_info.append({
            'index': i + 1,
            'source_path': source_path,
            'source_name': source_name,
            'section': section,
            'chunk_id': str(chunk_id) if chunk_id else '',
            'page': str(page) if page else '',
            'score': doc.score if hasattr(doc, 'score') else 0.0,
            'char_count': len(text),
            'snippet': text[:200],
        })
    
    context = "\n\n---\n\n".join(context_texts)
    return context, sources_info


def generate_answer_with_citation(query: str, retrieved_docs: list, llm=None, *, template=None, values=None) -> dict:
    """Generate with the same final evidence used by all citation consumers."""
    llm = llm or Settings.llm
    request = prepare_generation(query, retrieved_docs, llm, template=template, values=values)
    bundle = request.evidence
    if not bundle.entries:
        answer = '根据提供的文档无法回答该问题，未找到预算内可用的相关证据。'
    else:
        from pcb_rag.runtime import request_scope, run_stage
        with request_scope(float(os.getenv("RAG_REQUEST_TIMEOUT", "120"))):
            response = run_stage(
                "generation",
                model_complete,
                llm,
                request.prompt,
                system_prompt=request.system_prompt,
                user_prompt=request.user_prompt,
            )
        answer = response.text if hasattr(response, 'text') else str(response)
    verify_citations = env_bool("CITATION_VERIFY_ENABLED", True)
    auto_repair = env_bool("CITATION_AUTO_REPAIR", True)
    rewrite_contradictions = env_bool("CITATION_REWRITE_CONTRADICTIONS", False)
    verify_llm = llm if (verify_citations and env_bool("CITATION_VERIFY_LLM", False)) else None
    repaired_citations = []
    citation_summary = {}
    contradiction_rewritten = False
    if CITATION_ENABLED and verify_citations and bundle.entries:
        from pcb_rag.citation_verify import apply_citation_guard

        guard = apply_citation_guard(
            answer,
            bundle.entries,
            llm=llm,
            verify_llm=verify_llm,
            auto_repair=auto_repair,
            rewrite_contradictions=rewrite_contradictions,
        )
        answer = guard["answer"]
        repaired_citations = guard["repaired_citations"]
        citation_summary = guard["report"]["summary"]
        contradiction_rewritten = guard["contradiction_rewritten"]
        citations = bundle.citations(answer, verify=True, llm=verify_llm)
    else:
        citations = bundle.citations(answer) if CITATION_ENABLED else []
    return {
        'answer': answer, 'citations': citations,
        'invalid_citations': bundle.invalid_citations(answer),
        'citation_repairs': repaired_citations,
        'citation_verification': citation_summary,
        'contradiction_rewritten': contradiction_rewritten,
        'sources': [info['source_path'] for info in bundle.sources],
        'evidence_bundle': bundle,
        'context_info': {
            'doc_count': len(bundle.entries),
            'total_chars': sum(info['char_count'] for info in bundle.sources),
            'sources_detail': bundle.sources, 'budget': bundle.budget,
        },
    }


def format_answer_with_citations(result: dict, verbose: bool = False) -> str:
    """格式化带引用的答案输出。
    
    Args:
        result: generate_answer_with_citation 的返回结果
        verbose: 是否显示详细引用信息
        
    Returns:
        格式化后的答案字符串
    """
    output_parts = [result['answer']]
    
    if CITATION_ENABLED and result.get('citations'):
        # 筛选高置信度和中置信度的引用
        valid_citations = [c for c in result['citations'] if c.get('citation_valid') or c['confidence'] in ('high', 'medium')]
        
        if valid_citations:
            output_parts.append('\n\n📚 参考来源：')
            for cite in valid_citations[:5]:  # 最多显示5个
                confidence_marker = '✓' if cite['confidence'] == 'high' else '○'
                label = cite.get('source_name') or '未知来源'
                section = cite.get('section') or ''
                if section and section not in label:
                    label += f" · {section}"
                cite_index = cite.get('index') or 0
                prefix = f"[{cite_index}] " if cite_index else ""
                output_parts.append(f"  {confidence_marker} {prefix}{label}")
                if verbose and cite.get('matched_text'):
                    output_parts.append(f"      匹配: {cite['matched_text']}")
    
    return '\n'.join(output_parts)


# =============================================================================
# Self-RAG (自反思 RAG) 核心实现
# =============================================================================

def self_rag_evaluate(
    query: str,
    answer: str,
    retrieved_docs: list,
    llm=None,
) -> dict:
    """Self-RAG 自评估：让 LLM 评估自己的答案质量。
    
    Args:
        query: 用户原始查询
        answer: LLM 生成的答案
        retrieved_docs: 检索到的文档列表
        llm: LLM 实例
        
    Returns:
        评估结果字典，包含各维度评分和是否需要重新检索
    """
    if llm is None:
        llm = Settings.llm
    
    request = prepare_generation(query, retrieved_docs, llm, template=SELF_RAG_EVALUATE_PROMPT, values={"answer": answer})
    prompt = request.prompt

    try:
        response = model_complete(llm, prompt)
        response_text = response.text if hasattr(response, 'text') else str(response)
        
        # 解析 JSON 响应
        # 尝试提取 JSON 部分
        json_match = re.search(r'\{[^{}]*\}', response_text, re.DOTALL)
        if json_match:
            eval_result = json.loads(json_match.group())
        else:
            # 如果无法解析 JSON，返回默认评估
            eval_result = {
                "relevance": 3,
                "completeness": 3,
                "accuracy": 3,
                "sufficiency": 3,
                "overall": 3,
                "needs_more_retrieval": False,
                "retrieval_suggestion": "",
                "reason": "无法解析评估结果"
            }
        
        # 确保所有必要字段存在
        eval_result.setdefault("overall", 3)
        eval_result.setdefault("needs_more_retrieval", False)
        eval_result.setdefault("retrieval_suggestion", "")
        eval_result.setdefault("reason", "")
        
        return eval_result
        
    except Exception as e:
        if SELF_RAG_VERBOSE:
            print(f"[Self-RAG] 评估失败: {e}")
        return {
            "overall": 3,
            "needs_more_retrieval": False,
            "retrieval_suggestion": "",
            "reason": f"评估过程出错: {e}"
        }


def self_rag_generate_followup_query(
    query: str,
    answer: str,
    eval_result: dict,
    llm=None,
) -> str:
    """根据自评估结果生成补充检索的查询。
    
    Args:
        query: 原始查询
        answer: 当前答案
        eval_result: 自评估结果
        llm: LLM 实例
        
    Returns:
        新的检索查询字符串
    """
    if llm is None:
        llm = Settings.llm
    
    # 如果评估结果中有建议的查询，直接使用
    if eval_result.get("retrieval_suggestion"):
        suggestion = eval_result["retrieval_suggestion"].strip()
        if suggestion and len(suggestion) > 2:
            return suggestion
    
    # 否则使用 LLM 生成新查询
    missing_info = eval_result.get("reason", "信息不完整")
    
    prompt = SELF_RAG_REWRITE_PROMPT.format(
        query=query,
        answer=answer[:500],  # 截取部分答案
        missing_info=missing_info
    )
    
    try:
        response = model_complete(llm, prompt)
        new_query = response.text if hasattr(response, 'text') else str(response)
        new_query = new_query.strip()
        
        # 清理响应（去除可能的解释文本）
        lines = new_query.split('\n')
        new_query = lines[0].strip()
        
        if new_query and len(new_query) > 2:
            return new_query
        else:
            # 降级：使用原查询 + 补充关键词
            return f"{query} 详细 规范 标准"
            
    except Exception as e:
        if SELF_RAG_VERBOSE:
            print(f"[Self-RAG] 生成补充查询失败: {e}")
        return f"{query} 详细信息"


_AGENTIC_PLAN_PROMPT = """你是 PCB 领域的检索智能体。请判断当前已收集的资料是否足以回答用户问题，并决定下一步动作。

动作说明：
- ANSWER：资料已足够，可以作答
- SEARCH：资料不足，需要用一个新的检索查询继续检索

【用户问题】
{query}

【已收集的资料摘要】
{scratchpad}

请输出 JSON：
{{"sufficient": true, "action": "ANSWER", "next_query": "", "reason": "简要理由"}}

要求：
1. next_query 仅在 action 为 SEARCH 时填写，且必须是能补足缺失信息的新查询
2. 不要重复使用已经检索过的查询
3. 只输出 JSON，不要解释"""


def _agentic_scratchpad(docs: list, max_docs: int = 6, max_chars: int = 400) -> str:
    """把已收集的文档压缩成供充分性判断使用的摘要。"""
    if not docs:
        return "（暂无资料）"

    lines: list[str] = []
    for i, doc in enumerate(docs[:max_docs], 1):
        node = doc.node if hasattr(doc, "node") else doc
        try:
            text = node.get_content()
        except Exception:
            text = str(node)
        source = ""
        try:
            source = (node.metadata or {}).get("source_path", "")
        except Exception:
            source = ""
        text = " ".join((text or "").split())[:max_chars]
        lines.append(f"[{i}] {Path(source).stem if source else '未知来源'}：{text}")

    if len(docs) > max_docs:
        lines.append(f"...（另有 {len(docs) - max_docs} 条未展示）")

    return "\n".join(lines)


def _agentic_plan(query: str, docs: list, llm, used_queries: Optional[list] = None) -> dict:
    """判断检索是否充分，并给出下一步动作。失败时默认「已充分」（避免死循环）。"""
    default = {"sufficient": True, "action": "ANSWER", "next_query": "", "reason": "判断失败，按充分处理"}

    try:
        request = prepare_generation(query, docs, llm, template=_AGENTIC_PLAN_PROMPT.replace("{scratchpad}", "{context}"))
        response = model_complete(llm, request.prompt)
        text = response.text if hasattr(response, "text") else str(response)
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)

        match = re.search(r"\{.*?\}", text, re.DOTALL)
        if not match:
            return default
        data = json.loads(match.group())

        next_query = str(data.get("next_query") or "").strip()
        if used_queries and next_query in used_queries:
            next_query = ""

        sufficient = bool(data.get("sufficient"))
        action = str(data.get("action") or "").strip().upper()
        if action == "ANSWER":
            sufficient = True
        if action == "SEARCH" and not next_query:
            # 说要继续检索却没给查询，按充分处理
            sufficient = True

        return {
            "sufficient": sufficient,
            "action": action or ("ANSWER" if sufficient else "SEARCH"),
            "next_query": next_query,
            "reason": str(data.get("reason") or "")[:200],
        }
    except Exception:
        return default


def _self_rag_query_impl(
    query: str,
    retriever,
    llm=None,
    max_iterations: int = None,
    threshold: float = None,
    verbose: bool = None,
) -> dict:
    """Agentic RAG 主流程：检索 → 充分性判断 → 不足则改写重检（迭代）→ 生成答案 → 自评估。

    与旧版「评分器模式」的区别：旧实现只对答案打分、``max_iterations`` 被写死为 1，
    实际上从不重检索。现在把「检索不充分」作为继续迭代的信号：

    1. 用当前查询检索，与已有结果按 node_id 去重合并
    2. 让 LLM 判断已收集的资料是否足以作答，并给出下一步动作与补充查询
    3. 不充分则用补充查询继续检索，直到满足或达到 ``max_iterations`` 上限
    4. 基于全部收集到的资料生成最终答案，并做一次自评估（保留评分能力）

    Args:
        query: 用户查询
        retriever: 检索器实例
        llm: LLM 实例
        max_iterations: 最大迭代次数（默认使用 SELF_RAG_MAX_ITERATIONS）
        threshold: 质量阈值（默认使用配置，低于该分数视为需要继续检索）
        verbose: 是否显示详细过程（默认使用配置）

    Returns:
        包含最终答案、引用与迭代历史的结果字典
    """
    if llm is None:
        llm = Settings.llm
    if verbose is None:
        verbose = SELF_RAG_VERBOSE

    # 未启用时保持原行为：单轮检索 + 生成
    if not SELF_RAG_ENABLED:
        docs = retriever.retrieve(query)
        return generate_answer_with_citation(query, docs, llm)

    if max_iterations is None:
        max_iterations = max(1, int(SELF_RAG_MAX_ITERATIONS))
    max_iterations = min(max(1, int(max_iterations)), int(os.getenv("SELF_RAG_HARD_MAX_ITERATIONS", "5")))
    if threshold is None:
        threshold = SELF_RAG_THRESHOLD

    all_docs: list = []
    seen_ids: set = set()
    history: list[dict] = []
    used_queries: list[str] = [query]
    current_query = query

    def add_documents(new_docs) -> int:
        added = 0
        for doc in new_docs:
            node = doc.node if hasattr(doc, "node") else doc
            doc_id = getattr(node, "node_id", None) or getattr(node, "id_", None) or str(id(node))
            if doc_id in seen_ids:
                continue
            seen_ids.add(doc_id)
            all_docs.append(doc)
            added += 1
        return added

    if verbose:
        print(f"\n[Agentic-RAG] === 迭代检索开始（最多 {max_iterations} 轮）===")
        print(f"[Agentic-RAG] 初始查询: {query[:80]}")

    for iteration in range(1, max_iterations + 1):
        from pcb_rag.runtime import current_control
        if current_control():
            current_control().remaining()
        # ---- 1) 用当前查询检索 ----
        try:
            new_docs = retriever.retrieve(current_query)
        except Exception as e:
            if verbose:
                print(f"[Agentic-RAG] 第 {iteration} 轮检索失败: {e}")
            new_docs = []

        added = add_documents(new_docs)

        # ---- 2) 充分性判断与下一步动作 ----
        plan = _agentic_plan(query, all_docs, llm, used_queries) if all_docs else {
            "sufficient": False, "action": "SEARCH", "next_query": "", "reason": "尚未检索到资料"
        }
        sufficient = bool(plan.get("sufficient"))
        next_query = str(plan.get("next_query") or "").strip()

        history.append({
            "iteration": iteration,
            "query_used": current_query,
            "docs_retrieved": len(new_docs),
            "docs_added": added,
            "docs_total": len(all_docs),
            "sufficient": sufficient,
            "reason": plan.get("reason", ""),
        })

        if verbose:
            print(f"[Agentic-RAG] 第 {iteration} 轮: 新增 {added} 条, 累计 {len(all_docs)} 条, "
                  f"充分={sufficient} ({plan.get('reason', '')[:60]})")

        if sufficient or iteration >= max_iterations:
            break
        if not next_query or next_query in used_queries:
            break

        current_query = next_query
        used_queries.append(next_query)
        if verbose:
            print(f"[Agentic-RAG] 补充查询: {current_query[:80]}")

    def generate_and_evaluate():
        from pcb_rag.citation_verify import verify_answer_citations

        result = generate_answer_with_citation(query, all_docs, llm)
        evaluation = self_rag_evaluate(query, result["answer"], result["evidence_bundle"].nodes, llm)
        score = float(evaluation.get("overall", 0) or 0)
        # 确定性工程引文核验联动：数值/比较符/标准版本矛盾不靠 LLM 盲打分放过
        if result["evidence_bundle"].entries:
            cite_report = verify_answer_citations(result["answer"], result["evidence_bundle"].entries, llm=None)
            evaluation["citation_verification"] = cite_report["summary"]
            contradicted = [c for c in cite_report["claims"] if c["support_status"] == "contradicted"]
            if contradicted:
                score = min(score, 2.0)
                evaluation["overall"] = score
                evaluation["needs_more_retrieval"] = True
                reasons = "; ".join(c["reason"] for c in contradicted[:3])
                evaluation["reason"] = (str(evaluation.get("reason") or "") + f" [引文矛盾: {reasons}]").strip()
                if not evaluation.get("retrieval_suggestion"):
                    evaluation["retrieval_suggestion"] = f"{query} {contradicted[0]['claim'][:60]}"
        history.append({
            "iteration": len(history) + 1,
            "phase": "evaluate",
            "evaluation": evaluation,
        })
        return result, evaluation, score

    final_result, eval_result, final_score = generate_and_evaluate()
    while final_score < float(threshold) and len(used_queries) < max_iterations:
        next_query = self_rag_generate_followup_query(query, final_result["answer"], eval_result, llm).strip()
        if not next_query or next_query in used_queries:
            break
        used_queries.append(next_query)
        if verbose:
            print(f"[Agentic-RAG] 自评分不足，补充查询: {next_query[:80]}")
        try:
            new_docs = retriever.retrieve(next_query)
        except Exception as e:
            if verbose:
                print(f"[Agentic-RAG] 阈值补充检索失败: {e}")
            new_docs = []
        added = add_documents(new_docs)
        history.append({
            "iteration": len(used_queries),
            "phase": "threshold_retrieval",
            "query_used": next_query,
            "docs_retrieved": len(new_docs),
            "docs_added": added,
            "docs_total": len(all_docs),
            "reason": str(eval_result.get("reason", ""))[:200],
        })
        if not added:
            break
        final_result, eval_result, final_score = generate_and_evaluate()

    if verbose:
        print(f"[Agentic-RAG] 最终自评分: {final_score}/5 (阈值 {threshold})")

    final_result["self_rag_info"] = {
        "enabled": True,
        "mode": "iterative",
        "iterations": len(used_queries),
        "final_score": final_score,
        "threshold": float(threshold),
        "history": history,
        "queries_used": used_queries,
        "evaluation": eval_result,
    }

    # 为评估流程提供检索结果（不影响线上展示）
    final_result["retrieved_docs"] = all_docs
    retrieved_ids: list[str] = []
    for doc in all_docs:
        try:
            node = doc.node if hasattr(doc, "node") else doc
            nid = getattr(node, "node_id", None) or getattr(node, "id_", None) or getattr(node, "id", None)
            if isinstance(nid, str) and nid:
                retrieved_ids.append(nid)
        except Exception:
            pass
    final_result["retrieved_node_ids"] = retrieved_ids

    return final_result


def self_rag_query(*args, **kwargs):
    from pcb_rag.runtime import request_scope
    with request_scope(float(os.getenv("RAG_REQUEST_TIMEOUT", "120"))):
        return _self_rag_query_impl(*args, **kwargs)


def format_self_rag_result(result: dict, show_history: bool = False) -> str:
    """格式化 Self-RAG 结果输出。
    
    Args:
        result: self_rag_query 的返回结果
        show_history: 是否显示迭代历史
        
    Returns:
        格式化后的字符串
    """
    output_parts = []
    
    # 主答案
    output_parts.append(format_answer_with_citations(result))
    
    # Self-RAG 信息
    self_rag_info = result.get('self_rag_info', {})
    if self_rag_info.get('enabled'):
        output_parts.append("\n\n🔄 Self-RAG 自反思：")
        output_parts.append(f"   迭代次数: {self_rag_info.get('iterations', 1)}")
        output_parts.append(f"   最终评分: {self_rag_info.get('final_score', 'N/A')}/5")
        
        if show_history and self_rag_info.get('history'):
            output_parts.append("\n   迭代历史:")
            for record in self_rag_info['history']:
                eval_info = record.get('evaluation', {})
                output_parts.append(
                    f"   [{record['iteration']}] 查询: {record['query_used'][:40]}... "
                    f"| 文档: {record['docs_retrieved']} | 评分: {eval_info.get('overall', 'N/A')}"
                )
    
    return '\n'.join(output_parts)


# =============================================================================
# 查询意图理解与分类系统
# =============================================================================
QUERY_ROUTING_ENABLED = env_bool("QUERY_ROUTING_ENABLED", True)

# 查询类型配置：不同类型查询使用不同检索策略
QUERY_TYPES = {
    "definition": {  # 定义类：什么是XXX
        "patterns": ["什么是", "定义", "含义", "概念", "是什么", "指的是", "meaning", "definition"],
        "keywords": [],
        "strategy": {"vector_weight": 0.6, "bm25_weight": 0.4, "num_queries": 4},
        "description": "定义类查询，需要语义理解"
    },
    "procedure": {  # 流程类：如何做XXX
        "patterns": ["如何", "怎么", "怎样", "步骤", "方法", "流程", "过程", "工艺", "how to", "process"],
        "keywords": ["制造", "生产", "加工", "组装", "焊接", "蚀刻", "电镀", "钻孔"],
        "strategy": {"vector_weight": 0.5, "bm25_weight": 0.5, "num_queries": 5},
        "description": "流程类查询，平衡语义和关键词"
    },
    "specification": {  # 规格类：XXX的参数/标准
        "patterns": ["参数", "规格", "标准", "要求", "规定", "指标", "公差", "尺寸", "厚度", "宽度"],
        "keywords": ["mm", "mil", "oz", "μm", "ohm", "Ω", "层", "孔径"],
        "strategy": {"vector_weight": 0.3, "bm25_weight": 0.7, "num_queries": 4},
        "description": "规格类查询，精确匹配优先"
    },
    "comparison": {  # 对比类：A和B的区别
        "patterns": ["区别", "对比", "差异", "不同", "比较", "优缺点", "选择", "vs", "versus", "difference"],
        "keywords": [],
        "strategy": {"vector_weight": 0.55, "bm25_weight": 0.45, "num_queries": 5},
        "description": "对比类查询，需要理解多个概念"
    },
    "troubleshoot": {  # 故障类：为什么会XXX
        "patterns": ["为什么", "原因", "故障", "问题", "失败", "缺陷", "不良", "异常", "why", "cause", "failure"],
        "keywords": ["分层", "起泡", "短路", "断路", "翘曲", "偏移", "漏铜"],
        "strategy": {"vector_weight": 0.5, "bm25_weight": 0.5, "num_queries": 5},
        "description": "故障类查询，需要理解因果关系"
    },
    "standard": {  # 标准类：查询特定标准
        "patterns": [],
        "keywords": ["GB", "GB/T", "IPC", "JEDEC", "MIL", "ISO", "标准", "规范"],
        "regex": [r"GB[/T]*[-\s]*\d+", r"IPC[-\s]*\d+", r"JEDEC", r"MIL[-\s]*STD", r"ISO[-\s]*\d+"],
        "strategy": {"vector_weight": 0.25, "bm25_weight": 0.75, "num_queries": 3},
        "description": "标准类查询，精确匹配标准号"
    },
    "material": {  # 材料类：查询材料特性
        "patterns": ["材料", "基材", "介质", "铜箔", "树脂", "玻纤", "覆铜板"],
        "keywords": ["FR-4", "FR4", "CEM", "高频", "PTFE", "PI", "聚酰亚胺", "Tg", "Dk", "Df", "CTI"],
        "strategy": {"vector_weight": 0.4, "bm25_weight": 0.6, "num_queries": 4},
        "description": "材料类查询，需要匹配专业术语"
    },
    "test": {  # 测试类：测试方法和标准
        "patterns": ["测试", "试验", "检验", "检测", "验证", "test", "inspection"],
        "keywords": ["AOI", "X-ray", "飞针", "ICT", "FCT", "可靠性", "耐热", "剥离强度"],
        "strategy": {"vector_weight": 0.4, "bm25_weight": 0.6, "num_queries": 4},
        "description": "测试类查询，需要匹配测试方法"
    },
    "eda_operation": {  # EDA操作类：软件操作步骤
        "patterns": ["命令", "菜单", "操作", "设置", "配置", "面板", "对话框", "按钮", "选项"],
        "keywords": ["Altium", "Cadence", "Allegro", "OrCAD", "KiCad", "PADS", "AD", "PCB Editor",
                     "原理图", "封装", "网表", "布线", "布局", "DRC", "BOM"],
        "strategy": {"vector_weight": 0.35, "bm25_weight": 0.65, "num_queries": 4},
        "description": "EDA操作类查询，精确匹配软件命令和术语"
    }
}


def _classify_query(query: str) -> str:
    """智能分类查询意图，返回最匹配的查询类型。

    分类优先级：
    1. 正则匹配（标准号等精确模式）
    2. 关键词匹配（专业术语）
    3. 模式匹配（疑问词等）
    4. 默认为 general

    Returns:
        查询类型字符串
    """
    if not query:
        return "general"

    q = query.strip()
    q_lower = q.lower()

    # 记录各类型的匹配分数
    type_scores: dict[str, float] = {}

    for qtype, config in QUERY_TYPES.items():
        score = 0.0

        # 1. 正则匹配（最高优先级）
        if "regex" in config:
            for pattern in config["regex"]:
                if re.search(pattern, q, re.I):
                    score += 10.0
                    break

        # 2. 关键词匹配
        for kw in config.get("keywords", []):
            kw_lower = kw.lower()
            if kw_lower in q_lower or kw in q:
                score += 3.0
                # 完全匹配额外加分
                if re.search(rf"\b{re.escape(kw)}\b", q, re.I):
                    score += 1.0

        # 3. 模式匹配
        for pattern in config.get("patterns", []):
            if pattern.lower() in q_lower or pattern in q:
                score += 2.0
                # 开头匹配额外加分
                if q_lower.startswith(pattern.lower()) or q.startswith(pattern):
                    score += 1.0

        if score > 0:
            type_scores[qtype] = score

    # 选择得分最高的类型
    if type_scores:
        best_type = max(type_scores.items(), key=lambda x: x[1])
        if best_type[1] >= 2.0:  # 阈值：至少匹配一个模式
            return best_type[0]

    # 补充规则：数值规格查询
    if re.search(r"(?<![a-zA-Z0-9])\d+(?:\.\d+)?\s*(?:mm|mil|oz|ohm|μm|um|Ω|层)", q, re.I):
        return "specification"

    # 补充规则：长句倾向语义理解
    if len(q) > 35 or q.count("，") > 2:
        return "definition"

    # 补充规则：短查询且包含专业术语
    if len(q) < 15 and any(term in q_lower for term in _PCB_TERMS):
        return "specification"

    return "general"


def _get_query_strategy(query_type: str) -> dict:
    """根据查询类型返回完整的检索策略配置。

    Returns:
        包含 vector_weight, bm25_weight, num_queries, description 的字典
    """
    if query_type in QUERY_TYPES:
        config = QUERY_TYPES[query_type]
        return {
            "type": query_type,
            "vector_weight": config["strategy"]["vector_weight"],
            "bm25_weight": config["strategy"]["bm25_weight"],
            "num_queries": config["strategy"]["num_queries"],
            "description": config.get("description", "")
        }

    # 默认 general 策略
    return {
        "type": "general",
        "vector_weight": float(FUSION_WEIGHTS[0]),
        "bm25_weight": float(FUSION_WEIGHTS[1]),
        "num_queries": FUSION_NUM_QUERIES,
        "description": "通用查询，平衡检索"
    }


def _get_retrieval_weights(query_type: str) -> tuple[float, float]:
    """根据查询类型返回检索权重 (向量权重, BM25权重)。"""
    strategy = _get_query_strategy(query_type)
    return (strategy["vector_weight"], strategy["bm25_weight"])


# =============================================================================
# 查询理解升级（Phase 4）
#   - understand_query : 统一入口，输出类型 / 权重 / 是否分解 / 是否 step-back
#   - decompose_query  : 复合问题拆成子问题，缓解多跳问题召回不足
#   - step_back_query  : 过于具体的问题抽象为上位问题，补充背景知识
#
# 设计原则：规则优先，仅在必要时调用 LLM，避免每次请求都增加一次 LLM 延迟。
# =============================================================================

# rule = 纯规则（与原行为一致）；llm = 始终调 LLM；hybrid = 规则落到 general 时才调 LLM
QUERY_UNDERSTANDING_MODE = os.getenv("QUERY_UNDERSTANDING_MODE", "hybrid").strip().lower()
QUERY_DECOMPOSE_ENABLED = env_bool("QUERY_DECOMPOSE_ENABLED", True)
QUERY_STEP_BACK_ENABLED = env_bool("QUERY_STEP_BACK_ENABLED", True)
DECOMPOSE_MAX_SUB_QUERIES = int(os.getenv("DECOMPOSE_MAX_SUB_QUERIES", "3"))
# Step-back 路由在 RRF 融合中的权重系数（相对原始向量权重）
STEPBACK_ROUTE_WEIGHT = float(os.getenv("STEPBACK_ROUTE_WEIGHT", "0.7"))

# 复合问题的启发式标记（出现 2 个及以上视为复合问题）
_CLAUSE_MARKERS = (
    "以及", "同时", "分别", "各自", "对比", "区别", "差异",
    "还有", "另外", "并且", "以及", "和", "与", "或",
)

# 「过于具体」的启发式标记（标准号 / 条款号 / 数值，适合 step-back）
_SPECIFIC_PATTERNS = (
    r"(?:GB|IPC|SJ|ISO|JEDEC|MIL)[/\-T]*\s*\d",
    r"\d+(?:\.\d+){1,3}\s*(?:条|节|款|章)",
    r"第\s*[\d\.]+\s*(?:条|节|款|章)",
)


def _looks_composite(query: str) -> bool:
    """启发式判断问题是否为复合问题（含多个并列 / 对比意图）。"""
    if not query or len(query) < 12:
        return False
    hits = sum(1 for m in _CLAUSE_MARKERS if m in query)
    if hits >= 2:
        return True
    if query.count("？") + query.count("?") >= 2:
        return True
    if query.count("；") + query.count(";") >= 1:
        return True
    return False


def _looks_specific(query: str) -> bool:
    """启发式判断问题是否过于具体（含标准号 / 条款号），适合 step-back。"""
    if not query:
        return False
    return any(re.search(p, query, re.I) for p in _SPECIFIC_PATTERNS)


_DECOMPOSE_PROMPT = """你是 PCB 领域的检索助手。请判断下面的问题是否包含多个需要分别检索的子问题。

规则：
1. 如果只有一个问题，只输出一行：NONE
2. 如果包含多个子问题，每行输出一个子问题（最多 {max_sub} 个），不要编号、不要解释
3. 每个子问题都要能独立检索，省略的主语要补全

问题：{query}

输出："""


def decompose_query(
    query: str,
    llm=None,
    max_sub: int = DECOMPOSE_MAX_SUB_QUERIES,
) -> list[str]:
    """把复合问题拆成子问题；单一问题或调用失败时返回空列表。"""
    if not QUERY_DECOMPOSE_ENABLED or not query:
        return []
    if not _looks_composite(query):
        return []

    try:
        if llm is None:
            llm = Settings.llm
        response = model_complete(llm, _DECOMPOSE_PROMPT.format(query=query, max_sub=max_sub))
        text = response.text if hasattr(response, "text") else str(response)
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

        subs: list[str] = []
        for raw_line in text.splitlines():
            line = re.sub(r"^[\d\.\-\*\s、）)]+", "", raw_line.strip()).strip()
            if not line or line.upper() == "NONE":
                continue
            if len(line) < 4 or line == query:
                continue
            if line not in subs:
                subs.append(line)
        return subs[: max(1, int(max_sub))]
    except Exception as e:
        print(f"[Decompose] 查询分解失败，跳过: {e}")
        return []


_STEPBACK_PROMPT = """你是 PCB 领域的技术专家。用户提出了一个很具体的问题，请把它抽象成一个更上位、更通用的问题，用于检索背景知识。

要求：
1. 只输出一个上位问题，不要解释
2. 保留核心主题，去掉具体标准号 / 条款号 / 数值
3. 上位问题应指向该类知识的通用要求或原理

原始问题：{query}

上位问题："""


def step_back_query(query: str, llm=None) -> str:
    """生成上位问题用于补充背景知识；不适用或失败时返回空字符串。"""
    if not QUERY_STEP_BACK_ENABLED or not query:
        return ""
    if not _looks_specific(query):
        return ""

    try:
        if llm is None:
            llm = Settings.llm
        response = model_complete(llm, _STEPBACK_PROMPT.format(query=query))
        text = response.text if hasattr(response, "text") else str(response)
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
        text = text.splitlines()[0].strip() if text else ""
        if not text or text == query or len(text) < 6:
            return ""
        return text
    except Exception as e:
        print(f"[StepBack] 生成上位问题失败，跳过: {e}")
        return ""


_UNDERSTAND_PROMPT = """你是 PCB 领域检索系统的查询理解模块。请分析用户问题并输出 JSON。

可选查询类型：definition, procedure, specification, comparison, troubleshoot, standard, material, test, eda_operation, general

JSON 字段：
- type: 上述类型之一
- need_decompose: 是否包含多个需要分别检索的子问题（true/false）
- need_step_back: 问题是否过于具体、需要补充背景知识（true/false）

只输出 JSON，不要解释。

问题：{query}

JSON："""


def _understand_with_llm(query: str, llm=None) -> Optional[dict]:
    """用 LLM 做意图识别，失败返回 None（调用方回退到规则结果）。"""
    try:
        if llm is None:
            llm = Settings.llm
        response = model_complete(llm, _UNDERSTAND_PROMPT.format(query=query))
        text = response.text if hasattr(response, "text") else str(response)
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)

        match = re.search(r"\{.*?\}", text, re.DOTALL)
        if not match:
            return None
        data = json.loads(match.group())

        qtype = str(data.get("type", "")).strip().lower()
        if qtype != "general" and qtype not in QUERY_TYPES:
            return None
        return {
            "type": qtype,
            "need_decompose": bool(data.get("need_decompose")),
            "need_step_back": bool(data.get("need_step_back")),
        }
    except Exception:
        return None


def understand_query(query: str, llm=None) -> dict:
    """统一的查询理解入口，返回检索策略所需的全部信息。

    ``QUERY_UNDERSTANDING_MODE``：
      - ``rule``   : 仅规则（与旧行为一致，零额外延迟）
      - ``llm``    : 始终调用 LLM 做意图识别
      - ``hybrid`` : 规则优先，规则落到 ``general`` 时才调用 LLM（默认）
    """
    query_type = _classify_query(query)
    need_decompose = _looks_composite(query)
    need_step_back = _looks_specific(query)

    mode = QUERY_UNDERSTANDING_MODE
    if mode == "llm" or (mode == "hybrid" and query_type == "general"):
        llm_result = _understand_with_llm(query, llm)
        if llm_result:
            if llm_result["type"]:
                query_type = llm_result["type"]
            need_decompose = need_decompose or llm_result["need_decompose"]
            need_step_back = need_step_back or llm_result["need_step_back"]

    strategy = _get_query_strategy(query_type)
    return {
        "type": query_type,
        "description": strategy.get("description", ""),
        "vector_weight": strategy["vector_weight"],
        "bm25_weight": strategy["bm25_weight"],
        "num_queries": strategy["num_queries"],
        "need_decompose": bool(need_decompose and QUERY_DECOMPOSE_ENABLED),
        "need_step_back": bool(need_step_back and QUERY_STEP_BACK_ENABLED),
    }


# =============================================================================
# ColBERT-style Late Interaction Reranker (Phase 3.1)
# =============================================================================


class ColBERTReranker:
    """ColBERT 风格的细粒度交互重排器。

    实现 Late Interaction 机制：
    1. 将 query 和 document 分别编码为 token-level embeddings
    2. 计算 MaxSim：每个 query token 与所有 doc tokens 的最大相似度
    3. 汇总所有 query tokens 的 MaxSim 得到最终得分

    这比传统 cross-encoder 更高效，同时保留了细粒度语义交互能力。
    """

    def __init__(
        self,
        model_name: str = COLBERT_MODEL,
        max_length: int = COLBERT_MAX_LENGTH,
        batch_size: int = COLBERT_BATCH_SIZE,
        device: str = "auto",
    ):
        self.model_name = model_name
        self.max_length = max_length
        self.batch_size = batch_size

        import torch

        # 选择设备
        if device == "cuda":
            self._device = torch.device("cuda")
        elif device == "cpu":
            self._device = torch.device("cpu")
        else:
            self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self._model = None
        self._tokenizer = None
        self._initialized = False

    def _lazy_init(self):
        """延迟加载模型，避免启动时内存占用过高。"""
        if self._initialized:
            return

        # 架构校验：必须是 late-interaction 模型，否则 MaxSim 计算没有意义
        if "colbert" not in (self.model_name or "").lower():
            raise ValueError(
                f"ColBERTReranker 需要 late-interaction 模型，当前配置为 '{self.model_name}'。"
                "\n- 推荐改用 RERANK_BACKEND=api（无需本地显存）或 hf"
                "\n- 或提供真正的 ColBERT 模型，例如 jinaai/jina-colbert-v2、colbert-ir/colbertv2.0"
            )

        from transformers import AutoModel, AutoTokenizer
        from huggingface_hub import model_info
        from huggingface_hub.utils import HfHubHTTPError, RepositoryNotFoundError

        print(f"[ColBERT] 加载模型: {self.model_name}")
        
        # 尝试验证模型是否存在
        try:
            model_info(self.model_name)
        except (HfHubHTTPError, RepositoryNotFoundError) as e:
            error_msg = f"模型 '{self.model_name}' 不存在或无法访问。\n"
            error_msg += "\n推荐的 ColBERT 模型：\n"
            error_msg += "  - jinaai/jina-colbert-v2\n"
            error_msg += "  - colbert-ir/colbertv2.0\n"
            error_msg += "\n普通 cross-encoder 请改用 RERANK_BACKEND=api 或 hf"
            raise ValueError(error_msg) from e
        
        try:
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.model_name, trust_remote_code=True
            )
            self._model = AutoModel.from_pretrained(
                self.model_name, trust_remote_code=True
            )
            self._model.eval()
            self._model.to(self._device)
            self._initialized = True
            print(f"[ColBERT] 模型加载完成，device={self._device}")
        except Exception as e:
            error_msg = f"加载模型 '{self.model_name}' 失败: {e}\n"
            error_msg += "请确认 ColBERT 模型名称和权重兼容性；普通 cross-encoder 请改用 RERANK_BACKEND=api 或 hf"
            raise RuntimeError(error_msg) from e

    def _encode(self, texts: list[str]) -> tuple["torch.Tensor", "torch.Tensor"]:
        """编码文本为 token-level embeddings，并返回对应 attention mask。"""
        import torch

        self._lazy_init()

        all_embeddings = []
        all_masks = []
        for i in range(0, len(texts), self.batch_size):
            batch_texts = texts[i:i + self.batch_size]
            inputs = self._tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            attention_mask = inputs["attention_mask"]
            inputs = {k: v.to(self._device) for k, v in inputs.items()}

            with torch.no_grad():
                outputs = self._model(**inputs)
                token_embeddings = outputs.last_hidden_state
                token_embeddings = torch.nn.functional.normalize(token_embeddings, p=2, dim=-1)
                all_embeddings.append(token_embeddings.cpu())
                all_masks.append(attention_mask.cpu())

        return torch.cat(all_embeddings, dim=0), torch.cat(all_masks, dim=0)

    def _maxsim_score(
        self,
        query_emb: "torch.Tensor",
        doc_emb: "torch.Tensor",
        query_mask: Optional["torch.Tensor"] = None,
        doc_mask: Optional["torch.Tensor"] = None,
    ) -> float:
        """计算排除 padding 后的 ColBERT MaxSim 得分。"""
        import torch

        if query_mask is not None and not query_mask.bool().any():
            return 0.0
        if doc_mask is not None and not doc_mask.bool().any():
            return 0.0

        sim_matrix = torch.mm(query_emb, doc_emb.T)
        if doc_mask is not None:
            sim_matrix = sim_matrix.masked_fill(
                ~doc_mask.bool().unsqueeze(0), torch.finfo(sim_matrix.dtype).min
            )
        if query_mask is not None:
            sim_matrix = sim_matrix[query_mask.bool()]
        if not sim_matrix.numel():
            return 0.0

        max_sim_per_query = sim_matrix.max(dim=1).values
        return max_sim_per_query.sum().item()

    def rerank(
        self,
        query: str,
        candidates: list[tuple[str, Any]],
    ) -> list[tuple[str, Any, float]]:
        """对候选文档进行 ColBERT 重排。

        Args:
            query: 查询字符串
            candidates: [(doc_id, doc_content/node), ...] 候选列表

        Returns:
            [(doc_id, doc_content/node, score), ...] 按得分降序排列
        """
        if not candidates:
            return []

        # 提取文档文本
        doc_texts = []
        for _, content in candidates:
            if isinstance(content, str):
                doc_texts.append(content)
            elif hasattr(content, "text"):
                doc_texts.append(content.text)
            elif hasattr(content, "get_content"):
                doc_texts.append(content.get_content())
            else:
                doc_texts.append(str(content))

        query_embeddings, query_mask = self._encode([query])
        query_emb = query_embeddings[0]
        doc_embs, doc_masks = self._encode(doc_texts)

        results = []
        for i, (doc_id, content) in enumerate(candidates):
            score = self._maxsim_score(
                query_emb,
                doc_embs[i],
                query_mask=query_mask[0],
                doc_mask=doc_masks[i],
            )
            results.append((doc_id, content, score))

        # 按得分降序排列
        results.sort(key=lambda x: x[2], reverse=True)
        return results


class MultiPathRetriever:
    """多路召回 + 细粒度交互 检索器 (Phase 3.1)

    实现思路：
    1. 多路召回：同时使用向量检索（Dense）和词法检索（Sparse/BM25）
    2. RRF 融合：使用 Reciprocal Rank Fusion 合并多路结果
    3. ColBERT 细粒度重排：使用 Late Interaction 对候选进行精排

    优点：
    - Dense 检索：语义理解强，处理同义词/近义词
    - Sparse 检索：精确匹配强，处理专业术语/标准号
    - ColBERT 重排：细粒度语义交互，提升排序质量
    """

    def __init__(
        self,
        dense_retriever: BaseRetriever,
        sparse_retriever: Optional["LocalBM25Retriever"] = None,
        colbert_reranker: Optional[ColBERTReranker] = None,
        dense_top_k: int = MULTIPATH_DENSE_TOP_K,
        sparse_top_k: int = MULTIPATH_SPARSE_TOP_K,
        rerank_candidates: int = MULTIPATH_RERANK_CANDIDATES,
        rrf_k: int = MULTIPATH_RRF_K,
        enable_colbert: bool = COLBERT_RERANK_ENABLED,
        dense_weight: float = 1.0,
        sparse_weight: float = 1.0,
    ):
        self.dense_retriever = dense_retriever
        self.sparse_retriever = sparse_retriever
        self.colbert_reranker = colbert_reranker
        self.dense_top_k = dense_top_k
        self.sparse_top_k = sparse_top_k
        self.rerank_candidates = rerank_candidates
        self.rrf_k = rrf_k
        self.dense_weight = float(dense_weight)
        self.sparse_weight = float(sparse_weight)
        self.last_score_kind = "rrf"
        self.enable_colbert = enable_colbert and colbert_reranker is not None

    def _rrf_fuse(
        self,
        dense_results: list[NodeWithScore],
        sparse_results: list[NodeWithScore],
    ) -> list[tuple[str, NodeWithScore, float]]:
        """Reciprocal Rank Fusion 融合多路召回结果。

        RRF 公式：score(d) = Σ weight / (k + rank(d))
        其中 k 是平滑参数（默认 60），rank 是文档在各路召回中的排名。

        Args:
            dense_results: 向量检索结果
            sparse_results: BM25 检索结果

        Returns:
            [(node_id, node, rrf_score), ...] 按 RRF 得分降序排列
        """
        k = self.rrf_k
        scores: dict[str, float] = {}
        node_map: dict[str, NodeWithScore] = {}

        # Dense 结果
        for rank, node in enumerate(dense_results):
            node_id = node.node.id_ or str(rank)
            scores[node_id] = scores.get(node_id, 0) + self.dense_weight / (k + rank + 1)
            if node_id not in node_map:
                node_map[node_id] = node

        # Sparse 结果
        for rank, node in enumerate(sparse_results):
            node_id = node.node.id_ or f"sparse_{rank}"
            scores[node_id] = scores.get(node_id, 0) + self.sparse_weight / (k + rank + 1)
            if node_id not in node_map:
                node_map[node_id] = node

        # 按 RRF 得分排序
        sorted_ids = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)
        results = [(nid, node_map[nid], scores[nid]) for nid in sorted_ids]

        return results

    def retrieve(
        self,
        query: str,
        top_k: int = 10,
        expand_queries: Optional[list[str]] = None,
        sparse_expand_queries: Optional[list[str]] = None,
    ) -> list[NodeWithScore]:
        """执行多路召回 + 融合 + 重排。

        Args:
            query: 原始查询
            top_k: 最终返回的文档数
            expand_queries: Dense 扩展查询列表
            sparse_expand_queries: Sparse 扩展查询列表；缺省时与 Dense 相同

        Returns:
            排序后的 NodeWithScore 列表
        """
        dense_queries = expand_queries if expand_queries else [query]
        sparse_queries = sparse_expand_queries if sparse_expand_queries is not None else dense_queries
        dense_runs: list[list[NodeWithScore]] = []
        sparse_runs: list[list[NodeWithScore]] = []

        for value in dense_queries:
            try:
                dense_results = self.dense_retriever._retrieve(QueryBundle(query_str=value))
                dense_runs.append(dense_results[: self.dense_top_k])
            except Exception as e:
                print(f"[MultiPath] Dense 检索失败: {e}")

        if self.sparse_retriever is not None:
            for value in sparse_queries:
                try:
                    sparse_results = self.sparse_retriever._retrieve(QueryBundle(query_str=value))
                    sparse_runs.append(sparse_results[: self.sparse_top_k])
                except Exception as e:
                    print(f"[MultiPath] Sparse 检索失败: {e}")

        unique_dense = fusion.merge_scored_runs(dense_runs)
        # BM25 原始分跨查询不可比（长查询分更高），按名次合并
        unique_sparse = fusion.rrf_merge_runs(sparse_runs, rrf_k=self.rrf_k)

        if unique_sparse:
            self.last_score_kind = "rrf"
            fused = self._rrf_fuse(unique_dense, unique_sparse)
        else:
            self.last_score_kind = "vector"
            fused = [(n.node.id_ or str(i), n, n.score or 0.0) for i, n in enumerate(unique_dense)]

        candidates = fused[: self.rerank_candidates]

        if self.enable_colbert and self.colbert_reranker is not None and candidates:
            print(f"[MultiPath] ColBERT 重排 {len(candidates)} 个候选...")
            try:
                rerank_input = [
                    (nid, node.node.get_content(metadata_mode=MetadataMode.NONE))
                    for nid, node, _ in candidates
                ]
                reranked = self.colbert_reranker.rerank(query, rerank_input)

                nid_to_node = {nid: node for nid, node, _ in candidates}
                results: list[NodeWithScore] = []
                for nid, _, score in reranked[:top_k]:
                    if nid in nid_to_node:
                        node = nid_to_node[nid]
                        node.score = score
                        results.append(node)
                self.last_score_kind = "rerank"
                return results
            except Exception as e:
                print(f"[MultiPath] ColBERT 重排失败: {e}, 回退到 RRF 结果")

        results: list[NodeWithScore] = []
        for nid, node, score in candidates[:top_k]:
            node.score = score
            results.append(node)

        return results


# ============================================================
# 层次化 Chunk 扩展策略 (Group + Expand)
# ============================================================

def expand_chunks_with_context(nodes, index, expand_neighbors=1, expand_parent=True, group_by_doc=False):
    from pcb_rag.sources import expand_sources, fetch_source_nodes
    from pcb_rag.retrieval import get_pipeline
    pipeline = get_pipeline()
    state = dict(pipeline.state)
    fetch = (lambda ids: pipeline._fetch(ids, state)) if state.get("source_nodes") is not None else (lambda ids: fetch_source_nodes(index.storage_context.vector_store, ids))
    return expand_sources(nodes, fetch, neighbors=expand_neighbors, parents=expand_parent,
                          allowed=lambda items: filter_nodes(items, current_principal()))


def group_chunks_by_document(
    nodes: list[NodeWithScore],
) -> dict[str, list[NodeWithScore]]:
    """按文档分组 chunks。
    
    Args:
        nodes: 检索结果
    
    Returns:
        {doc_id: [nodes...]} 映射
    """
    groups = {}
    for node in nodes:
        doc_id = node.node.metadata.get('doc_node_id') or node.node.metadata.get('source_path', 'unknown')
        if doc_id not in groups:
            groups[doc_id] = []
        groups[doc_id].append(node)
    
    # 每组内按 chunk_index 排序
    for doc_id in groups:
        groups[doc_id].sort(key=lambda n: n.node.metadata.get('chunk_index', 0))
    
    return groups


def format_grouped_context(
    groups: dict[str, list[NodeWithScore]],
    max_chunks_per_doc: int = 5,
) -> str:
    """格式化分组后的上下文，便于 LLM 理解。
    
    Args:
        groups: 按文档分组的 chunks
        max_chunks_per_doc: 每个文档最多取多少个 chunks
    
    Returns:
        格式化的上下文字符串
    """
    parts = []
    
    for doc_id, nodes in groups.items():
        # 获取文档标题
        if nodes:
            source_path = nodes[0].node.metadata.get('source_path', doc_id)
            doc_title = source_path.rsplit('/', 1)[-1].rsplit('.', 1)[0] if source_path else doc_id
        else:
            doc_title = doc_id
        
        parts.append(f"【文档：{doc_title}】")
        
        # 取前 N 个 chunks
        for i, node in enumerate(nodes[:max_chunks_per_doc]):
            chunk_idx = node.node.metadata.get('chunk_index', i)
            section = node.node.metadata.get('section_num', '')
            section_title = node.node.metadata.get('section_title', '')
            
            if section and section_title:
                parts.append(f"[{section} {section_title}]")
            elif chunk_idx is not None:
                parts.append(f"[段落 {chunk_idx + 1}]")
            
            # 标记是否为扩展的上下文
            if node.node.metadata.get('is_context_expansion'):
                parts.append(f"（上下文）{node.node.get_content()}")
            else:
                parts.append(node.node.get_content())
            parts.append("")  # 空行分隔
        
        if len(nodes) > max_chunks_per_doc:
            parts.append(f"... (还有 {len(nodes) - max_chunks_per_doc} 个相关段落)")
        
        parts.append("")  # 文档间分隔
    
    return "\n".join(parts)


def _try_build_colbert_reranker() -> Optional[ColBERTReranker]:
    """尝试构建 ColBERT reranker，失败返回 None。
    
    注意：ColBERTReranker 使用延迟加载，构建时不会实际加载模型。
    模型会在第一次调用 rerank() 时加载。
    """
    if not COLBERT_RERANK_ENABLED:
        return None
    from pcb_rag.api_clients import assert_api_only

    assert_api_only()

    # 验证模型名称格式
    model_name = COLBERT_MODEL.strip()
    if not model_name:
        print("[ColBERT] 未配置 COLBERT_MODEL，跳过（仅需精排请使用 RERANK_BACKEND=api 或 hf）")
        return None
    if "colbert" not in model_name.lower():
        print(f"[ColBERT] COLBERT_MODEL='{model_name}' 不是 late-interaction 模型，已跳过")
        print("[ColBERT] 可用的 ColBERT 模型示例: jinaai/jina-colbert-v2, colbert-ir/colbertv2.0")
        return None
    
    # 检查是否是常见的错误模型名称
    if model_name.lower() in {"qwen3-reranker", "qwen3-vl-reranker", "qwen-vl-reranker"}:
        print(f"[ColBERT] 警告: 模型名称 '{model_name}' 不正确")
        print("[ColBERT] 建议使用完整路径，如: Qwen/Qwen3-Reranker-4B")
        print("[ColBERT] 或使用推荐模型: BAAI/bge-reranker-v2-m3")
        return None

    try:
        # 只创建实例，不加载模型（延迟加载）
        reranker = ColBERTReranker(
            model_name=model_name,
            max_length=COLBERT_MAX_LENGTH,
            batch_size=COLBERT_BATCH_SIZE,
        )
        print("[ColBERT] Reranker 实例创建成功（模型将延迟加载）")
        return reranker
    except Exception as e:
        print(f"[ColBERT] 构建失败: {e}")
        return None


# BM25 停用词表（中英文常见虚词，避免稀释关键词权重）
_STOPWORDS: set[str] = {
    # 中文虚词
    "的", "了", "和", "与", "或", "在", "是", "为", "以", "及", "等", "之", "将", "被", "由", "对",
    "其", "该", "这", "那", "有", "无", "中", "上", "下", "内", "外", "可", "不", "应", "需", "到",
    "从", "于", "并", "而", "但", "若", "如", "则", "使", "让", "把", "给", "因", "故", "所", "者",
    # 英文虚词
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "at", "for", "by", "with", "is", "are",
    "was", "were", "be", "been", "being", "have", "has", "had", "do", "does", "did", "will", "would",
    "could", "should", "may", "might", "must", "can", "this", "that", "these", "those", "it", "its",
}

# PCB领域专业术语（保护不被切分）
_PCB_TERMS: set[str] = {
    "pcb", "fpc", "hdi", "ccl", "emi", "emc", "via", "bga", "qfp", "smd", "dip", "sot", "mlcc",
    "ipc", "jedec", "mil", "oz", "tg", "dk", "df", "cte", "caf", "ecm", "pth", "npth", "hasl",
    "enig", "osp", "immersion", "gold", "silver", "tin", "annular", "ring", "aspect", "ratio",
    "impedance", "differential", "single", "ended", "microstrip", "stripline", "coplanar",
    "prepreg", "laminate", "copper", "foil", "solder", "mask", "silkscreen", "legend",
    "gerber", "drill", "route", "panelize", "netlist", "drc", "dfm", "cam",
    #新添加
    "fr-4", "g-11", "fr-5", "polyimide", "aluminum", "substrate", "metal", "base", 
    "core", "bonding", "sheet", "dielectric", "layer", "coverlay", "adhesive",
    "etching", "lamination", "plating", "desmear", "debur", "concave", "etch", "negative", 
    "etch", "blister", "delamination", "void", "dross", "solder", "wicking",
    "ctp", "ctb", "ppb", "test", "pattern", "land", "pad", "pristine", "area", "clearance", 
    "annular", "ring", "thermal", "relief", "test", "point", "fixture",
    "peel", "strength", "pull", "strength", "thermal", "conductivity", "thermal", "impedance", "cti", "arc", 
    "resistance", "voltage", "breakdown", "insulation", "resistance", "volume", "resistivity", "surface", "resistivity",
    "lsi", "package", "ball", "grid", "array", "bonding", "wire", "finger",
    "anti", "pad", "lpb", "spdr", "vna", "dsc", "tga", "tma", "dma",
    "gb/t", "iec", "sj/t", "qualification", "approval", "inspection", "lot", 
    "acceptance", "sampling", "aql", "reliability", "environmental", "stress", "temperature", "cycle",
    "schematic", "schdoc", "pcbdoc", "schlib", "pcblib", "prjpcb", "intlib", "netlabel", 
    "powerport", "offsheet", "connector", "sheet", "symbol", "sheetentry", "room", "polygon", "pour", "teardrop", "fanout", "interactive", "routing",
    "signal", "integrity", "si", "crosstalk", "reflection", "transmission", "line", "differential", 
    "pair", "matched", "length", "stub", "via", "stub", "impedance", "controlled",
    "component", "footprint", "model", "simulation", "library", "integrated", "database", 
    "svndblib", "dblib", "pcb3dlib", "vhdllib",
    "short", "circuit", "unrouted", "net", "unconnected", "pin", "width", "constraint", "routing", 
    "topology", "priority", "layer", "direction", "corner", "style", "via", "style",
    "power", "integrity", "pi", "simulation", "probe", "waveform", "oscillation", "overshoot", 
    "undershoot", "slope", "flight", "time", "stimulus",
    "smart", "pdf", "bill", "of", "materials", "bom", "cross", "reference", "report",  
    "drawing", "nc", "drill", "file", "gerber", "x2", "odb++", "step", "file",
    "timing", "constraint", "setup", "time", "hold", "time", "jitter", "skew", "propagation", "delay",
    "switch", "delay", "settle", "delay", "daisy", "chain", "star", "termination", "series", "resistor", "parallel", "resistor",
    "ibis", "model", "dml", "spice", "eslice", "sigrnoise", "sigexplorer", "sigwave", "constraint", "manager", "layout", 
    "cross", "section", "layer", "stack", "manager", "pdnsim", "thermal", "simulation",
    "characteristic", "impedance", "reflection", "coefficient", "standing", "wave", "ratio", "swr", 
    "nearend", "farend", "eye", "diagram", "eye", "height", "eye", "width", "noise", "margin", "monotonic",
    "prelayout", "postlayout", "topology", "extraction", "parameter", "sweep", "pulse", "duty", 
    "cycle", "overshoot", "high", "overshoot", "low",
    "power", "distribution", "system", "pds", "decoupling", "capacitor", "bypass", "capacitor", 
    "esr", "esl", "simultaneous", "switch", "noise", "ssn", "ground", "bounce", "power", "bounce",
    "offsheetconnector", "sheetentry", "engineeringchangeorder", "eco", "annotate", "crossprobe", 
    "crossselect", "mode", "polygonrepour", "maskexpansion", "soldermask", "pastemask", "powerplane", 
    "splitplane", "netclass", "componentclass", "designchannelclass", "testpoint", "solderpaste", 
    "reflowsoldering", "wavesoldering", "plasmacleaning",
    "componentcrossreferencereport", "designrulecheckreport", "boardinformationreport", "netstatusreport", 
    "singlepinnetsreport", "portcrossreferencereport", "simplebom", "csvfile", "gerberx2",
    "layerstackmanager", "splitplaneeditor", "polygonconnectstyle", "powerplaneconnectstyle", "fanoutcontrol", 
    "differentialpaireditor", "routingconflictresolution", "pushobstacles", "walkaroundobstacles", "autorouteall", 
    "autoroutenet", "autoroutearea", "autoroutecomponent", "unrouteall", "unroutenet", "unrouteconnection", "roomdefinition", "componentsclearancepermitted", "layerheightconstraint",
    "schematiclibraryeditor", "pcblibraryeditor", "libraryextractsources", "componentrulecheck", "libraryreport", 
    "componentgenerator", "multipartcomponent", "pinpropertyeditor", "symboleditor", "footprintwizard", "3dmodeeditor",
    "boardinsight", "display", "boardinsightlens", "mousewheelconfiguration", "graphicalediting", "preferences", 
    "snapgrid", "electricalgrid", "visiblegrid", "layercolors", "showhideobjects", "boardoptions", "measurementunit", "imperial", "metric", "routingwidthconstraints", "viastyleconstraints",
    "netlabel", "powerport", "offsheetconnector", "sheetentry", "bus", "busentry", "junction", "manualjunction", 
    "differentialpairnet", "netliststatus", "singlepinnets",
    "vsrc", "isrc", "vsin", "isin", "vpulse", "ipulse", "vpwl", "ipwl", "vexp", "iexp", "vsffm", 
    "isffm", "initialvoltage", "nodevoltage", "ns",
    "operatingpointanalysis", "transientanalysis", "dcsweepanalysis", "acsmallsignalanalysis", "noiseanalysis", "polezeroanalysis", "transferfunctionanalysis", "temperaturesweep", "parametersweep", "montecarloanalysis", "fourieranalysis", "simmodel", "simdata",
    "toplevelschematic", "subschematic", "sheetsymbol", "hierarchicaldesign", "updownhierarchy", "crossreference",
    "thermalreliefpad", "heatsink", "thermalvia", "exposedpad", "epad", "powerpad", "heatsinking", 
    "thermalmanagement", "copperpour", "gridpour", "thermalpad",
    "schlib", "pcblib", "intlib", "dblib", "svndblib", "prjpcb", "prjfpg", "schdoc", "pcbdoc", "offsheetconnector", 
    "sheetentry", "room", "polygonpour", "teardrop", "fanout", "interactiverouting", "differentialpairrouting", "lengthmatching", "testpoint", "clearanceconstraint", "layerstackmanager", "designrulecheck", "engineeringchangeorder", "eco", "annotate", "crossprobe", "crossselectmode", "polygonrepour", "teardropadd", "maskexpansion", "soldermask", "pastemask", "powerplane", "splitplane", "netclass", "componentclass", "designchannelclass",
    "componentcrossreferencereport", "designrulecheckreport", "boardinformationreport", "netstatusreport", 
    "singlepinnetsreport", "portcrossreferencereport", "billofmaterials", "bom", "simplebom", "csvfile", 
    "smartpdf", "export", "stepfile", "odb++", "gerberx2",
    "layerstackmanager", "splitplaneeditor", "polygonconnectstyle", "powerplaneconnectstyle", "fanoutcontrol", 
    "differentialpaireditor", "interactiveroutingconflictresolution", "pushobstacles", "walkaroundobstacles", "autorouteall", "autoroutenet", "autoroutearea", "autoroutecomponent", "unrouteall", "unroutenet", "unrouteconnection", "roomdefinition", "componentsclearancepermitted", "layerheightconstraint",
    "schematiclibraryeditor", "pcblibraryeditor", "libraryextractsources", "componentrulecheck", "libraryreport", 
    "componentgenerator", "multipartcomponent", "pinpropertyeditor", "symboleditor", "footprintwizard", "3dmodeleditor",
    "boardinsight", "display", "boardinsightlens", "mousewheelconfiguration", "graphicalediting", "preferences", 
    "snapgrid", "electricalgrid", "visiblegrid", "layercolors", "showhideobjects", "boardoptions", "measurementunit", "imperial", "metric", "routingwidthconstraints", "viastyleconstraints",
    "tms320f2812", "pgf", "dip-8", "soic", "qfn", "lga", "csp", "padshape", "annularring", "solder maske expansion", 
    "pastemaske expansion", "thermalreliefpad", "holesize", "viadiameter", "throughhole", "blindvia", "buriedvia", "microvia",
    "clearanceconstraint", "widthconstraint", "viastyleconstraint", "routingpriority", "layerdirection", 
    "cornerstyle", "fanoutcontrol", "differentialpairconstraint", "minimumannularring", "holesizeconstraint",
    "signalintegritysimulation", "powerintegritysimulation", "crosstalkanalysis", "reflectionanalysis", 
    "eyediagram", "jitteranalysis", "propagationdelay", "skewmatching", "impedancecalculation",
    "lib", "pcb3dlib", "vhdllib", "dxpprf", "dft", "rep", "html", "xml", "drc", "net",
    "crossprobe", "crossselectmode", "boardinsightlens", "autopan", "zoom", "maskhighlight", "interactiveediting", 
    "inplaceediting", "drag", "orthogonal", "snaptogrid", "electricalgrid", "visiblegrid", "layerstackmanager", 
    "boardoptions", "documentoptions", "preferences", "mousewheelconfiguration",
    "bus", "busentry", "junction", "manualjunction", "netclass", "differentialpair", "netlist", "netstatus", "singlepinnets",
    "etchresist", "develop", "strip", "platingcopper", "nickel", "gold", "tin", "lead-free", "hasl", "enig", 
    "osp", "immersionsilver", "solderpaste", "reflowsoldering", "wavesoldering", "drillbit", "routerbit", "debur", "desmear", "plasmacleaning",
    "visualinspection", "electricaltest", "continuitytest", "insulationresistancetest", "peelstrengthtest", 
    "thermalstresstest", "humiditytest", "drcviolationreport", "boardinformationreport", "componentcrossreferencereport",
    "gu555", "lf356n", "ne555p", "opa129", "opa695", "ads5500", "sl55016", "tlv1543", "adc774", "2n3904",
    "teardrop", "polygonpour", "splitplane", "powerplane", "groundplane", "solderpaste", "reflowsoldering", "wavesoldering", "plasmacleaning", "thermalvia", "exposedpad", "epad", "heatsink", "thermalmanagement",
    "signalintegrity", "crosstalk", "reflection", "overshoot", "undershoot", "jitter", "skew", 
    "propagationdelay", "eyediagram", "ibismodel", "simulation",
    "pcblibrary", "footprintwizard", "componentwizard", "schematiclibrary", "symboleditor", "pineditor", "3dmodel",
    "designrulecheck", "drc", "engineeringchangeorder", "eco", "billofmaterials", "bom", "netlist", "gerberfile", "drillfile", "odb++", "stepfile",
    "interactiverouting", "autorouting", "fanoutrouting", "differentialpairrouting", 
    "lengthmatching", "topologyrouting",
    "layerstack", "signal layer", "powerlayer", "groundlayer", "mechanical layer", "masklayer", 
    "silkscreenlayer", "keepoutlayer",
    "pad", "via", "trace", "copperpour", "thermalrelief", "solderbridge", "clearance", "annularring",
    "pcbeditor", "schematiceditor", "cameditor", "simulationeditor", "libraryeditor",
    "project", "prjpcb", "schdoc", "pcbdoc", "schlib", "pcblib", "intlib",
    "compile", "annotate", "backannotate", "update", "import", "changes", "validate", "execute",
    "no-erc", "marker", "compilemask", "layoutdirective", "testpoint",
    "netlabel", "powerport", "offsheetconnector", "sheetentry", "bus", "junction",
    "pcbboard", "boardoutline", "mechanicalboundary", "electricalboundary", "routingarea",
    "componentplacement", "autoplacement", "manualplacement", "alignment", "distribution",
    "wire", "bus", "busentry", "netlabel", "port", "junction", "node",
    "powerintegrity", "pdnsim", "decouplingcapacitor", "bypasscapacitor", "esr", "esl", "ssn", "groundbounce",
    "thermalanalysis", "heatdissipation", "thermalconductivity", "thermalresistance", "heatsink", "thermalvia",
    "manufacturingoutput", "gerber", "drilldrawing", "ncdrill", "odb++", "step", "pdf",
    "designformanufacturability", "dfm", "designforserviceability", "dfs", "designfortestability", "dft",
    "signalpropagation", "transmissionline", "characteristicimpedance", "propagationdelay", "skew", 
    "jitter", "eyeopening", "noisemargin", "crosstalkcoupling", "nearendcrosstalk", 
    "farendcrosstalk", "emccompliance", "shielding", "groundplane", "powerplane", 
    "decoupling", "placement", "stub", "length", "via", "stub", "reduction",
    "schematiclibrary", "pcblibrary", "integratedlibrary", "schematic symbol", 
    "pcbfootprint", "3dmodel", "simulationmodel", "signalintegritymodel", "pinmapping", "pinout", 
    "packageoutline", "thermalpad", "exposedpad", "landpattern", "padpitch", "paddiameter", "hole diameter",
    "electricalrule", "routingrule", "manufacturingrule", "placementrule", 
    "signalintegrityrule", "powerintegrityrule", "clearancerule", "widthrule", "spacingrule", 
    "topologyrule", "terminationrule", "differentialpairrule", "matchedlengthrule", "stub lengthrule", "viacountrule",
    "transientanalysis", "frequencyanalysis", "acanalysis", "dcanalysis", "noisesimulation", 
    "jitteranalysis", "eyediagramanalysis", "crosstalksimulation", "reflectionsimulation", 
    "impedancecalculation", "transmissiondelayanalysis",
    "leadfree", "hasl", "enig", "osp", "immersiongold", "immersiontin", "immersion silver", 
    "electroplating", "electrolessplating", "etchingprocess", "laminationprocess", "drilling", 
    "routing", "deburring", "desmearing", "plasmacleaning", "solderpasteprinting", "reflowsoldering", "wavesoldering",
    "backannotation", "netlistcomparison", "designcomparison", "engineeringchangeorder", 
    "ecomanagement", "parametereditor", "ruleeditor", "constrainteditor", "layerstackeditor", 
    "boardoutlineeditor", "shapeeditor", "polygoneditor",
    "continuitytest", "insulationtest", "hipottest", "thermalcyclingtest", "humiditytest", 
    "vibrationtest", "drcverification", "siverification", "piverification", "emcverification",
        "glassstransitiontemperature", "tma", "dsc", "tga", "thermaldecompositiontemperature", "td", "zaxiscte", 
        "thermalstratificationtime", "halogencontent", "ionchromatography", "oxygenbombcombustion", "oxygenbombcombustion",
    "verticalburning", "horizontalburning", "glowwiretest", "needleflametest", "flameretardantgrade", "fv-0", "fv-1", "fv-2", "fhb",
    "electricalstrength", "dielectricconstant", "dissipationfactor", "volumeresistivity", "surfaceresistivity", 
    "insulationresistance", "wetinsulationresistance", "voltagebreakdown",
    "ioncontamination", "chloridecontent", "sodiumchlorideequivalent", "solventresistance", "fluxresistance",
    "peelstrength", "pulloutstrength", "warpage", "twist", "bendingfatigue", "flexuralstrength",
    "microsection", "microscopiccutting", "etchback", "negativeetchback", "desmearing", "glassfiberprotrusion","resindrillingcontamination",
    "solderability", "wetting", "nonwetting", "dewetting", "acceleratedaging", "steamoxygenaging",
    "copperfoil", "electrodepositedcopperfoil", "rolledcopperfoil", "annealedcopperfoil", "shinyside", 
    "matteside", "treatedside", "thincopperfoil", "adhesivecoatedfoil",
    "e-glassfiber", "d-glassfiber", "s-glassfiber", "glassfabric", "non-wovenfabric", "warp-wise", "weft-wise", "threadcount", "plainweave", "size", "couplingagent",
    "epoxyresin", "phenolicresin", "polyesterresin", "unsaturatedpolyester", "acrylicresin", 
    "melamineformaldehyderesin", "polytetrafluoroethylene", "ptfe", "polyimideresin", "bismaleimidetriazineresin", "btresin", "perfluorinatedethylenepropylenecopolymer", "fep",
    "epoxyequivalent", "epoxyvalue", "dicyandiamide", "binder", "adhesive", "curingagent", "flameretardant", "bondenhancingtreatment", "compositemetallicmaterial", "carrierfoil", "curingtime",
    "prepreg", "bondingsheet", "adhesivecoateddielectricfilm", "unsupportedadhesivefilm", "laminateforadditiveprocess", 
    "masslaminationpanel",
    "subtractiveprocess", "additiveprocess", "semi-additiveprocess", "tenting", "smobc", "blank", "panel", 
    "multipleprintedpanel", "multiplepattern", "metallization", "touchingup", "reworking", "repairing",
    "artworkmaster", "productionmaster", "single-imageproductionmaster", "multiple-imageproductionmaster", "photographicreductiondimension", "photographicfilm", "silverfilm", "diazofilm", "positive", "positivepattern", "negative", "negativepattern", "photoplotting", "step-and-repeat", "flipflop", "emulsionside", "rightreading", "definition", "resolution", "density",
    "photoresist", "dryfilmphotoresist", "liquidphotoresist", "positive-actingresist", "negative-actingresist", 
    "platingresist", "platedresist", "permanentresist", "solderresist", "soldermaskink", "dryfilmsoldermask", 
    "liquidphotosensitivesolderresist", "stepscale", "grayscale", "exposure", "imaging", "screenprinting", "stencil", "thixotopic", "etchant", "etchingindicator", "brightdip", "undercut",
    "flex-rigidprintedboard", "rigidprintedboard", "flexibleprintedboard", "single-sidedprintedboard", 
    "double-sidedprintedboard", "multilayerprintedboard", "metalcoreprintedboard", "motherboard", "backplane", "multi-wiringprintedboard", "ceramic substrateprintedboard", "printedcomponent", "grid", "componentside", "solderside", "printing", "conductor", "conductorside", "flushconductor", "pattern", "conductivepattern", "non-conductivepattern", "legend", "mark",
    "base material", "metal-cladbase material", "copper-cladlaminate", "single-sidedcopper-cladlaminate", "double-sidedcopper-cladlaminate", "compositelaminate", "thinlaminate", "metalcorecopper-cladlaminate",
    "land", "offsetland", "nonfunctionalland", "landpattern", "anchoringspur", "annularring", "conductorlayer", "circuitlayer", "conductorlayerNo.1", "internallayer", "externallayer", "layer-to-layerspacing", "signalplane", "ground", "groundplane", "groundplaneclearance", "voltageplane", "voltageplaneclearance", "heatsinkplane", "heatshield", "primaryside", "secondaryside", "supportingplane", "basicdimension", "centertocenterspacing", "designspacingofconductor", "designwidthofconductor", "conductorspacing", "edgespacing", "pitch", "span", "edge-boardconnector", "right-angleedgeconnector", "connectorarea", "edgeboardcontact", "printedcontact", "contactarea", "componentlead", "componentpin", "nonfunctionalinterfacialconnection", "jumperwire", "haywire", "busbar", "cross-hatching", "datumreference", "referencedimension", "referenceedge", "cornermark", "trimline", "probepoint", "polarizingslot", "keyingslot", "registermark", "transmissionline", "capacitivecoupling", "crosstalk", "continuity", "current-carryingcapacity", "minimumelectricalspacing", "electromagneticshielding", "digitizing", "from-to-list", "netlist", "computer-aideddrawing", "printedboardcomputer-aideddesign", "placement", "routing", "designrulechecking",
    "paste misalignment", "excessivepaste", "insufficientpaste", "nopaste", "pastesmearing", "pastebridging", 
    "pastedepositshape",
    "adhesivemisalignment", "excessiveadhesive", "insufficientadhesive", "noadhesive", "adhesivestringing", "adhesivedotshape",
    "componentmisalignment", "missingcomponent", "reversedcomponent", "wrongcomponent", "componentonedge", "damagedcomponentbeforesoldering", "damagedcomponentaftersoldering", "damagedprintedboard",
    "solderjointmisalignment", "solderjointbridging", "insufficientsolder", "nosolderjoint", 
    "componenttombstoning", "solderwicking", "disturbedsolderjoint", "solderballs", "soldersplashes", "solderwebs", "badwetting",
    "microvia", "blindvia", "buriedvia", "throughholevia", "landlesshole", "componenthole", "mountinghole", "supportedhole", "unsupportedhole", "clearancehole", "accesshole", "dimensionedhole", "holelocation", "holepattern",
    "halogen-free", "chlorinecontent", "brominecontent", "ionchromatograph", "oxygenbomb", "combustion", "absorptionliquid", "sodiumhydroxide",
    "thermalreliefpad", "exposedpad", "epad", "powerpad", "heatsink", "thermalvia", "thermalmanagement", "copperpour", "gridpour",
    "dielectricmaterial", "prepreg", "bondingsheet", "adhesive", "coverlay", "basefilm", "polyimidfilm", "polyesterfilm", "fepfilm",
    "solderingflux", "rosinflux", "no-cleanflux", "corrosiveflux", "non-corrosiveflux",
    "barcode", "twodimensionalsymbol", "electroniccomponentpackaginglabel",
    "ballgridarray", "bga", "landgridarray", "lga", "solderjointvoid", "solderjointdurability", "temperaturecycling",
    "highdensityinterconnect", "hdi", "metalsubstratecopper-cladlaminate", "microwavefrequency", "relativedielectricconstant", "losstangent", "separatedielectricresonatormethod",
    "large-scaleintegratedcircuit", "lsi", "packaging", "common designstructure",
    "electronicmodule", "arraytypepackagesurfacemountdevice", "solderjointdurabilitytest"
}


# jieba 分词支持（延迟加载）
_JIEBA_INITIALIZED = False
_JIEBA_AVAILABLE = False


def _init_jieba():
    """延迟初始化 jieba 分词器，添加 PCB 领域自定义词典。"""
    global _JIEBA_INITIALIZED, _JIEBA_AVAILABLE
    if _JIEBA_INITIALIZED:
        return _JIEBA_AVAILABLE
    _JIEBA_INITIALIZED = True
    try:
        import jieba
        # 添加 PCB 领域自定义词典（高频专业词汇）
        _pcb_custom_words = [
            # 材料
            "覆铜板", "半固化片", "铜箔", "聚酰亚胺", "层压板", "基材", "粘结片",
            "玻璃布", "环氧树脂", "酚醛树脂", "聚酯薄膜", "聚四氟乙烯",
            # 结构
            "焊盘", "孔环", "过孔", "盲孔", "埋孔", "微孔", "导通孔",
            "阻焊膜", "丝印层", "阻焊层", "助焊层", "敷铜", "覆铜",
            "线路板", "印制板", "印制电路板", "挠性板", "柔性板",
            "多层板", "双面板", "单面板", "金属基板",
            # 工艺
            "蚀刻", "电镀", "沉金", "喷锡", "沉银", "沉锡",
            "热风整平", "化学镀", "有机保焊膜", "去钻污", "去毛刺",
            "层压", "压合", "钻孔", "铣板", "开窗",
            # 参数
            "阻抗", "介电常数", "损耗因子", "剥离强度", "翘曲度",
            "特性阻抗", "差分阻抗", "线宽", "线距", "板厚",
            "耐电压", "绝缘电阻", "体积电阻率", "表面电阻率",
            "击穿电压", "耐热性", "吸水率", "热膨胀系数",
            # 测试
            "飞针测试", "热冲击", "温度循环", "耐湿热", "可靠性测试",
            "显微切片", "金相分析", "离子污染",
            # 标准
            "国家标准", "行业标准", "国际标准", "分规范", "总规范",
            "试验方法", "技术条件", "验收规范", "质量保证",
            # EDA
            "原理图", "封装库", "网表", "设计规则", "约束规则",
            "自动布线", "手动布线", "差分对", "等长走线",
            "信号完整性", "电源完整性", "串扰", "反射",
            "元器件", "元件库", "管脚", "引脚", "焊盘库",
        ]
        for w in _pcb_custom_words:
            jieba.add_word(w, freq=50000)
        
        # 预加载词典
        jieba.initialize()
        _JIEBA_AVAILABLE = True
        return True
    except ImportError:
        _JIEBA_AVAILABLE = False
        return False


_STANDARD_CODE_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9])(GB/T|GB|GBT|SJ/T|SJT|SJ|IPC|ISO|IEC|MIL|UL|ASTM)"
    r"\s*[-–—一]?\s*(\d+(?:\.\d+)?)([A-Za-z](?![A-Za-z]))?(?:\s*[-–—一:]\s*(\d{4}))?",
    re.IGNORECASE,
)


def _tokenize(text: str) -> list[str]:
    """面向 PCB 领域的改进分词：

    - 标准号归一化：统一 ``GB/T 4588.4—2017`` / ``GBT4588.4-2017`` / ``IPC-6012E`` 等变体
    - 英文/数字/符号：保留连续串（如 `annular ring`, `IPC-6012`, `50ohm`, `diff_pair`）
    - 中文：优先使用 jieba 分词（比纯 bigram 准确度大幅提升）
    - 回退到 bigram + 单字（无 jieba 时）
    - 过滤停用词，保护专业术语
    - 添加 n-gram 以提升短语匹配
    """

    if not text:
        return []

    text = text.translate(str.maketrans({"μ": "u", "µ": "u"}))
    use_jieba = _init_jieba()

    tokens: list[str] = []
    raw_tokens: list[str] = []  # 保存原始 token
    en_bigrams: list[str] = []

    # 标准号归一化词元（解决 GB/T 与 GBT、空格、全角破折号 —/一 与 - 不一致导致的漏召）
    for m in _STANDARD_CODE_TOKEN_RE.finditer(text):
        prefix = m.group(1).lower().replace("/", "")
        num = m.group(2)
        rev = (m.group(3) or "").lower()
        year = m.group(4)
        base_code = f"{prefix}{num}"
        tokens.append(base_code)
        tokens.append(num)
        if rev:
            tokens.append(f"{base_code}{rev}")
        if year:
            tokens.append(f"{base_code}{rev}-{year}")
    # 英文 bigram 只拼真正相邻的两个词：中间隔着中文或标点就断开。
    # 早先先筛出全部英文再两两拼接，「IPC-6012 规定焊盘 annular ring」会造出 ipc-6012_annular。
    # 英文停用词视为透明（"via in pad" 仍产出 via_pad），与旧行为一致。
    prev_en: Optional[str] = None
    prev_end = 0

    for match in re.finditer(r"[A-Za-z0-9_+\-./]+|[\u4e00-\u9fff]+", text):
        part = match.group(0)
        gap = text[prev_end : match.start()]
        prev_end = match.end()
        if not part:
            continue
        if re.fullmatch(r"[A-Za-z0-9_+\-./]+", part):
            if gap.strip():
                prev_en = None
            lower = part.lower()
            # 过滤停用词（但保留专业术语）
            if lower in _STOPWORDS and lower not in _PCB_TERMS:
                continue
            tokens.append(lower)
            raw_tokens.append(lower)
            if prev_en is not None:
                en_bigrams.append(f"{prev_en}_{lower}")
            prev_en = lower
            continue

        prev_en = None
        # CJK 文本处理
        part = part.strip()
        if not part:
            continue
        # 过滤单字停用词
        if len(part) == 1 and part in _STOPWORDS:
            continue

        if use_jieba:
            # ===== 使用 jieba 精确模式分词 =====
            import jieba
            # 精确模式（cut）决定"这段文本里出现了哪些词、各出现几次"，必须保留词频：
            # BM25 的 tf 项、以及 k1（词频饱和参数）都依赖它。
            # 搜索引擎模式（cut_for_search）只用来补充精确模式没切出来的新词以提升召回，
            # 不重复计入词频。
            #
            # 早先的实现把 cut_words + search_words 合并后按词去重，等于把文档侧 tf
            # 压成了 0/1：同一片段里「阻抗」出现 3 次也只剩 1 次。后果是 k1 形同虚设
            # —— tf=1 且 dl=avgdl 时 tf_component = (k1+1)/(1+k1) ≡ 1，k1 完全不起作用，
            # 只剩下长度惩罚曲线的陡度含义，与"调高 k1 增强词频影响"的注释自相矛盾。
            cut_words = list(jieba.cut(part, cut_all=False))
            search_words = list(jieba.cut_for_search(part))

            jieba_tokens: list[str] = []
            seen_words: set[str] = set()
            for w in cut_words:
                w = w.strip()
                if not w or w in _STOPWORDS:
                    continue
                jieba_tokens.append(w)      # 保留重复 → 保留词频
                seen_words.add(w)
            for w in search_words:
                w = w.strip()
                if not w or w in _STOPWORDS or w in seen_words:
                    continue
                seen_words.add(w)
                jieba_tokens.append(w)      # 只补新词，避免重复计入词频
            
            if jieba_tokens:
                tokens.extend(jieba_tokens)
                raw_tokens.extend(jieba_tokens)
            else:
                # jieba 输出为空时回退
                tokens.append(part)
                raw_tokens.append(part)
            
            # 补充添加完整词组（用于精确匹配长术语）
            if len(part) >= 2:
                tokens.append(part)
        else:
            # ===== 回退：bigram + 单字 =====
            tokens.append(part)
            raw_tokens.append(part)
            if len(part) >= 2:
                tokens.extend([part[i : i + 2] for i in range(len(part) - 1)])
            tokens.extend([c for c in part if c not in _STOPWORDS])

    # 添加英文 bigram（提升短语匹配，如 "annular ring"）
    tokens.extend(en_bigrams)

    return tokens




def extract_query_filters_and_hints(
    user_query: str, *, include_acl: bool = True
) -> tuple[str, Optional[MetadataFilters], dict[str, object]]:
    """区分「显式硬过滤」与「口语软提示」，避免口语实体在稀疏元数据上误伤召回。

    ``include_acl=False`` 用于调用方单独跟踪业务过滤与权限过滤。

    规则：
    - 显式键值（``vendor=JLCPCB``、``eda:altium``、``layers=4`` 等）→ 始终作为硬过滤 ``MetadataFilters``
    - 口语提及（"Allegro"、"Altium"、"4层"、"1oz"、"嘉立创"）→ 默认放入 ``soft_hints`` 做软加权；
      仅当 ``QUERY_COLLOQUIAL_HARD_FILTER=1`` 时才升级为硬过滤
    """

    raw = (user_query or "").strip()
    if not raw:
        return user_query, None, {}

    hard_extracted: dict[str, object] = {}
    soft_hints: dict[str, object] = {}

    # 1) 显式键值 → 硬过滤
    for m in re.finditer(
        r"\b(vendor|eda|layers|layer|oz|source_type|effective_date)\s*[:=]\s*([^\s;，,]+)",
        raw,
        re.I,
    ):
        k = m.group(1).lower()
        v = m.group(2)
        if k in {"layers", "layer"}:
            try:
                hard_extracted["layer_count"] = int(re.sub(r"\D+", "", v) or "0")
            except Exception:
                pass
        elif k == "oz":
            try:
                hard_extracted["copper_oz"] = float(re.sub(r"[^0-9.]+", "", v) or "0")
            except Exception:
                pass
        else:
            hard_extracted[k] = v

    # 2) 口语匹配 → 默认软加权提示（避免自然语言提问把未标注该字段的标准/教材全部滤掉）
    low = raw.lower()
    colloquial_hard = env_bool("QUERY_COLLOQUIAL_HARD_FILTER", False)
    target_bucket = hard_extracted if colloquial_hard else soft_hints

    if "jlcpcb" in low or "嘉立创" in raw:
        target_bucket.setdefault("vendor", "JLCPCB")
    if "pcbway" in low:
        target_bucket.setdefault("vendor", "PCBWay")

    eda_hits: list[str] = []
    if "kicad" in low:
        eda_hits.append("kicad")
    if "altium" in low or re.search(r"(?<![a-z0-9])ad(?:\d{1,2})?(?![a-z0-9])", low):
        eda_hits.append("altium")
    if "allegro" in low or "cadence" in low:
        eda_hits.append("allegro")
    # 对比类提问（如 "Altium 和 Allegro 区别"）同时提及多个 EDA 时不做单一偏置
    if len(eda_hits) == 1:
        target_bucket.setdefault("eda", eda_hits[0])

    # layers: 4层 / 4-layer / 4 layers / 4L
    # 注意：不能依赖 \b —— Python 中 \w 含中文，"4层PCB" 里 "层" 与 "P" 之间不存在词边界
    m = re.search(r"(?<!\d)(\d{1,2})(?!\d)\s*(?:层|layer|layers)", low)
    if not m:
        m = re.search(r"(?<!\d)(\d{1,2})(?!\d)\s*l(?![a-z0-9])", low)
    if m:
        try:
            target_bucket.setdefault("layer_count", int(m.group(1)))
        except Exception:
            pass

    # copper oz
    m = re.search(r"(?<!\d)(\d+(?:\.\d+)?)\s*oz\b", low)
    if m:
        try:
            target_bucket.setdefault("copper_oz", float(m.group(1)))
        except Exception:
            pass

    # 显式键值已覆盖的维度不再重复放进 soft_hints
    for k in hard_extracted:
        soft_hints.pop(k, None)

    clean = re.sub(
        r"\b(vendor|eda|layers|layer|oz|source_type|effective_date)\s*[:=]\s*([^\s;，,]+)",
        " ",
        raw,
        flags=re.I,
    )
    clean = re.sub(r"\s+", " ", clean).strip() or user_query

    if not hard_extracted:
        acl_only = build_acl_filters(current_principal()) if include_acl else None
        return clean, acl_only, soft_hints

    filters: list[MetadataFilter] = []
    for k, v in hard_extracted.items():
        if k in {"layers", "layer"}:
            k = "layer_count"
        if k == "oz":
            k = "copper_oz"
        filters.append(MetadataFilter(key=str(k), value=v, operator=FilterOperator.EQ))

    base_filters = MetadataFilters(filters=filters, condition=FilterCondition.AND)
    if not include_acl:
        return clean, base_filters, soft_hints
    return clean, merge_filters(base_filters, build_acl_filters(current_principal())), soft_hints


def apply_metadata_soft_boost(
    nodes: list[Any],
    soft_hints: dict[str, object],
    *,
    boost_factor: float = 0.15,
) -> list[Any]:
    """根据口语提取的元数据软提示，对命中的候选节点做温和加权，不剔除其他文档。"""
    if not nodes or not soft_hints or boost_factor <= 0:
        return list(nodes)

    total = len(soft_hints)
    scored: list[tuple[float, int, Any]] = []
    for idx, item in enumerate(nodes):
        node = getattr(item, "node", item)
        md = getattr(node, "metadata", None) or {}
        source_low = str(md.get("source_path") or "").lower()
        hits = 0
        for key, expected in soft_hints.items():
            actual = md.get(key)
            if actual is not None and str(actual).strip().lower() == str(expected).strip().lower():
                hits += 1
            elif key == "eda" and expected == "allegro" and ("allegro" in source_low or "cadence" in source_low):
                hits += 1
            elif key == "eda" and expected == "altium" and "altium" in source_low:
                hits += 1
            elif key == "vendor" and str(expected).lower() in source_low:
                hits += 1
        base_score = float(getattr(item, "score", 0.0) or 0.0)
        if hits > 0 and base_score > 0:
            new_score = base_score * (1.0 + boost_factor * (hits / total))
            if isinstance(item, NodeWithScore):
                boosted = NodeWithScore(node=item.node, score=new_score)
            else:
                import copy as _copy

                boosted = _copy.copy(item)
                boosted.score = new_score
            scored.append((new_score, idx, boosted))
        else:
            scored.append((base_score, idx, item))

    scored.sort(key=lambda entry: (-entry[0], entry[1]))
    return [entry[2] for entry in scored]


def _extract_query_filters(
    user_query: str, *, include_acl: bool = True
) -> tuple[str, Optional[MetadataFilters]]:
    """从用户输入里提取过滤条件，并返回 (clean_query, filters)。"""
    clean, filters, _ = extract_query_filters_and_hints(user_query, include_acl=include_acl)
    return clean, filters


@dataclass
class _Bm25Index:
    """改进的 BM25+ 索引实现。

    改进点：
    1. BM25+ 变体：添加 delta=1 防止长文档过度惩罚
    2. 改进的 IDF 计算：使用 log((N+1)/(n+0.5)) 避免负值
    3. 支持词项权重：专业术语额外加权
    4. 文档频率过滤：忽略过于常见的词（DF > 80% 文档）
    """

    docs: list[TextNode]
    tfs: list[Counter]
    df: Counter
    avgdl: float
    # k1：控制 tf 的饱和速度。注意在 tf 已被压缩为 1 的语料上它不起作用
    #     （tf=1 且 dl=avgdl 时 tf_component ≡ 1），此时它只影响长度惩罚曲线的陡度。
    #     词频修好后（_tokenize 保留 cut_words 的重复），它才真正是"词频饱和"参数。
    k1: float = field(default_factory=lambda: float(os.getenv("BM25_K1", "1.5")))
    # 长度归一化强度：0=不归一化，1=完全按 dl/avgdl（继承 BM25 惯用默认值）
    b: float = field(default_factory=lambda: float(os.getenv("BM25_B", "0.75")))
    delta: float = 1.0  # BM25+ 的 delta 参数，防止长文档过度惩罚
    # 倒排索引：term -> 候选文档下标，把检索从 O(全部文档) 降到 O(候选文档)
    inverted: dict = field(default_factory=dict)

    #: 单个高频词的 postings 上限；<=0 表示不截断。
    #  早先默认 5000 且 postings 是按入库顺序 append 的 —— 结果不是"限量"而是
    #  "系统性丢弃后入库的文档"：高频词的前 5000 个候选永远被老文档占满，
    #  新文档即使包含该词也进不了候选集（与 BM25 不重载叠加，问题被进一步放大）。
    #  DF > 80% 的词已在 score() 里被过滤，这里默认不截断。
    max_postings: int = 0
    #: 语料至少这么多篇时才启用 DF > 80% 过滤（小语料下 IDF 已足够压低共有词）
    df_filter_min_docs: int = 10

    def candidates(self, query_tokens: list[str], max_postings: Optional[int] = None) -> set:
        """返回可能命中的候选文档下标（基于倒排索引）。

        ``max_postings`` 仅在显式给正数时才截断（用于极端语料下限制候选爆炸）。
        """
        if not self.inverted:
            return set(range(len(self.docs)))

        limit = self.max_postings if max_postings is None else int(max_postings)
        out: set = set()
        for term in query_tokens:
            postings = self.inverted.get(term)
            if not postings:
                continue
            if limit > 0 and len(postings) > limit:
                postings = postings[:limit]
            out.update(postings)
        return out

    def score(self, query_tokens: list[str], doc_i: int) -> float:
        """计算 BM25+ 评分。

        BM25+ 公式：
        score = Σ IDF(t) * (tf(t,d) * (k1+1)) / (tf(t,d) + k1*(1-b+b*|d|/avgdl)) + delta
        """
        if not query_tokens:
            return 0.0
        tf = self.tfs[doc_i]
        dl = sum(tf.values())
        if dl <= 0:
            return 0.0

        score = 0.0
        N = max(len(self.docs), 1)
        # DF 过滤阈值 0.8：与 IDF 功能部分重复（超高频词的 IDF 已经很低），
        # 属经验值，无 ablation 支撑。小语料几乎不触发，大语料下有误杀领域通用词的风险。
        df_threshold = N * 0.8

        # 去重查询词并计算词频（同一查询词出现多次应增加权重）
        query_tf = Counter(query_tokens)

        for term, qtf in query_tf.items():
            f = tf.get(term)
            if not f:
                continue

            n_qi = self.df.get(term, 0)

            # 过滤过于常见的词（可能是停用词漏网之鱼）。
            # 语料太小时不过滤：2~4 篇文档里，几乎所有共有词的 DF 都超过 80%
            if N >= self.df_filter_min_docs and n_qi > df_threshold:
                continue

            # 改进的 IDF：使用 log((N+1)/(n+0.5)) 确保非负
            idf = log((N + 1.0) / (n_qi + 0.5))

            # 专业术语加权：PCB 术语的 IDF 额外 ×1.2。
            # 经验值，无 ablation 出处：文档只说"额外加权"。
            # 注意它与查询侧 qtf 封顶是两种不同的偏置，调参时不要重复加权。
            if term in _PCB_TERMS:
                idf *= 1.2

            # BM25+ 核心计算
            denom = f + self.k1 * (1.0 - self.b + self.b * dl / (self.avgdl or 1.0))
            tf_component = (f * (self.k1 + 1.0)) / (denom or 1.0)

            # BM25+ 添加 delta 防止长文档过度惩罚
            term_score = idf * (tf_component + self.delta)

            # 查询词频加权（同一词出现多次在查询中，增加权重），最多 3 倍。
            # 这里与文档侧曾经的不一致：文档侧 tf 一度被压成 0/1，查询侧却保留 3 倍空间；
            # 词频修复（_tokenize 保留 cut_words 重复）之后两侧口径才一致。
            score += term_score * min(qtf, 3)

        return score


_WARNED_FILTER_OPERATORS: set = set()


class LocalBM25Retriever(BaseRetriever):
    def __init__(
        self,
        bm25: _Bm25Index,
        similarity_top_k: int = 20,
        filters: Optional[MetadataFilters] = None,
    ):
        super().__init__()
        self._bm25 = bm25
        self._top_k = similarity_top_k
        self._filters = filters

    def _match_filter(self, metadata: dict, f: MetadataFilter) -> bool:
        val = metadata.get(f.key)
        op = f.operator
        tgt = f.value

        if op == FilterOperator.EQ:
            return val == tgt
        if op == FilterOperator.NE:
            return val != tgt
        if op == FilterOperator.IN:
            return val in (tgt or [])
        if op == FilterOperator.NIN:
            return val not in (tgt or [])
        if op == FilterOperator.GT:
            try:
                return float(val) > float(tgt)  # type: ignore[arg-type]
            except Exception:
                return False
        if op == FilterOperator.GTE:
            try:
                return float(val) >= float(tgt)  # type: ignore[arg-type]
            except Exception:
                return False
        if op == FilterOperator.LT:
            try:
                return float(val) < float(tgt)  # type: ignore[arg-type]
            except Exception:
                return False
        if op == FilterOperator.LTE:
            try:
                return float(val) <= float(tgt)  # type: ignore[arg-type]
            except Exception:
                return False
        if op == FilterOperator.CONTAINS:
            if isinstance(val, str) and isinstance(tgt, str):
                return tgt in val
            if isinstance(val, list):
                return tgt in val
            return False
        if op in {FilterOperator.TEXT_MATCH, FilterOperator.TEXT_MATCH_INSENSITIVE}:
            if not isinstance(val, str) or not isinstance(tgt, str):
                return False
            pattern = tgt + "%"
            regex = "".join(
                ".*" if character == "%" else "." if character == "_" else re.escape(character)
                for character in pattern
            )
            flags = re.IGNORECASE if op == FilterOperator.TEXT_MATCH_INSENSITIVE else 0
            return re.fullmatch(regex, val, flags=flags) is not None
        if op == getattr(FilterOperator, "ANY", None):
            values = val if isinstance(val, (list, tuple, set)) else [val]
            return any(item in values for item in (tgt or []))
        if op == getattr(FilterOperator, "ALL", None):
            values = val if isinstance(val, (list, tuple, set)) else [val]
            return all(item in values for item in (tgt or []))
        if op == getattr(FilterOperator, "IS_EMPTY", None):
            return val is None or val == "" or val == [] or val == {}

        # 未实现的操作符：拒绝。放行会让新加的过滤（包括权限过滤）在词法路静默失效
        if op not in _WARNED_FILTER_OPERATORS:
            _WARNED_FILTER_OPERATORS.add(op)
            print(f"[BM25] 不支持的过滤操作符 {op!r}，命中该条件的文档一律不返回")
        return False

    def _match_filters(self, metadata: dict, filters: MetadataFilters) -> bool:
        parts: list[bool] = []
        for item in filters.filters:
            if isinstance(item, MetadataFilters):
                parts.append(self._match_filters(metadata, item))
            else:
                parts.append(self._match_filter(metadata, item))
        if filters.condition == FilterCondition.OR:
            return any(parts)
        return all(parts)

    def _retrieve(self, query_bundle) -> list[NodeWithScore]:
        query_str = getattr(query_bundle, "query_str", str(query_bundle))
        q_tokens = _tokenize(query_str)
        scored: list[tuple[float, int]] = []

        # 先用倒排索引取候选文档，避免对全量文档打分（O(N) → O(候选数)）
        candidate_ids = self._bm25.candidates(q_tokens)
        for i in candidate_ids:
            if self._filters is not None:
                md = self._bm25.docs[i].metadata or {}
                if not self._match_filters(md, self._filters):
                    continue
            s = self._bm25.score(q_tokens, i)
            if s > 0:
                scored.append((s, i))
        scored.sort(key=lambda x: x[0], reverse=True)
        results: list[NodeWithScore] = []
        for s, i in scored[: self._top_k]:
            results.append(NodeWithScore(node=self._bm25.docs[i], score=float(s)))
        return results


def _milvus_field_names(vector_store: MilvusVectorStore) -> set[str]:
    """读取集合的真实字段名，用于裁剪 ``output_fields``。

    Milvus 对不存在的 output_field 直接报错（不是返回空），而
    ``LEXICAL_METADATA_KEYS`` 是候选清单 —— 不同版本/不同入库路径建出的
    集合字段集合并不一致（例如父块入库后才会有 ``parent_title``）。
    这里取交集，既让新字段在支持的集合上生效，又不让旧集合导出直接失败。
    """
    try:
        info = vector_store.client.describe_collection(getattr(vector_store, "collection_name", COLLECTION))
    except Exception:
        return set()

    fields = info.get("fields") if isinstance(info, dict) else None
    if not isinstance(fields, list):
        return set()

    names: set[str] = set()
    for schema_field in fields:
        if isinstance(schema_field, dict):
            name = schema_field.get("name")
        else:
            name = getattr(schema_field, "name", None)
        if isinstance(name, str) and name:
            names.add(name)
    return names


def _iter_milvus_rows(vector_store: MilvusVectorStore) -> Iterable[dict]:
    output_fields = ["*"]

    it = vector_store.client.query_iterator(
        collection_name=getattr(vector_store, "collection_name", COLLECTION),
        batch_size=LEXICAL_EXPORT_BATCH,
        limit=LEXICAL_EXPORT_LIMIT,
        filter="id != ''",
        output_fields=output_fields,
        timeout=60,
    )
    while True:
        try:
            batch = it.next()
        except StopIteration:
            break

        if not batch:
            break

        if isinstance(batch, dict):
            yield batch
            continue

        for row in batch:
            if isinstance(row, dict):
                yield row


def _truncate_utf8_text(text: str, max_bytes: int) -> str:
    if max_bytes <= 0:
        return ""
    b = text.encode("utf-8")
    if len(b) <= max_bytes:
        return text
    return b[:max_bytes].decode("utf-8", errors="ignore")


def _lexical_schema_path(cache_path: Path) -> Path:
    # 旁路文件而不是首行标记：eval / scripts 里有多处按「每行一条记录」直接读这份 JSONL
    return cache_path.with_name(cache_path.name + ".schema.json")


def _lexical_schema_payload() -> dict[str, Any]:
    return {"schema": LEXICAL_CACHE_SCHEMA, "required_keys": list(LEXICAL_REQUIRED_KEYS)}


def _lexical_cache_schema_ok(cache_path: Path) -> bool:
    """缓存是否按当前字段清单导出（ACL 字段名可配置，改名后也要重建）。"""
    try:
        payload = json.loads(_lexical_schema_path(cache_path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return payload == _lexical_schema_payload()


def _write_lexical_schema(cache_path: Path) -> None:
    try:
        _lexical_schema_path(cache_path).write_text(
            json.dumps(_lexical_schema_payload(), ensure_ascii=False), encoding="utf-8"
        )
    except OSError as exc:
        print(f"[BM25] 写词法缓存格式文件失败: {exc}")


def _read_lexical_cache(cache_path: Path) -> list[TextNode]:
    docs: list[TextNode] = []
    try:
        with cache_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                text = obj.get("text")
                if not isinstance(text, str) or not text.strip():
                    continue
                text = _truncate_utf8_text(text, LEXICAL_MAX_BYTES)
                docs.append(TextNode(text=text, id_=obj.get("id") or None, metadata=obj.get("metadata") or {}))
    except Exception:
        return []
    return docs


def _load_or_build_bm25(vector_store: MilvusVectorStore) -> Optional[_Bm25Index]:
    if not LEXICAL_ENABLED:
        return None

    cache_path = Path(LEXICAL_CACHE_PATH)
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    # 缓存 TTL：超过该时长视为过期并重建，避免重新入库后 BM25 仍检索旧语料
    ttl_hours = float(os.getenv("LEXICAL_CACHE_TTL_HOURS", "24"))
    cache_usable = cache_path.exists()
    if cache_usable and ttl_hours > 0:
        try:
            import time as _time

            age_hours = (_time.time() - cache_path.stat().st_mtime) / 3600.0
            if age_hours >= ttl_hours:
                print(
                    f"[BM25] 词法缓存已过期（{age_hours:.1f}h >= {ttl_hours}h），将重建: {cache_path}"
                )
                cache_usable = False
        except OSError:
            cache_usable = False

    if cache_usable and not _lexical_cache_schema_ok(cache_path):
        if ACL_ENABLED:
            # 旧缓存没有权限字段，开着 ACL 继续用就会越权，必须重建
            print(f"[BM25] 词法缓存缺少权限/版本字段（旧格式），ACL 已开启，将重建: {cache_path}")
            cache_usable = False
        else:
            # 不开 ACL 时不强制重建，避免冻结的实验语料被改写；TTL 到期后自然换成新格式
            print(f"[BM25] 词法缓存为旧格式（缺少权限/版本字段），将在 TTL 到期后重建: {cache_path}")

    docs: list[TextNode] = []
    if cache_usable:
        docs = _read_lexical_cache(cache_path)

    # 如果没有缓存，则从 Milvus 导出一次并落盘缓存
    if not docs:
        tmp_path = cache_path.with_suffix(cache_path.suffix + ".tmp")
        try:
            with tmp_path.open("w", encoding="utf-8") as out:
                for row in _iter_milvus_rows(vector_store):
                    text = row.get("text")
                    if not isinstance(text, str) or not text.strip():
                        continue
                    text = _truncate_utf8_text(text, LEXICAL_MAX_BYTES)

                    md: dict[str, Any] = {}
                    for k in (*LEXICAL_METADATA_KEYS, *LEXICAL_REQUIRED_KEYS):
                        if k in row and row.get(k) is not None:
                            md[k] = row.get(k)
                    rec = {
                        "id": row.get("id"),
                        "doc_id": row.get("doc_id"),
                        "text": text,
                        "metadata": md,
                    }
                    out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            tmp_path.replace(cache_path)
            _write_lexical_schema(cache_path)
        except Exception:
            try:
                if tmp_path.exists():
                    tmp_path.unlink()
            except Exception:
                pass

        # 重新读一次缓存
        docs = _read_lexical_cache(cache_path)
        if docs and ACL_ENABLED and not _lexical_cache_schema_ok(cache_path):
            # 重建失败、手里只剩旧格式缓存：宁可关掉词法路，也不能越权
            print(f"[BM25] 词法缓存重建失败且旧缓存缺少权限字段，ACL 已开启，本次关闭词法路: {cache_path}")
            return None

    # 父块只用于上下文扩展，不参与 BM25 统计（与 retrieval.build_lexical 一致）
    docs = [node for node in docs if (node.metadata or {}).get("node_level") != "parent"]
    if not docs:
        return None

    tfs: list[Counter] = []
    df: Counter = Counter()
    inverted: dict[str, list[int]] = {}
    total_len = 0
    for i, node in enumerate(docs):
        tokens = _tokenize(node.text)
        tf = Counter(tokens)
        tfs.append(tf)
        total_len += sum(tf.values())
        for term in tf.keys():
            df[term] += 1
            inverted.setdefault(term, []).append(i)
    avgdl = total_len / max(len(docs), 1)
    return _Bm25Index(docs=docs, tfs=tfs, df=df, avgdl=avgdl, inverted=inverted)

def build_index(llm_model: str, *, llm=None, collection=None, embed_model=None):
    if llm is None:
        _configure_llm(llm_model)
    else:
        Settings.llm = llm
    collection = collection or COLLECTION
    # Embedding 后端由 EMBED_BACKEND 决定（local=Ollama，api=OpenAI 兼容）
    configured_embedding = embed_model or build_embed_model()
    Settings.embed_model = configured_embedding

    # Milvus 向量字段需要显式维度；优先 EMBED_DIM，未配置时实际请求一次探测
    embedding_field = os.getenv("MILVUS_EMBEDDING_FIELD", "embedding")
    embed_dim = get_embedding_dim(Settings.embed_model)
    if embed_dim is None:
        dim_env = os.getenv("MILVUS_DIM")
        if dim_env:
            try:
                embed_dim = int(dim_env)
            except Exception:
                embed_dim = None

    if not isinstance(embed_dim, int) or embed_dim <= 0:
        current_model = os.getenv("EMBED_MODEL") or OLLAMA_EMBED_MODEL
        raise RuntimeError(
            "无法推断 embedding 维度（Milvus 需要 dim 才能创建/校验向量字段）。"
            f"\n- 当前 EMBED_BACKEND={EMBED_BACKEND}, 模型={current_model}"
            "\n- 请确认 embedding 服务可访问，或手动设置环境变量 EMBED_DIM（例如：EMBED_DIM=1024）"
        )

    async def _init_vector_store() -> MilvusVectorStore:
        return MilvusVectorStore(
            uri=MILVUS_URI,
            collection_name=collection,
            dim=embed_dim,
            embedding_field=embedding_field,
        )

    # `MilvusVectorStore` 内部会创建 `AsyncMilvusClient`，其初始化需要“正在运行”的事件循环。
    # 这里用一个短生命周期事件循环来完成初始化，避免脚本模式下报错。
    try:
        asyncio.get_running_loop()
        has_running_loop = True
    except RuntimeError:
        has_running_loop = False

    if has_running_loop:
        loop = asyncio.get_event_loop()
        vector_store = loop.run_until_complete(_init_vector_store())
    else:
        loop = asyncio.new_event_loop()
        try:
            asyncio.set_event_loop(loop)
            vector_store = loop.run_until_complete(_init_vector_store())
        finally:
            asyncio.set_event_loop(None)
            loop.close()

    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    if EMBED_BACKEND == "api":
        from pcb_rag.api_clients import get_embedding_profile
        from pcb_rag.embedding_contract import validate_embedding_profile

        collection_info = vector_store.client.describe_collection(collection)
        validate_embedding_profile(collection_info.get("description", ""), get_embedding_profile(embed_dim), query_only=True)
    return VectorStoreIndex.from_vector_store(vector_store=vector_store, storage_context=storage_context,
                                               embed_model=configured_embedding)

# ---------------------------------------------------------------------------
# GraphRAG / P2 运行时装配（图检索、权限复核、上下文压缩）
# ---------------------------------------------------------------------------
# 图邻域扩展追加的额外事实条数上限
GRAPH_EXPAND_MAX = int(os.getenv("GRAPH_EXPAND_MAX", "2"))

_GRAPH_STATE: dict = {"graph": None, "retriever": None}


class _GraphAugmentedRetriever(BaseRetriever):
    """在任意基础 retriever 之上叠加图检索融合。

    Fusion / 纯向量分支把 retriever 交给 ``RetrieverQueryEngine`` 自动完成
    「检索 → 后处理 → 生成」，没有插入点，因此用包装器的 ``_retrieve`` 承接。
    """

    _base: Any = PrivateAttr()

    def __init__(self, base: Any, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._base = base

    def _retrieve(self, query_bundle: QueryBundle) -> list:
        nodes = self._base._retrieve(query_bundle)
        return _graph_augment(query_bundle.query_str, nodes)


class _AclPostprocessor(BaseNodePostprocessor):
    """内存侧权限复核：向量库过滤条件若被服务端忽略，这里兜底拦截。"""

    @classmethod
    def class_name(cls) -> str:
        return "AclPostprocessor"

    def _postprocess_nodes(self, nodes=None, query_bundle=None):
        return filter_nodes(nodes or [], current_principal())


class _CompressionPostprocessor(BaseNodePostprocessor):
    """上下文压缩：去重 → 抽取式压缩 → 字符预算裁剪（不消耗 LLM）。"""

    @classmethod
    def class_name(cls) -> str:
        return "CompressionPostprocessor"

    def _postprocess_nodes(self, nodes=None, query_bundle=None):
        query = query_bundle.query_str if query_bundle is not None else ""
        return compress_pipeline(nodes or [], query)


def _init_graph():
    """加载知识图谱；未启用或文件缺失时返回 ``(None, None)``，检索自动降级。"""

    if not GRAPH_RAG_ENABLED:
        return None, None

    try:
        with span("graph.load"):
            graph = KnowledgeGraph.load()
    except Exception as exc:
        record_event("graph.load_failed", error=str(exc)[:200])
        return None, None

    if graph is None or not graph.nodes:
        print("[GraphRAG] 未找到可用图谱（可先运行入库脚本构建），本次按无图模式运行")
        return None, None

    stats = graph.stats()
    print(
        f"[GraphRAG] 已加载图谱: 实体={stats['entities']}, 关系={stats['relations']}, "
        f"社区={stats['communities']}, hop={GRAPH_HOP}, 融合权重={GRAPH_WEIGHT}"
    )
    return graph, GraphRetriever(graph)


def _graph_augment(query: str, nodes: list) -> list:
    """把图检索结果与邻域事实融合进召回结果（未加载图谱时为 no-op）。"""

    graph = _GRAPH_STATE.get("graph")
    retriever = _GRAPH_STATE.get("retriever")
    if not GRAPH_RAG_ENABLED or graph is None or retriever is None or not nodes:
        return nodes

    try:
        graph_nodes = retriever.retrieve(query, top_k=GRAPH_TOP_K)
        if graph_nodes:
            nodes = fuse_with_graph(nodes, graph_nodes, graph_weight=GRAPH_WEIGHT)
            counter("graph.fused_nodes", len(graph_nodes))
            print(f"[GraphRAG] 图检索补充 {len(graph_nodes)} 条关系证据")
        nodes = expand_nodes_with_graph(nodes, graph, max_extra=GRAPH_EXPAND_MAX)
    except Exception as exc:
        record_event("graph.augment_failed", error=str(exc)[:200])
    return nodes


def _wrap_with_graph(base):
    """用图融合包装基础 retriever；未启用图时原样返回，避免额外开销。"""

    if not GRAPH_RAG_ENABLED or _GRAPH_STATE.get("graph") is None:
        return base
    return _GraphAugmentedRetriever(base)


def _aux_postprocessors() -> list:
    """P2 辅助后处理器：权限复核 + 上下文压缩（按开关动态组装）。"""

    processors: list = []
    if ACL_ENABLED:
        processors.append(_AclPostprocessor())
    if COMPRESSION_ENABLED:
        processors.append(_CompressionPostprocessor())
    return processors


def main():
    from pcb_rag.cli import main as cli_main
    return cli_main()

if __name__ == "__main__":
    main()
