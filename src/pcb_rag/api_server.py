"""
PCB-RAG Knowledge API Service
=============================
将项目中完整的优化检索与治理能力（混合检索、BM25+、Rerank、GraphRAG、PageIndex 目录树、
CRAG 门控、Multi-Vector、引用核验、输入清洗与存储回收）封装为独立 FastAPI 服务，
同时内置 Web 问答台（``/ui``）、运维管理台（``/manage``）、MCP Streamable HTTP（``/mcp``）
以及生产级状态监控与探针体系（``/health/*``、``/metrics/prometheus``、``/api/admin/monitoring``）。

启动方式：
    pcb-rag-api
    或 python -m pcb_rag.api_server
    或 uvicorn pcb_rag.api_server:app --host 0.0.0.0 --port 8000 --loop asyncio
"""

# ---------------------------------------------------------------------------
# 0. 最先加载项目环境变量与镜像配置（必须在任何 HF / 模型导入之前执行）
# ---------------------------------------------------------------------------
import os

from pcb_rag.env_loader import load_project_env
from pcb_rag.usage import model_stream

load_project_env()

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import asyncio
import logging
import secrets
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional

import uvicorn
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

# ---------------------------------------------------------------------------
# 1. 从 query.py 及各核心模块导入共享组件
# ---------------------------------------------------------------------------
from pcb_rag.api_clients import describe_backends
from pcb_rag.cache import all_cache_stats, embed_query_for_cache, get_cache
from pcb_rag.compression import describe_compression
from pcb_rag.conversation import (
    generate_answer_with_history as _generate_answer_with_history,
    prepare_with_history,
    rewrite_query_with_history as _rewrite_query_with_history,
)
from pcb_rag.graph_rag import describe_graph
from pcb_rag.monitoring import (
    build_monitoring_snapshot,
    collect_component_status,
    collect_runtime_resources,
    evaluate_alerts,
    get_traffic_monitor,
    overall_health_status,
    query_recent_traces,
    render_prometheus_metrics,
)
from pcb_rag.observability import (
    describe_observability,
    metrics_snapshot,
)
from pcb_rag.query import (
    CHUNK_EXPAND_ENABLED,
    CITATION_ENABLED,
    FUSION_NUM_QUERIES,
    HYDE_ENABLED,
    RECALL_TOP_K,
    RERANK_TOP_N,
    SELF_RAG_ENABLED,
    MetadataMode,
    Settings,
    extract_citations,
    format_answer_with_citations,
    format_self_rag_result,
    self_rag_query,
)
from pcb_rag.retrieval import get_pipeline
from pcb_rag.security import (
    ACL_ENABLED,
    current_principal,
    describe_acl,
    validate_acl_security,
)
from pcb_rag.service_runtime import RequestBoundaryMiddleware
from pcb_rag.sessions import SessionManager, principal_from_token

# ---------------------------------------------------------------------------
# 2. 日志配置
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("pcb-rag-api")

# ---------------------------------------------------------------------------
# 3. API 鉴权 Token（主环境变量 RAG_API_TOKEN，过渡兼容旧版 DIFY_API_TOKEN）
# ---------------------------------------------------------------------------
_DEFAULT_API_TOKEN = "change-me"


def _load_api_token() -> tuple[str, bool]:
    primary = os.getenv("RAG_API_TOKEN", "").strip()
    if primary:
        return primary, False
    legacy = os.getenv("DIFY_API_TOKEN", "").strip()
    if legacy:
        return legacy, True
    return _DEFAULT_API_TOKEN, False


API_TOKEN, _USING_LEGACY_TOKEN_ENV = _load_api_token()


def _assert_token_configured() -> None:
    """启动自检：Token 未配置或仍为占位默认值时 fail-fast 拒绝启动。"""
    if not API_TOKEN or API_TOKEN == _DEFAULT_API_TOKEN:
        raise RuntimeError(
            "RAG_API_TOKEN 未配置（当前值：" + (API_TOKEN or "<empty>") + "）。"
            "默认占位值等于无鉴权，服务拒绝启动。请在 .env 或环境变量中设置强随机 Token。"
        )
    if _USING_LEGACY_TOKEN_ENV and not os.getenv("RAG_API_TOKEN", "").strip():
        logger.warning(
            "[Deprecation] 检测到旧版环境变量 DIFY_API_TOKEN，建议尽快改名为 RAG_API_TOKEN。"
        )
    if len(API_TOKEN) < 16:
        logger.warning(
            "[Security] RAG_API_TOKEN 长度 < 16，建议使用至少 16 位的随机串。"
        )


# ---------------------------------------------------------------------------
# 3b. 会话管理器（服务端对话记忆）
# ---------------------------------------------------------------------------
SESSION_EXPIRE_MINUTES = int(os.getenv("SESSION_EXPIRE_MINUTES", "60"))
SESSION_MAX_COUNT = int(os.getenv("SESSION_MAX_COUNT", "1000"))
SESSION_CLEANUP_INTERVAL = int(os.getenv("SESSION_CLEANUP_INTERVAL", "300"))
SESSION_STORE = os.getenv("SESSION_STORE", "memory").strip().lower()
SESSION_DB_PATH = os.getenv("SESSION_DB_PATH", "./data/sessions.db")

_session_manager: Optional[SessionManager] = None


def get_session_manager() -> SessionManager:
    """获取全局会话管理器单例。"""
    global _session_manager
    if _session_manager is None:
        _session_manager = SessionManager()
    return _session_manager


# ---------------------------------------------------------------------------
# 4. 全局检索管道状态与生命周期
# ---------------------------------------------------------------------------
_app_state: dict = get_pipeline().state


def _initialize_retrieval_engine():
    get_pipeline().initialize()


def _maybe_reload_lexical_index():
    get_pipeline().refresh()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """FastAPI 生命周期：启动时完成安全自检与索引初始化，关闭时释放后台任务。"""
    _assert_token_configured()
    _acl_problem = validate_acl_security()
    if _acl_problem:
        raise RuntimeError(_acl_problem)
    if not CORS_ALLOW_ORIGINS:
        logger.info("[CORS] 未配置 CORS_ALLOW_ORIGINS，不下发跨域头（同源 / 服务端调用不受影响）")

    _initialize_retrieval_engine()
    get_pipeline().refresh()

    _session_cleanup_task = asyncio.create_task(_session_cleanup_worker())
    logger.info("[Maintenance] 后台保活清理任务已启动 (间隔=%ss)", SESSION_CLEANUP_INTERVAL)

    yield

    _session_cleanup_task.cancel()
    try:
        await _session_cleanup_task
    except asyncio.CancelledError:
        pass
    logger.info("PCB-RAG Knowledge API 服务关闭。")


async def _session_cleanup_worker():
    """后台保活清理任务：定期清理过期会话/孤儿消息、语义缓存过期项/旧版项与日志滚动。"""
    from pcb_rag.cleanup import SAFE_RUNTIME_TARGETS, RetentionPolicy, run_cleanup
    from pcb_rag.config import env_bool
    from pcb_rag.management import JOBS
    from pcb_rag.retrieval import _resolve_vector_store

    interval = int(os.getenv("MAINTENANCE_CLEANUP_INTERVAL", str(SESSION_CLEANUP_INTERVAL)))
    while True:
        try:
            await asyncio.sleep(max(10, interval))
            sm = get_session_manager()
            pipeline = get_pipeline()
            targets = ["sessions", "caches"]
            if env_bool("AUTO_LOG_ROTATION", True):
                targets.append("logs")
            if env_bool("AUTO_RETENTION_CLEANUP", False) and JOBS.status().get("status") != "running":
                targets.extend(["snapshots", "migrations", "vectors", "graph_collections", "multivector", "rerank_db"])
            store = _resolve_vector_store(pipeline.state)
            report = run_cleanup(
                store=pipeline.revisions,
                milvus_client=getattr(store, "client", None),
                collection=pipeline.state.get("collection") or pipeline.config.collection,
                session_manager=sm,
                policy=RetentionPolicy.from_env(),
                targets=targets,
                dry_run=False,
            )
            totals = report["totals"]
            if totals["deleted"] > 0 or totals["reclaimed_bytes"] > 0:
                logger.info(
                    "[MaintenanceCleanup] targets=%s deleted=%s reclaimed_bytes=%s",
                    ",".join(targets),
                    totals["deleted"],
                    totals["reclaimed_bytes"],
                )
        except asyncio.CancelledError:
            break
        except Exception as e:
            logger.error("[MaintenanceCleanup] 清理任务异常: %s", e)
            try:
                sm = get_session_manager()
                if SAFE_RUNTIME_TARGETS:
                    sm.cleanup_expired(all_owners=True)
            except Exception:
                pass


# ---------------------------------------------------------------------------
# 5. FastAPI 应用与 Web 界面
# ---------------------------------------------------------------------------
app = FastAPI(
    title="PCB-RAG Knowledge API",
    description="PCB 专业工程知识库检索、流式问答、运维治理与状态监控服务",
    version="2.0.0",
    lifespan=lifespan,
)

_WEBUI_DIR = Path(__file__).resolve().parent / "webui"
_WEBUI_INDEX = _WEBUI_DIR / "index.html"
_WEBUI_MANAGE = _WEBUI_DIR / "manage.html"
_FAVICON_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">'
    '<rect width="32" height="32" rx="7" fill="#0F5C4D"/>'
    '<path d="M9 10h8v4h6M9 22h6v-4h8" stroke="#E5C07B" stroke-width="2.2" fill="none" stroke-linecap="round" stroke-linejoin="round"/>'
    '<circle cx="9" cy="10" r="2.3" fill="#FAF9F6"/>'
    '<circle cx="23" cy="14" r="2.3" fill="#FAF9F6"/>'
    '<circle cx="9" cy="22" r="2.3" fill="#FAF9F6"/>'
    '<circle cx="23" cy="18" r="2.3" fill="#FAF9F6"/>'
    "</svg>"
)


@app.get("/", include_in_schema=False)
@app.get("/ui", include_in_schema=False)
def web_ui():
    """返回 Web 问答界面。"""
    if not _WEBUI_INDEX.is_file():
        raise HTTPException(
            status_code=404,
            detail="Web 界面文件缺失：src/pcb_rag/webui/index.html",
        )
    return FileResponse(_WEBUI_INDEX, media_type="text/html")


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    """返回品牌化 SVG 图标，避免浏览器默认请求 404。"""
    return Response(
        content=_FAVICON_SVG,
        media_type="image/svg+xml",
        headers={"Cache-Control": "public, max-age=86400"},
    )


@app.get("/manage", include_in_schema=False)
def management_ui():
    """返回运维监控与知识库管理台。"""
    if not _WEBUI_MANAGE.is_file():
        raise HTTPException(
            status_code=404,
            detail="管理界面文件缺失：src/pcb_rag/webui/manage.html",
        )
    return FileResponse(_WEBUI_MANAGE, media_type="text/html")


CORS_ALLOW_ORIGINS = [
    o.strip() for o in os.getenv("CORS_ALLOW_ORIGINS", "").split(",") if o.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ALLOW_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=[
        "Authorization",
        "Content-Type",
        "X-Trace-Id",
        "MCP-Protocol-Version",
        "Mcp-Method",
        "Mcp-Name",
    ],
)
app.add_middleware(RequestBoundaryMiddleware)


# ---------------------------------------------------------------------------
# 6. 检索与问答数据模型
# ---------------------------------------------------------------------------
class Record(BaseModel):
    content: str
    score: float
    title: str = ""
    metadata: dict = Field(default_factory=dict)


class RetrieveReq(BaseModel):
    query: str = Field(description="用户检索文本", max_length=8000)
    top_k: int = Field(default=5, ge=1, le=100, description="返回的最大证据条数")
    score_threshold: float = Field(default=0.0, ge=0.0, description="最低得分阈值")
    score_threshold_enabled: bool = Field(default=False, description="是否启用得分阈值过滤")


class RetrieveRes(BaseModel):
    query: str
    records: List[Record]
    total: int
    revision: str = "legacy"
    elapsed_ms: float = 0.0


# ---------------------------------------------------------------------------
# 7. 鉴权依赖
# ---------------------------------------------------------------------------
def verify_token(authorization: str = Header(None)):
    """验证 Bearer Token（常量时间比较，同时支持 AUTH_TOKEN_PRINCIPALS_FILE 多用户令牌）。"""
    expected = f"Bearer {API_TOKEN}"
    if principal_from_token(authorization) is not None:
        return
    if not authorization or not secrets.compare_digest(authorization, expected):
        raise HTTPException(status_code=401, detail="Unauthorized: Invalid or missing API token.")


# ---------------------------------------------------------------------------
# 8. 核心检索函数
# ---------------------------------------------------------------------------
def _retrieve_nodes(user_query: str, top_k: int = 5, score_threshold: float = 0.0, _no_business_filter=False):
    return get_pipeline().retrieve_nodes(user_query, top_k, score_threshold)


def _cache_scope_for_principal() -> str:
    """语义缓存的隔离域（按租户与访问主体隔离，避免跨租户泄漏）。"""
    if not ACL_ENABLED:
        return ""
    p = current_principal()
    if p.is_admin:
        return "admin"
    return f"{p.tenant_id.lower()}|{p.user_id.lower()}|{p.fingerprint()}"


def retrieve_chunks(user_query: str, top_k: int = 5, score_threshold: float = 0.0) -> List[Record]:
    """执行完整 PCB-RAG 检索管道，返回标准 Record 列表（带按访问主体隔离的语义缓存）。"""
    cache = get_cache("retrieval")
    pipeline = get_pipeline()
    pipeline.refresh()
    revision = pipeline.state.get("revision", "legacy")
    config_key = pipeline.config.fingerprint
    cache_scope = f"{_cache_scope_for_principal()}|revision={revision}|pipeline={config_key}|top_k={top_k}|thr={score_threshold}"
    cache_key = f"{user_query}|top_k={top_k}|thr={score_threshold}"
    query_vec = embed_query_for_cache(user_query)

    cached = cache.get(cache_key, query_vec, scope=cache_scope)
    if isinstance(cached, dict) and cached.get("params") == [top_k, score_threshold] and cached.get("revision") == revision:
        logger.info("[Cache] 检索命中缓存（query=%s...）", user_query[:40])
        return [Record(**item) for item in cached.get("records", [])]

    from pcb_rag.query import build_context_bundle

    nodes = build_context_bundle(_retrieve_nodes(user_query, top_k=top_k, score_threshold=score_threshold)).nodes

    records: List[Record] = []
    for nws in nodes:
        score = float(nws.score) if nws.score is not None else 0.0
        node = nws.node
        content = node.get_content(metadata_mode=MetadataMode.NONE).strip()
        meta: dict = node.metadata if hasattr(node, "metadata") else {}
        source_path: str = meta.get("source_path", "")
        source_name: str = Path(source_path).stem if source_path else meta.get("source_type", "未知来源")
        records.append(
            Record(
                content=content,
                score=round(score, 6),
                title=source_name,
                metadata={
                    "chunk_id": str(node.id_),
                    "revision": meta.get("revision", ""),
                    "section": meta.get("section") or meta.get("parent_title", ""),
                    "page": str(meta.get("page_label") or meta.get("page", "")),
                    "source_path": source_path,
                    "source_type": meta.get("source_type", ""),
                    "vendor": meta.get("vendor", ""),
                    "eda": meta.get("eda", ""),
                },
            )
        )
    if pipeline.state.get("revision", "legacy") != revision:
        return records
    cache.set(
        cache_key,
        {"params": [top_k, score_threshold], "revision": revision, "pipeline": config_key, "records": [r.model_dump() for r in records]},
        query_vec,
        scope=cache_scope,
    )
    logger.info("[Result] 返回 %s 条记录（query=%s...）", len(records), user_query[:40])
    return records


# ---------------------------------------------------------------------------
# 9. 原生标准检索端点：POST /api/retrieve
# ---------------------------------------------------------------------------
@app.post("/api/retrieve", response_model=RetrieveRes, summary="原生知识库检索接口")
def retrieve_api(
    req: RetrieveReq,
    _: str = Depends(verify_token),
):
    """独立标准检索端点：仅执行多路召回、融合与精排，返回结构化证据片段。"""
    raw_query = req.query.strip()
    if not raw_query:
        raise HTTPException(status_code=400, detail="query 不能为空")

    threshold = req.score_threshold if req.score_threshold_enabled else 0.0
    t0 = time.perf_counter()
    try:
        records = retrieve_chunks(
            user_query=raw_query,
            top_k=req.top_k,
            score_threshold=threshold,
        )
    except Exception as e:
        logger.error("[Error] 检索异常: %s", e, exc_info=True)
        raise _api_error(e) from e

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    revision = str(get_pipeline().state.get("revision", "legacy"))
    return RetrieveRes(
        query=raw_query,
        records=records,
        total=len(records),
        revision=revision,
        elapsed_ms=elapsed_ms,
    )


# ---------------------------------------------------------------------------
# 10. 问答端点：/api/ask、/api/chat、/api/ask/stream
# ---------------------------------------------------------------------------
class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="ignore")

    role: str = Field(default="user", description="角色：user 或 assistant")
    content: str = Field(default="", description="消息内容")


class AskReq(BaseModel):
    query: str = Field(description="用户问题", max_length=8000)
    session_id: Optional[str] = Field(
        default=None,
        description="可选会话 ID；传入后自动读取并回写服务端多轮记忆（同时校验会话归属权）",
    )
    top_k: int = Field(default=5, ge=1, le=20, description="检索 chunk 数量")
    score_threshold: float = Field(default=0.0, ge=0.0, description="最低得分阈值")
    score_threshold_enabled: bool = Field(default=False)
    use_self_rag: bool = Field(default=False, description="是否启用 Self-RAG 自反思迭代")
    chat_history: Optional[List[ChatMessage]] = Field(
        default=None,
        description="可选客户端传入的对话历史（按时间顺序排列的 user/assistant 消息列表）",
    )


class AnswerDiagnostics(BaseModel):
    citations: List[dict] = Field(default_factory=list)
    invalid_citations: List[int] = Field(default_factory=list)
    budget: dict = Field(default_factory=dict)
    revision: str = "legacy"
    routes: dict = Field(default_factory=dict)
    timings: dict = Field(default_factory=dict)
    degraded: List[str] = Field(default_factory=list)
    usage: List[dict] = Field(default_factory=list)


def _pipeline_llm():
    return get_pipeline().llm or Settings.llm


def _api_error(error):
    from pcb_rag.rerank_control import RerankStopped
    from pcb_rag.runtime import DeadlineExceeded, WorkRejected
    from pcb_rag.sessions import SessionAccessDenied
    from pcb_rag.usage import UsageBudgetExceeded

    if isinstance(error, (DeadlineExceeded, SessionAccessDenied)):
        raise error
    if isinstance(error, HTTPException):
        return error
    if isinstance(error, (WorkRejected, UsageBudgetExceeded)):
        return HTTPException(status_code=429, detail=str(error))
    if isinstance(error, RerankStopped):
        return HTTPException(status_code=503, detail="重排服务已停止，请检查用量与服务状态")
    if isinstance(error, ValueError):
        return HTTPException(status_code=400, detail=str(error))
    return HTTPException(status_code=500, detail="问答处理失败，请使用 trace ID 检查服务日志")


def _answer_request(raw_query, history, top_k, threshold, use_self_rag):
    from pcb_rag.config import env_bool
    from pcb_rag.runtime import current_control

    llm = _pipeline_llm()
    try:
        search_query = _rewrite_query_with_history(raw_query, history, llm) if history else raw_query
        if use_self_rag and SELF_RAG_ENABLED:
            class Retriever:
                def retrieve(self, value):
                    return _retrieve_nodes(search_query if value == raw_query else value, top_k, threshold)

            result = self_rag_query(raw_query, Retriever(), llm=llm)
            answer = format_self_rag_result(result, show_history=False)
        else:
            nodes = _retrieve_nodes(search_query, top_k, threshold)
            result = _generate_answer_with_history(raw_query, nodes, history, llm)
            answer = format_answer_with_citations(result, verbose=False)
        bundle = result["evidence_bundle"]
        control = current_control()
        verify_citations = env_bool("CITATION_VERIFY_ENABLED", True)
        verify_llm = llm if (verify_citations and env_bool("CITATION_VERIFY_LLM", False)) else None
        citations = (
            result["citations"]
            if "citations" in result and (not verify_citations or result.get("citation_verification") is not None)
            else bundle.citations(result["answer"], verify=verify_citations, llm=verify_llm)
        )
        return {
            "answer": answer,
            "sources": [entry["source_path"] for entry in bundle.sources],
            "records": [
                Record(
                    content=entry["text"],
                    score=entry["score"],
                    title=entry["source_name"],
                    metadata={
                        "citation_id": entry["index"],
                        "chunk_id": entry["chunk_id"],
                        "source_path": entry["source_path"],
                        "section": entry["section"],
                        "revision": entry["metadata"].get("revision", ""),
                        "page": str(entry["metadata"].get("page_label", "")),
                    },
                )
                for entry in bundle.entries
            ],
            "rewritten_query": search_query if search_query != raw_query else None,
            "citations": citations,
            "invalid_citations": bundle.invalid_citations(result["answer"]),
            "budget": bundle.budget,
            "revision": control.revision if control else get_pipeline().state.get("revision", "legacy"),
            "routes": dict(control.routes) if control else {},
            "timings": dict(control.timings) if control else {},
            "degraded": list(dict.fromkeys(control.degraded)) if control else [],
            "usage": list(control.usage) if control else [],
        }
    except Exception as error:
        logger.exception("answer request failed")
        raise _api_error(error) from error


class AskRes(AnswerDiagnostics):
    answer: str
    sources: List[str] = Field(default_factory=list)
    records: List[Record] = Field(default_factory=list)
    rewritten_query: Optional[str] = Field(default=None, description="经历史改写后的独立查询")


@app.post("/api/ask", response_model=AskRes, summary="全链路问答接口（检索 + LLM 合成，支持多轮对话）")
def ask_rag(req: AskReq, _: str = Depends(verify_token)):
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="query 不能为空")
    raw_query = req.query.strip()
    active_session_id = None
    history = [m.model_dump() for m in req.chat_history or []]
    if req.session_id:
        sm = get_session_manager()
        active_session_id, _ = sm.get_or_create(req.session_id)
        history = sm.get_history(active_session_id)
    payload = _answer_request(
        raw_query,
        history,
        req.top_k,
        req.score_threshold if req.score_threshold_enabled else 0.0,
        req.use_self_rag,
    )
    if active_session_id:
        sm = get_session_manager()
        sm.add_message(active_session_id, "user", raw_query)
        sm.add_message(active_session_id, "assistant", payload["answer"])
    return AskRes(**payload)


class ChatReq(BaseModel):
    query: str = Field(description="用户问题", max_length=8000)
    session_id: Optional[str] = Field(default=None, description="会话 ID（首次可省略）")
    top_k: int = Field(default=5, ge=1, le=20, description="检索 chunk 数量")
    score_threshold: float = Field(default=0.0, ge=0.0, description="最低得分阈值")
    score_threshold_enabled: bool = Field(default=False)
    use_self_rag: bool = Field(default=False, description="是否启用 Self-RAG 自反思迭代")


class ChatRes(AnswerDiagnostics):
    answer: str
    session_id: str = Field(description="会话 ID")
    is_new_session: bool = Field(description="是否为新创建的会话")
    sources: List[str] = Field(default_factory=list)
    records: List[Record] = Field(default_factory=list)
    rewritten_query: Optional[str] = Field(default=None, description="经历史改写后的独立查询")


@app.post("/api/chat", response_model=ChatRes, summary="带会话记忆的问答接口")
def chat_rag(req: ChatReq, _: str = Depends(verify_token)):
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="query 不能为空")
    sm = get_session_manager()
    session_id, is_new = sm.get_or_create(req.session_id)
    payload = _answer_request(
        req.query.strip(),
        sm.get_history(session_id),
        req.top_k,
        req.score_threshold if req.score_threshold_enabled else 0.0,
        req.use_self_rag,
    )
    sm.add_message(session_id, "user", req.query.strip())
    sm.add_message(session_id, "assistant", payload["answer"])
    return ChatRes(**payload, session_id=session_id, is_new_session=is_new)


@app.post("/api/chat/plain", response_class=Response, summary="带会话记忆的纯文本问答接口")
def chat_rag_plain(req: ChatReq, _: str = Depends(verify_token)):
    result = chat_rag(req, _)
    return Response(
        content=result.answer,
        media_type="text/plain; charset=utf-8",
        headers={"X-Session-ID": result.session_id, "X-Is-New-Session": str(result.is_new_session).lower()},
    )


@app.post("/api/ask/plain", response_class=Response, summary="纯文本问答接口（供脚本与自动化工作流直接消费）")
def ask_rag_plain(req: AskReq, _: str = Depends(verify_token)):
    return Response(content=ask_rag(req, _).answer, media_type="text/plain; charset=utf-8")


@app.post("/api/ask/stream", summary="流式问答接口（SSE）")
def ask_rag_stream(
    req: AskReq,
    _: str = Depends(verify_token),
):
    """SSE 流式问答，按序推送 ``sources`` → ``token`` → ``citations`` → ``done``（异常推送 ``error``）。"""
    import json as _json

    if not req.query.strip():
        raise HTTPException(status_code=400, detail="query 不能为空")

    threshold = req.score_threshold if req.score_threshold_enabled else 0.0
    raw_query = req.query.strip()
    active_session_id: Optional[str] = None
    history_dicts = [m.model_dump() for m in req.chat_history] if req.chat_history else []
    if req.session_id:
        sm = get_session_manager()
        active_session_id, _ = sm.get_or_create(req.session_id)
        history_dicts = sm.get_history(active_session_id)

    def _sse(event: str, payload: dict) -> str:
        return f"event: {event}\ndata: {_json.dumps(payload, ensure_ascii=False)}\n\n"

    def _serialize_sources(bundle, rewritten: Optional[str], *, self_rag: bool = False) -> dict:
        payload = {
            "sources": [info.get("source_path", "") for info in bundle.sources],
            "citations": [
                {
                    "index": info.get("index"),
                    "source_name": info.get("source_name", ""),
                    "section": info.get("section", ""),
                    "chunk_id": info.get("chunk_id", ""),
                    "snippet": info.get("snippet", ""),
                    "score": info.get("score", 0.0),
                    "tokens": info.get("tokens", 0),
                    "truncated": info.get("truncated", False),
                }
                for info in bundle.sources
            ],
            "rewritten_query": rewritten,
        }
        if active_session_id:
            payload["session_id"] = active_session_id
        if self_rag:
            payload["self_rag"] = True
        return payload

    def _persist_turn(answer_text: str) -> None:
        if not active_session_id or not answer_text:
            return
        try:
            sm_inner = get_session_manager()
            sm_inner.add_message(active_session_id, "user", raw_query)
            sm_inner.add_message(active_session_id, "assistant", answer_text)
        except Exception as exc:
            logger.warning("[Session] 流式会话落盘失败: %s", exc)

    def _generate():
        try:
            from pcb_rag.runtime import current_control

            llm = _pipeline_llm()
            search_query = raw_query
            if history_dicts:
                search_query = _rewrite_query_with_history(raw_query, history_dicts, llm)
            rewritten = search_query if search_query != raw_query else None

            if req.use_self_rag and SELF_RAG_ENABLED:
                class _StreamRetriever:
                    def retrieve(self, value):
                        return _retrieve_nodes(search_query if value == raw_query else value, req.top_k, threshold)

                result = self_rag_query(raw_query, _StreamRetriever(), llm=llm)
                bundle = result["evidence_bundle"]
                answer = format_self_rag_result(result, show_history=False)
                yield _sse("sources", _serialize_sources(bundle, rewritten, self_rag=True))
                if answer:
                    yield _sse("token", {"text": answer})
                if CITATION_ENABLED and answer:
                    try:
                        yield _sse(
                            "citations",
                            {
                                "citations": extract_citations(answer, bundle),
                                "invalid_citations": bundle.invalid_citations(answer),
                            },
                        )
                    except Exception:
                        pass
                _persist_turn(answer)
                control = current_control()
                done_payload = {
                    "answer_length": len(answer),
                    "budget": bundle.budget,
                    "degraded": list(dict.fromkeys(control.degraded)) if control else [],
                    "routes": control.routes if control else {},
                    "timings": control.timings if control else {},
                    "usage": control.usage if control else [],
                    "self_rag": True,
                }
                if active_session_id:
                    done_payload["session_id"] = active_session_id
                yield _sse("done", done_payload)
                return

            nodes = _retrieve_nodes(
                user_query=search_query,
                top_k=req.top_k,
                score_threshold=threshold,
            )
            prepared = prepare_with_history(raw_query, nodes, history_dicts, llm)
            bundle = prepared.evidence
            yield _sse("sources", _serialize_sources(bundle, rewritten))

            prompt = prepared.prompt
            if not bundle.entries:
                empty_answer = "根据提供的文档无法回答该问题，未找到可用证据。"
                yield _sse("token", {"text": empty_answer})
                _persist_turn(empty_answer)
                empty_done = {"answer_length": 0, "budget": bundle.budget}
                if active_session_id:
                    empty_done["session_id"] = active_session_id
                yield _sse("done", empty_done)
                return

            answer_parts: List[str] = []
            stream_failed = False
            try:
                for chunk in model_stream(llm, prompt):
                    delta = getattr(chunk, "delta", None)
                    if delta is None:
                        delta = getattr(chunk, "text", "") or ""
                    if delta:
                        answer_parts.append(delta)
                        yield _sse("token", {"text": delta})
            except Exception as e:
                stream_failed = True
                logger.error("[Error] 流式生成失败: %s", e, exc_info=True)
                yield _sse("error", {"message": f"生成失败: {e}"})

            answer = "".join(answer_parts)
            if not stream_failed:
                _persist_turn(answer)
            if CITATION_ENABLED and answer:
                try:
                    yield _sse(
                        "citations",
                        {
                            "citations": extract_citations(answer, bundle),
                            "invalid_citations": bundle.invalid_citations(answer),
                        },
                    )
                except Exception:
                    pass

            control = current_control()
            done_payload = {
                "answer_length": len(answer),
                "budget": bundle.budget,
                "degraded": list(dict.fromkeys(control.degraded)) if control else [],
                "routes": control.routes if control else {},
                "timings": control.timings if control else {},
                "usage": control.usage if control else [],
            }
            if active_session_id:
                done_payload["session_id"] = active_session_id
            yield _sse("done", done_payload)
        except Exception as e:
            logger.error("[Error] /api/ask/stream 异常: %s", e, exc_info=True)
            yield _sse("error", {"message": str(e)})

    return StreamingResponse(
        _generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ---------------------------------------------------------------------------
# 11. 会话管理 API 端点
# ---------------------------------------------------------------------------
class SessionCreateRes(BaseModel):
    session_id: str
    message: str = "会话创建成功"


class SessionInfo(BaseModel):
    session_id: str
    message_count: int
    created_at: str
    updated_at: str


class SessionHistoryRes(BaseModel):
    session_id: str
    history: List[dict]
    message_count: int


class SessionListRes(BaseModel):
    sessions: List[SessionInfo]
    total_count: int


@app.post("/api/session/create", response_model=SessionCreateRes, summary="创建新会话")
def create_session(_: str = Depends(verify_token)):
    sm = get_session_manager()
    return SessionCreateRes(session_id=sm.create_session())


@app.get("/api/session/{session_id}", response_model=SessionHistoryRes, summary="获取会话历史")
def get_session_history(session_id: str, _: str = Depends(verify_token)):
    sm = get_session_manager()
    if not sm.exists(session_id):
        raise HTTPException(status_code=404, detail=f"会话 {session_id} 不存在")
    history = sm.get_history(session_id)
    return SessionHistoryRes(session_id=session_id, history=history, message_count=len(history))


@app.delete("/api/session/{session_id}", summary="删除会话")
def delete_session(session_id: str, _: str = Depends(verify_token)):
    sm = get_session_manager()
    if sm.delete_session(session_id):
        return {"message": f"会话 {session_id} 已删除", "session_id": session_id}
    raise HTTPException(status_code=404, detail=f"会话 {session_id} 不存在")


@app.post("/api/session/{session_id}/clear", summary="清空会话历史")
def clear_session_history(session_id: str, _: str = Depends(verify_token)):
    sm = get_session_manager()
    if sm.clear_session(session_id):
        return {"message": f"会话 {session_id} 历史已清空", "session_id": session_id}
    raise HTTPException(status_code=404, detail=f"会话 {session_id} 不存在")


@app.get("/api/sessions", response_model=SessionListRes, summary="列出所有会话")
def list_sessions(_: str = Depends(verify_token)):
    sm = get_session_manager()
    sessions = sm.list_sessions()
    return SessionListRes(sessions=[SessionInfo(**s) for s in sessions], total_count=len(sessions))


@app.post("/api/sessions/cleanup", summary="清理过期会话")
def cleanup_sessions(_: str = Depends(verify_token)):
    sm = get_session_manager()
    cleaned = sm.cleanup_expired()
    orphans = sm.cleanup_orphan_messages()
    return {
        "message": f"已清理 {cleaned} 个过期会话",
        "cleaned_count": cleaned,
        "orphan_messages_removed": orphans,
    }


# ---------------------------------------------------------------------------
# 12. 运维治理、数据清洗、存储清理与图谱端点
# ---------------------------------------------------------------------------
def verify_admin(_: str = Depends(verify_token)):
    from pcb_rag import security

    identity_required = (
        security.ACL_ENABLED
        or os.getenv("AUTH_TOKEN_PRINCIPALS_FILE")
        or os.getenv("SESSION_REQUIRE_IDENTITY") == "1"
    )
    if identity_required and not security.current_principal().is_admin:
        raise HTTPException(status_code=403, detail="administrator identity required")


def _session_summary() -> dict:
    sm = get_session_manager()
    return {
        "active_sessions": len(sm.list_sessions()),
        "max_sessions": SESSION_MAX_COUNT,
        "expire_minutes": SESSION_EXPIRE_MINUTES,
    }


def _modern_rag_summary(pipeline) -> dict:
    cfg = pipeline.config
    return {
        "lexical_backend": cfg.lexical_backend,
        "milvus_hybrid_rpc": cfg.milvus_hybrid_rpc,
        "toc_tree_enabled": cfg.toc_enabled,
        "toc_tree_ready": _app_state.get("toc_tree") is not None,
        "crag_enabled": cfg.crag_enabled,
        "multivector_enabled": cfg.multivector_enabled,
        "multivector_ready": _app_state.get("multivector_retriever") is not None,
        "mcp_http_endpoint": "/mcp",
    }


def _ingestion_summary(pipeline) -> dict:
    from pcb_rag.management import JOBS, processing_status

    return dict(processing_status(pipeline.revisions), job=JOBS.status())


@app.get("/api/admin/status", summary="发布版本与处理状态")
def ingestion_status(_: str = Depends(verify_admin)):
    return _ingestion_summary(get_pipeline())


@app.get("/api/admin/documents", summary="文档处理阶段")
def ingestion_documents(offset: int = 0, limit: int = 100, _: str = Depends(verify_admin)):
    from pcb_rag.management import document_status

    if offset < 0 or not 1 <= limit <= 200:
        raise HTTPException(status_code=400, detail="invalid pagination")
    return document_status(get_pipeline().revisions, offset=offset, limit=limit)


@app.post("/api/admin/retry", summary="重试未完成入库")
def retry_ingestion(_: str = Depends(verify_admin)):
    from pcb_rag.management import JOBS

    try:
        return JOBS.retry(get_pipeline().revisions)
    except (OSError, ValueError, RuntimeError) as error:
        raise HTTPException(status_code=409, detail=str(error)) from error


class CleanupReq(BaseModel):
    dry_run: bool = Field(default=True, description="默认仅预览不删除；显式设 false 才执行真实清理")
    targets: Optional[List[str]] = Field(
        default=None,
        description="待清理项列表（snapshots/migrations/vectors/graph_collections/multivector/caches/sessions/logs/rerank_db）",
    )
    keep_snapshots: Optional[int] = Field(default=None, ge=0, le=100)
    keep_previous: Optional[bool] = Field(default=None, description="是否强制保留 previous 回滚版本")
    clear_stale_pending: bool = Field(default=False, description="是否清理超期废弃的 pending 状态指针")
    vacuum_sqlite: Optional[bool] = Field(default=None, description="是否对 SQLite 库执行 VACUUM")


def _execute_admin_cleanup(req: CleanupReq):
    from pcb_rag.cleanup import ALL_TARGETS, RetentionPolicy, run_cleanup
    from pcb_rag.management import JOBS
    from pcb_rag.retrieval import _resolve_vector_store

    targets = [t.strip().lower() for t in (req.targets or ALL_TARGETS) if t.strip()]
    invalid = [t for t in targets if t not in ALL_TARGETS]
    if invalid:
        raise HTTPException(status_code=400, detail=f"invalid cleanup targets: {', '.join(invalid)}")

    storage_targets = {"snapshots", "migrations", "vectors", "graph_collections", "multivector"}
    if not req.dry_run and (set(targets) & storage_targets) and JOBS.status().get("status") == "running":
        raise HTTPException(status_code=409, detail="ingestion job is running; retry cleanup after it completes")

    pipeline = get_pipeline()
    pipeline.refresh()
    store = _resolve_vector_store(pipeline.state)
    policy = RetentionPolicy.from_env(
        keep_snapshots=req.keep_snapshots,
        keep_previous=req.keep_previous,
        clear_stale_pending=req.clear_stale_pending,
        vacuum_sqlite=req.vacuum_sqlite,
    )
    return run_cleanup(
        store=pipeline.revisions,
        milvus_client=getattr(store, "client", None),
        collection=pipeline.state.get("collection") or pipeline.config.collection,
        session_manager=get_session_manager(),
        policy=policy,
        targets=targets,
        dry_run=req.dry_run,
    )


@app.get("/api/admin/cleanup/preview", summary="预览可清理的快照、向量、缓存与日志（只读）")
def preview_cleanup(_: str = Depends(verify_admin)):
    return _execute_admin_cleanup(CleanupReq(dry_run=True))


@app.post("/api/admin/cleanup", summary="执行或预览知识库全链路存储清理（需管理员身份）")
def run_admin_cleanup(req: CleanupReq = CleanupReq(), _: str = Depends(verify_admin)):
    return _execute_admin_cleanup(req)


class CleaningPreviewReq(BaseModel):
    text: Optional[str] = Field(default=None, max_length=200000, description="单段文本试清洗；留空则对 DATA_DIR 做只读体检")
    profile: str = Field(default="pcb_standard", description="配置档案：minimal / pcb_standard / strict")
    disable_stages: List[str] = Field(default_factory=list, description="可选禁用的阶段名")


@app.post("/api/admin/cleaning/preview", summary="输入数据清理框架只读预览（文本试清洗或语料目录体检）")
def preview_input_cleaning(req: CleaningPreviewReq = CleaningPreviewReq(), _: str = Depends(verify_admin)):
    from pcb_rag.cleaning import CleaningProfile, build_default_pipeline, clean_directory

    if req.profile not in {"minimal", "pcb_standard", "strict"}:
        raise HTTPException(status_code=400, detail="profile must be minimal, pcb_standard, or strict")
    profile = CleaningProfile.preset(req.profile)
    pipe = build_default_pipeline(profile)
    for name in req.disable_stages:
        pipe.disable(name)
    if req.text is not None:
        res = pipe.clean_text(req.text, source_path="<api-preview>", profile=profile)
        return {"mode": "text", "cleaned_text": res.document.text, **res.to_summary()}
    data_dir = os.getenv("DATA_DIR", "./data/clear_docs")
    if not Path(data_dir).is_dir():
        raise HTTPException(status_code=404, detail=f"DATA_DIR not found: {data_dir}")
    report = clean_directory(data_dir, pipeline=pipe, profile=profile, dry_run=True)
    return {"mode": "directory", **report}


@app.get("/api/admin/monitoring", summary="全链路状态监控总览（组件健康、并发饱和度、告警、资源与指标）")
def admin_monitoring(
    probe: bool = Query(default=False, description="是否主动探活向量存储连接（略增耗时）"),
    _: str = Depends(verify_admin),
):
    pipeline = get_pipeline()
    return build_monitoring_snapshot(
        app_state=_app_state,
        pipeline=pipeline,
        session_info=_session_summary(),
        ingestion_info=_ingestion_summary(pipeline),
        cache_stats=all_cache_stats(),
        modern_rag=_modern_rag_summary(pipeline),
        metrics=metrics_snapshot(),
        probe=probe,
    )


@app.get("/api/admin/monitoring/traces", summary="近期慢请求、报错与追踪事件查询")
def admin_monitoring_traces(
    limit: int = Query(default=50, ge=1, le=200),
    only_slow: bool = Query(default=False),
    only_errors: bool = Query(default=False),
    _: str = Depends(verify_admin),
):
    return query_recent_traces(limit=limit, only_slow=only_slow, only_errors=only_errors)


@app.get("/api/graph/neighbors", summary="按原文权限查看图谱关系")
def graph_neighbors(entity: str, _: str = Depends(verify_token)):
    from pcb_rag.engine import KnowledgeBase

    if not entity.strip() or len(entity) > 200:
        raise HTTPException(status_code=400, detail="invalid entity")
    pipeline = get_pipeline()
    pipeline.refresh()
    return KnowledgeBase(auto_init=False, pipeline=pipeline).graph_neighbors(entity).to_dict()


# ---------------------------------------------------------------------------
# 13. MCP Streamable HTTP 端点（支持 2024-11-05 ~ 2026-07-28 无状态规范）
# ---------------------------------------------------------------------------
@app.post("/mcp", summary="MCP Streamable HTTP JSON-RPC 2.0 端点")
async def mcp_streamable_http(request: Request, _: str = Depends(verify_token)):
    from pcb_rag.engine import KnowledgeBase
    from pcb_rag.mcp_server import PCBRagMCPServer

    try:
        payload = await request.json()
    except ValueError:
        return JSONResponse(
            status_code=400,
            content={"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}},
        )
    pipeline = get_pipeline()
    kb = KnowledgeBase(auto_init=False, pipeline=pipeline)
    server = PCBRagMCPServer(kb_factory=lambda: kb)
    status_code, resp_headers, body = server.handle_http_request(payload, headers=request.headers)
    if body is None:
        return Response(status_code=status_code, headers=resp_headers)
    return JSONResponse(status_code=status_code, content=body, headers=resp_headers)


@app.get("/mcp", summary="MCP Streamable HTTP 探针与能力声明")
def mcp_streamable_http_info(_: str = Depends(verify_token)):
    from pcb_rag.mcp_server import PROTOCOL_VERSION, SERVER_INFO, SUPPORTED_PROTOCOL_VERSIONS

    return {
        "transport": "streamable-http",
        "stateless": True,
        "protocolVersion": PROTOCOL_VERSION,
        "supportedProtocolVersions": list(SUPPORTED_PROTOCOL_VERSIONS),
        "serverInfo": SERVER_INFO,
    }


# ---------------------------------------------------------------------------
# 14. 生产级健康探针与可观测指标端点
# ---------------------------------------------------------------------------
@app.get("/health/live", summary="存活探针（Liveness，仅校验进程事件循环存活）")
def health_live():
    return {
        "status": "alive",
        "pid": os.getpid(),
        "uptime_seconds": get_traffic_monitor().snapshot()["uptime_seconds"],
    }


@app.get("/health/ready", summary="就绪探针（Readiness，核心索引未就绪时返回 HTTP 503）")
def health_ready():
    index_ready = "index" in _app_state
    bm25_ready = _app_state.get("bm25_index") is not None
    payload = {
        "status": "ready" if (index_ready and bm25_ready) else ("degraded" if index_ready else "not_ready"),
        "index_ready": index_ready,
        "bm25_ready": bm25_ready,
        "rerank_ready": _app_state.get("rerank") is not None,
    }
    return JSONResponse(status_code=200 if index_ready else 503, content=payload)


@app.get("/health", summary="轻量健康检查（LB / 探针用，不含敏感配置）")
def health_check():
    """轻量健康检查：无敏感信息、无需鉴权，返回整体健康级别与关键依赖布尔态。"""
    index_ready = "index" in _app_state
    bm25_ready = _app_state.get("bm25_index") is not None
    rerank_ready = _app_state.get("rerank") is not None
    status = "healthy" if (index_ready and bm25_ready) else ("degraded" if index_ready else "unhealthy")
    return {
        "status": status,
        "ok": index_ready,
        "uptime_seconds": get_traffic_monitor().snapshot()["uptime_seconds"],
        "index_ready": index_ready,
        "bm25_ready": bm25_ready,
        "rerank_ready": rerank_ready,
    }


@app.get("/health/detail", summary="健康检查与状态明细（需鉴权）")
def health_detail(_: str = Depends(verify_token)):
    pipeline = get_pipeline()
    sess = _session_summary()
    traffic = get_traffic_monitor().snapshot()
    resources = collect_runtime_resources()
    ingestion = _ingestion_summary(pipeline)
    metrics_data = metrics_snapshot()
    components = collect_component_status(
        app_state=_app_state,
        pipeline=pipeline,
        session_info=sess,
        ingestion_info=ingestion,
        traffic=traffic,
        resources=resources,
        probe=False,
    )
    alerts = evaluate_alerts(
        components=components,
        traffic=traffic,
        metrics=metrics_data,
        resources=resources,
        session_info=sess,
    )
    overall = overall_health_status(components, alerts)
    return {
        "status": overall,
        "overall_status": overall,
        "uptime_seconds": traffic["uptime_seconds"],
        "alerts_count": len(alerts),
        "alerts": alerts,
        "index_ready": "index" in _app_state,
        "bm25_ready": _app_state.get("bm25_index") is not None,
        "rerank_ready": _app_state.get("rerank") is not None,
        "recall_k": _app_state.get("recall_k"),
        "session_manager": sess,
        "traffic": {
            "inflight": traffic["inflight"],
            "max_concurrent": traffic["max_concurrent"],
            "queued": traffic["queued"],
            "rpm_1m": traffic["rpm_1m"],
            "error_5xx_rate_pct": traffic["window_5m"]["error_5xx_rate_pct"],
        },
        "resources": resources,
        "perf_params": {
            "RECALL_TOP_K": RECALL_TOP_K,
            "RERANK_TOP_N": RERANK_TOP_N,
            "FUSION_NUM_QUERIES": FUSION_NUM_QUERIES,
            "HYDE_ENABLED": HYDE_ENABLED,
            "CHUNK_EXPAND_ENABLED": CHUNK_EXPAND_ENABLED,
        },
        "backends": describe_backends(),
        "cache": all_cache_stats(),
        "graph_rag": describe_graph(_app_state.get("graph")),
        "acl": describe_acl(),
        "compression": describe_compression(),
        "observability": describe_observability(),
        "modern_rag": _modern_rag_summary(pipeline),
    }


def _prometheus_text_response() -> PlainTextResponse:
    pipeline = get_pipeline()
    sess = _session_summary()
    traffic = get_traffic_monitor().snapshot()
    resources = collect_runtime_resources()
    metrics_data = metrics_snapshot()
    components = collect_component_status(
        app_state=_app_state,
        pipeline=pipeline,
        session_info=sess,
        ingestion_info=_ingestion_summary(pipeline),
        traffic=traffic,
        resources=resources,
        probe=False,
    )
    alerts = evaluate_alerts(
        components=components,
        traffic=traffic,
        metrics=metrics_data,
        resources=resources,
        session_info=sess,
    )
    body = render_prometheus_metrics(
        metrics=metrics_data,
        traffic=traffic,
        components=components,
        alerts=alerts,
        resources=resources,
    )
    return PlainTextResponse(body, media_type="text/plain; version=0.0.4; charset=utf-8")


@app.get("/metrics", summary="运行指标（支持 JSON 与 ?format=prometheus 文本格式）")
def metrics(format: str = Query(default="json", description="输出格式：json | prometheus")):
    if format.strip().lower() in {"prometheus", "prom", "text"}:
        return _prometheus_text_response()
    return metrics_snapshot()


@app.get("/metrics/prometheus", summary="Prometheus / OpenMetrics 指标抓取端点", response_class=PlainTextResponse)
def metrics_prometheus():
    return _prometheus_text_response()


# ---------------------------------------------------------------------------
# 15. CLI 启动入口
# ---------------------------------------------------------------------------
def main() -> None:
    uvicorn.run(
        "pcb_rag.api_server:app",
        host=os.getenv("API_HOST", "0.0.0.0"),
        port=int(os.getenv("API_PORT", "8000")),
        log_level="info",
        loop="asyncio",
        reload=False,
    )


if __name__ == "__main__":
    main()
