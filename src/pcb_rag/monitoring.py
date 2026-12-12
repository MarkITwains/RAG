"""服务状态监控引擎：实时流量饱和度、组件探针、规则告警、系统资源与 Prometheus 导出。

纯标准库实现（零重型依赖），向 HTTP API、K8s 探针、Prometheus 与运维管理台提供统一状态视图：
- ``TrafficMonitor``：由 ``RequestBoundaryMiddleware`` 自动喂入实时并发、排队、状态码分布、
  滑动窗口 RPM / 5xx 错误率与近期错误环形缓冲区；
- ``collect_component_status``：聚合向量/词法索引、精排熔断、图谱、目录树、多向量、会话池、
  入库发布状态、并发边界与进程/磁盘资源；
- ``evaluate_alerts``：根据组件与指标自动派生 ``critical`` / ``warning`` 主动告警及排障建议；
- ``render_prometheus_metrics``：输出标准 Prometheus / OpenMetrics ``text/plain; version=0.0.4``；
- ``query_recent_traces``：联合 ``traces.jsonl`` 与近期 HTTP 错误返回可筛选的事件流。
"""

from __future__ import annotations

import os
import shutil
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

__all__ = [
    "TrafficMonitor",
    "build_monitoring_snapshot",
    "collect_component_status",
    "collect_runtime_resources",
    "evaluate_alerts",
    "get_traffic_monitor",
    "overall_health_status",
    "query_recent_traces",
    "render_prometheus_metrics",
]


def _env_float(key: str, default: float) -> float:
    raw = os.getenv(key)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw.strip())
    except ValueError:
        return default


def _read_process_rss_mb() -> Optional[float]:
    """零依赖读取当前进程 RSS 内存（MB）；兼容 Linux/WSL ``/proc/self/status`` 与 ``resource``。"""
    status_path = Path("/proc/self/status")
    if status_path.is_file():
        try:
            for line in status_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return round(int(parts[1]) / 1024.0, 2)
        except Exception:
            pass
    try:
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # Linux 返回 KiB，macOS 返回 Bytes
        divisor = 1024.0 * 1024.0 if os.uname().sysname == "Darwin" else 1024.0
        return round(usage / divisor, 2)
    except Exception:
        return None


def _safe_file_size(path_str: str) -> int:
    if not path_str:
        return 0
    try:
        p = Path(path_str)
        return p.stat().st_size if p.is_file() else 0
    except OSError:
        return 0


class TrafficMonitor:
    """线程安全的实时 HTTP 流量、并发饱和度与错误缓冲区追踪器。"""

    def __init__(self, *, window_seconds: float = 300.0, max_recent_errors: int = 50) -> None:
        self._lock = threading.Lock()
        self._started_at = time.time()
        self._window_seconds = max(30.0, float(window_seconds))
        self._max_concurrent = int(os.getenv("RAG_MAX_CONCURRENT", "8"))
        self._max_queued = int(os.getenv("RAG_MAX_QUEUED", "16"))
        self._inflight = 0
        self._queued = 0
        self._peak_inflight = 0
        self._peak_queued = 0
        self._total_requests = 0
        self._status_classes: Dict[str, int] = {"2xx": 0, "3xx": 0, "4xx": 0, "5xx": 0}
        self._rejected_429 = 0
        self._timeouts_504 = 0
        self._disconnected = 0
        # 滑动窗口事件：(timestamp, status_code, duration_ms, path)
        self._window: Deque[Tuple[float, int, float, str]] = deque(maxlen=10_000)
        self._recent_errors: Deque[Dict[str, Any]] = deque(maxlen=max_recent_errors)

    def configure_limits(self, *, max_concurrent: int, max_queued: int) -> None:
        with self._lock:
            self._max_concurrent = max(1, int(max_concurrent))
            self._max_queued = max(0, int(max_queued))

    def on_queue_enter(self) -> None:
        with self._lock:
            self._queued += 1
            if self._queued > self._peak_queued:
                self._peak_queued = self._queued

    def on_queue_exit(self) -> None:
        with self._lock:
            self._queued = max(0, self._queued - 1)

    def on_inflight_enter(self) -> None:
        with self._lock:
            self._inflight += 1
            if self._inflight > self._peak_inflight:
                self._peak_inflight = self._inflight

    def on_inflight_exit(self) -> None:
        with self._lock:
            self._inflight = max(0, self._inflight - 1)

    def record_request(
        self,
        *,
        method: str,
        path: str,
        status: int,
        duration_ms: float,
        trace_id: str = "",
        detail: str = "",
        disconnected: bool = False,
    ) -> None:
        now = time.time()
        code = int(status)
        if 200 <= code < 300:
            cls = "2xx"
        elif 300 <= code < 400:
            cls = "3xx"
        elif 400 <= code < 500:
            cls = "4xx"
        else:
            cls = "5xx"

        with self._lock:
            self._total_requests += 1
            self._status_classes[cls] = self._status_classes.get(cls, 0) + 1
            if code == 429:
                self._rejected_429 += 1
            elif code == 504:
                self._timeouts_504 += 1
            if disconnected:
                self._disconnected += 1
            self._window.append((now, code, round(float(duration_ms), 2), path))
            self._prune_locked(now)
            if code >= 400:
                self._recent_errors.append(
                    {
                        "ts": round(now, 3),
                        "method": method,
                        "path": path,
                        "status": code,
                        "duration_ms": round(float(duration_ms), 2),
                        "trace_id": trace_id,
                        "detail": detail[:300] if detail else "",
                    }
                )

    def _prune_locked(self, now: float) -> None:
        cutoff = now - self._window_seconds
        while self._window and self._window[0][0] < cutoff:
            self._window.popleft()

    def snapshot(self, *, now: Optional[float] = None) -> Dict[str, Any]:
        ts = time.time() if now is None else float(now)
        with self._lock:
            self._prune_locked(ts)
            win = list(self._window)
            recent_errors = list(self._recent_errors)
            inflight = self._inflight
            queued = self._queued
            max_conc = self._max_concurrent
            max_q = self._max_queued
            peak_inflight = self._peak_inflight
            peak_queued = self._peak_queued
            total = self._total_requests
            classes = dict(self._status_classes)
            rejected_429 = self._rejected_429
            timeouts_504 = self._timeouts_504
            disconnected = self._disconnected
            uptime = max(0.0, ts - self._started_at)

        win_1m = [row for row in win if row[0] >= ts - 60.0]
        win_5m_total = len(win)
        win_5m_5xx = sum(1 for row in win if row[1] >= 500)
        win_5m_4xx = sum(1 for row in win if 400 <= row[1] < 500)
        win_5m_429 = sum(1 for row in win if row[1] == 429)
        win_5m_504 = sum(1 for row in win if row[1] == 504)
        err_5xx_pct = round((win_5m_5xx / win_5m_total) * 100.0, 2) if win_5m_total else 0.0
        util_pct = round((inflight / max(1, max_conc)) * 100.0, 1)

        return {
            "uptime_seconds": round(uptime, 1),
            "inflight": inflight,
            "max_concurrent": max_conc,
            "concurrency_utilization_pct": util_pct,
            "queued": queued,
            "max_queued": max_q,
            "peak_inflight": peak_inflight,
            "peak_queued": peak_queued,
            "total_requests": total,
            "status_classes": classes,
            "rejected_429": rejected_429,
            "timeouts_504": timeouts_504,
            "disconnected": disconnected,
            "rpm_1m": len(win_1m),
            "window_5m": {
                "requests": win_5m_total,
                "errors_4xx": win_5m_4xx,
                "errors_5xx": win_5m_5xx,
                "rejected_429": win_5m_429,
                "timeouts_504": win_5m_504,
                "error_5xx_rate_pct": err_5xx_pct,
            },
            "recent_errors": recent_errors[-20:],
        }

    def reset(self) -> None:
        with self._lock:
            self._inflight = 0
            self._queued = 0
            self._peak_inflight = 0
            self._peak_queued = 0
            self._total_requests = 0
            self._status_classes = {"2xx": 0, "3xx": 0, "4xx": 0, "5xx": 0}
            self._rejected_429 = 0
            self._timeouts_504 = 0
            self._disconnected = 0
            self._window.clear()
            self._recent_errors.clear()


_traffic_monitor = TrafficMonitor()


def get_traffic_monitor() -> TrafficMonitor:
    return _traffic_monitor


def collect_runtime_resources(data_dir: Optional[str] = None) -> Dict[str, Any]:
    """收集进程内存、数据目录磁盘空间与可观测日志体积。"""
    from pcb_rag import observability

    probe_dir = Path(data_dir or os.getenv("DATA_DIR", "./data/clear_docs")).resolve()
    while not probe_dir.exists() and probe_dir.parent != probe_dir:
        probe_dir = probe_dir.parent

    disk: Dict[str, Any] = {}
    try:
        du = shutil.disk_usage(probe_dir)
        free_pct = round((du.free / max(1, du.total)) * 100.0, 2)
        disk = {
            "path": str(probe_dir),
            "total_gb": round(du.total / (1024**3), 2),
            "used_gb": round(du.used / (1024**3), 2),
            "free_gb": round(du.free / (1024**3), 2),
            "free_pct": free_pct,
        }
    except OSError:
        disk = {"path": str(probe_dir), "error": "disk_usage_unavailable"}

    trace_bytes = _safe_file_size(observability.TRACE_LOG_PATH)
    ledger_bytes = _safe_file_size(os.getenv("RAG_USAGE_LEDGER", "").strip())
    session_db_bytes = _safe_file_size(os.getenv("SESSION_DB_PATH", "./data/sessions.db").strip())

    return {
        "pid": os.getpid(),
        "rss_mb": _read_process_rss_mb(),
        "disk": disk,
        "files": {
            "trace_log_bytes": trace_bytes,
            "usage_ledger_bytes": ledger_bytes,
            "session_db_bytes": session_db_bytes,
        },
    }


def _probe_vector_store(state: Dict[str, Any], collection: str) -> Tuple[str, str, Optional[float]]:
    """可选活体探活向量存储，返回 ``(status, detail, latency_ms)``。"""
    t0 = time.perf_counter()
    try:
        from pcb_rag.retrieval import _resolve_vector_store

        store = _resolve_vector_store(state)
        client = getattr(store, "client", None)
        if client is not None and hasattr(client, "has_collection"):
            exists = bool(client.has_collection(collection)) if collection else True
            ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return ("ok" if exists else "degraded"), (f"collection={collection} exists={exists}"), ms
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return "ok", "in-memory or ready index", ms
    except Exception as exc:
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return "degraded", f"probe_failed: {type(exc).__name__}: {exc}", ms


def _rerank_circuit_info() -> Dict[str, Any]:
    """只读读取 rerank_control 熔断状态（若未配置或无数据库则静默跳过）。"""
    db_path = os.getenv("RERANK_CONTROL_DB", "").strip()
    if not db_path:
        return {}
    expanded = Path(db_path).expanduser()
    if not expanded.is_file():
        return {}
    try:
        from pcb_rag.rerank_control import RerankControl

        ctrl = RerankControl.from_env()
        st = ctrl.status() if hasattr(ctrl, "status") else {}
        return st if isinstance(st, dict) else {}
    except Exception:
        return {}


def collect_component_status(
    *,
    app_state: Dict[str, Any],
    pipeline: Any,
    session_info: Dict[str, Any],
    ingestion_info: Dict[str, Any],
    traffic: Dict[str, Any],
    resources: Dict[str, Any],
    probe: bool = False,
) -> Dict[str, Dict[str, Any]]:
    """汇总 9 大核心子系统的结构化健康状态。"""
    cfg = getattr(pipeline, "config", None)
    collection = app_state.get("collection") or getattr(cfg, "collection", "") or ""
    index_ready = "index" in app_state
    bm25_ready = app_state.get("bm25_index") is not None
    rerank_ready = app_state.get("rerank") is not None
    lexical_backend = getattr(cfg, "lexical_backend", "local") if cfg is not None else "local"

    # 1. 向量索引
    if not index_ready:
        vec_comp: Dict[str, Any] = {"status": "down", "detail": "主向量索引尚未就绪"}
    elif probe:
        st, det, ms = _probe_vector_store(app_state, collection)
        vec_comp = {"status": st, "detail": det, "latency_ms": ms}
    else:
        vec_comp = {"status": "ok", "detail": f"集合 {collection or 'default'} 已加载"}

    # 2. 词法索引
    if bm25_ready or lexical_backend in {"milvus_bm25", "milvus_hybrid"}:
        lex_comp = {"status": "ok", "detail": f"backend={lexical_backend}"}
    else:
        lex_comp = {"status": "degraded", "detail": f"词法索引未就绪 (backend={lexical_backend})"}

    # 3. 精排服务（叠加熔断状态）
    rerank_circuit = _rerank_circuit_info()
    if rerank_circuit.get("halted") or rerank_circuit.get("tripped"):
        rerank_comp = {
            "status": "degraded",
            "detail": f"精排熔断开启 ({rerank_circuit.get('reason') or rerank_circuit.get('halt_reason') or 'budget/429'})",
        }
    elif rerank_ready:
        rerank_comp = {"status": "ok", "detail": "精排模型已就绪"}
    else:
        rerank_comp = {"status": "disabled", "detail": "未启用或已降级关闭"}

    # 4. GraphRAG
    graph_obj = app_state.get("graph")
    if graph_obj is not None:
        g_stats = graph_obj.stats() if hasattr(graph_obj, "stats") else {}
        graph_comp = {
            "status": "ok",
            "detail": f"{g_stats.get('nodes', 0)} 节点 / {g_stats.get('edges', 0)} 边",
        }
    else:
        graph_comp = {"status": "disabled", "detail": "未启用或图谱未加载"}

    # 5. Modern RAG 增强（ToC 目录树 / CRAG / Multi-Vector）
    toc_ready = app_state.get("toc_tree") is not None
    mv_ready = app_state.get("multivector_retriever") is not None
    toc_en = bool(getattr(cfg, "toc_enabled", False))
    crag_en = bool(getattr(cfg, "crag_enabled", False))
    mv_en = bool(getattr(cfg, "multivector_enabled", False))
    hybrid_rpc = bool(getattr(cfg, "milvus_hybrid_rpc", False))
    modern_parts = [
        f"hybrid_rpc={'on' if hybrid_rpc else 'off'}",
        f"toc={'ready' if toc_ready else ('on' if toc_en else 'off')}",
        f"crag={'on' if crag_en else 'off'}",
        f"mv={'ready' if mv_ready else ('on' if mv_en else 'off')}",
    ]
    modern_status = "degraded" if ((toc_en and not toc_ready) or (mv_en and not mv_ready)) else "ok"
    modern_comp = {"status": modern_status, "detail": " · ".join(modern_parts)}

    # 6. 会话存储
    active_sess = int(session_info.get("active_sessions", 0) or 0)
    max_sess = max(1, int(session_info.get("max_sessions", 1000) or 1000))
    sess_ratio = active_sess / max_sess
    sess_comp = {
        "status": "degraded" if sess_ratio >= 0.85 else "ok",
        "detail": f"{active_sess} / {max_sess} 活跃会话 ({round(sess_ratio * 100, 1)}%)",
    }

    # 7. 入库与发布流水线
    stages = ingestion_info.get("stages") or {}
    failed_stages = [name for name, item in stages.items() if isinstance(item, dict) and item.get("status") == "failed"]
    job_status = (ingestion_info.get("job") or {}).get("status", "idle")
    if failed_stages:
        ingest_comp = {
            "status": "degraded",
            "detail": f"阶段失败: {', '.join(failed_stages)} (job={job_status})",
        }
    else:
        ingest_comp = {
            "status": "ok",
            "detail": f"revision={ingestion_info.get('revision', 'legacy')} · job={job_status}",
        }

    # 8. 请求并发边界
    util_pct = float(traffic.get("concurrency_utilization_pct", 0.0) or 0.0)
    win5 = traffic.get("window_5m") or {}
    if util_pct >= 80.0 or int(win5.get("rejected_429", 0) or 0) > 0:
        boundary_status = "degraded"
    else:
        boundary_status = "ok"
    boundary_comp = {
        "status": boundary_status,
        "detail": (
            f"并发 {traffic.get('inflight', 0)}/{traffic.get('max_concurrent', 8)} "
            f"· 排队 {traffic.get('queued', 0)}/{traffic.get('max_queued', 16)} "
            f"· 1m RPM={traffic.get('rpm_1m', 0)}"
        ),
    }

    # 9. 运行时资源（磁盘与内存）
    disk = resources.get("disk") or {}
    free_pct = disk.get("free_pct")
    if isinstance(free_pct, (int, float)) and free_pct < 5.0:
        res_status = "down"
    elif isinstance(free_pct, (int, float)) and free_pct < 10.0:
        res_status = "degraded"
    else:
        res_status = "ok"
    rss = resources.get("rss_mb")
    res_detail = f"RSS={rss if rss is not None else 'N/A'} MB · 磁盘剩余 {disk.get('free_gb', 'N/A')} GB ({free_pct if free_pct is not None else 'N/A'}%)"
    res_comp = {"status": res_status, "detail": res_detail}

    return {
        "vector_index": vec_comp,
        "lexical_index": lex_comp,
        "reranker": rerank_comp,
        "graph_rag": graph_comp,
        "modern_rag": modern_comp,
        "session_store": sess_comp,
        "ingestion_pipeline": ingest_comp,
        "request_boundary": boundary_comp,
        "runtime_resources": res_comp,
    }


def evaluate_alerts(
    *,
    components: Dict[str, Dict[str, Any]],
    traffic: Dict[str, Any],
    metrics: Dict[str, Any],
    resources: Dict[str, Any],
    session_info: Dict[str, Any],
) -> List[Dict[str, str]]:
    """基于组件状态与运行指标生成可执行的主动告警列表。"""
    alerts: List[Dict[str, str]] = []

    if (components.get("vector_index") or {}).get("status") == "down":
        alerts.append(
            {
                "code": "INDEX_NOT_READY",
                "severity": "critical",
                "component": "vector_index",
                "message": "主向量索引未就绪，检索与问答接口不可用。",
                "suggestion": "检查 Milvus 连接、集合名配置（COLLECTION）及启动日志。",
            }
        )

    if (components.get("lexical_index") or {}).get("status") == "degraded":
        alerts.append(
            {
                "code": "LEXICAL_INDEX_MISSING",
                "severity": "warning",
                "component": "lexical_index",
                "message": "词法索引（BM25）缺失，当前仅依赖向量召回。",
                "suggestion": "重新执行入库或确认 KB_STATE_PATH 指向已发布快照。",
            }
        )

    if (components.get("reranker") or {}).get("status") == "degraded":
        alerts.append(
            {
                "code": "RERANK_CIRCUIT_OPEN",
                "severity": "warning",
                "component": "reranker",
                "message": (components["reranker"].get("detail") or "精排服务降级或熔断"),
                "suggestion": "检查重排 API 余额/限流或调大 RERANK_TOKEN_BUDGET 后重置熔断状态。",
            }
        )

    if (components.get("ingestion_pipeline") or {}).get("status") == "degraded":
        alerts.append(
            {
                "code": "INGESTION_STAGE_FAILED",
                "severity": "warning",
                "component": "ingestion_pipeline",
                "message": components["ingestion_pipeline"].get("detail", "存在失败的入库阶段"),
                "suggestion": "查看阶段错误详情并在「状态监控与总览」触发断点重试。",
            }
        )

    win5 = traffic.get("window_5m") or {}
    err_rate = float(win5.get("error_5xx_rate_pct", 0.0) or 0.0)
    err_5xx = int(win5.get("errors_5xx", 0) or 0)
    warn_err_rate = _env_float("MONITOR_ALERT_ERROR_RATE_PCT", 5.0)
    if err_5xx >= 1 and err_rate >= warn_err_rate:
        alerts.append(
            {
                "code": "HIGH_5XX_ERROR_RATE",
                "severity": "critical" if err_rate >= warn_err_rate * 2 else "warning",
                "component": "request_boundary",
                "message": f"近 5 分钟服务端 5xx 错误率达 {err_rate}%（{err_5xx} 次）。",
                "suggestion": "在「近期错误与慢请求」面板按 trace_id 定位异常栈。",
            }
        )

    if int(win5.get("rejected_429", 0) or 0) > 0 or float(traffic.get("concurrency_utilization_pct", 0.0)) >= 80.0:
        alerts.append(
            {
                "code": "CONCURRENCY_SATURATED",
                "severity": "warning",
                "component": "request_boundary",
                "message": f"并发接近上限或已触发限流（当前利用率 {traffic.get('concurrency_utilization_pct', 0)}%，近 5m 429={win5.get('rejected_429', 0)}）。",
                "suggestion": "适当调大 RAG_MAX_CONCURRENT / RAG_MAX_QUEUED 或横向扩容副本。",
            }
        )

    if int(win5.get("timeouts_504", 0) or 0) > 0:
        alerts.append(
            {
                "code": "REQUEST_TIMEOUTS_DETECTED",
                "severity": "warning",
                "component": "request_boundary",
                "message": f"近 5 分钟检测到 {win5.get('timeouts_504', 0)} 次请求超时（HTTP 504）。",
                "suggestion": "排查模型接口响应延迟或调整 RAG_REQUEST_TIMEOUT / HYDE_WAIT_BUDGET。",
            }
        )

    active_sess = int(session_info.get("active_sessions", 0) or 0)
    max_sess = max(1, int(session_info.get("max_sessions", 1000) or 1000))
    if active_sess / max_sess >= 0.85:
        alerts.append(
            {
                "code": "SESSION_POOL_NEAR_FULL",
                "severity": "warning",
                "component": "session_store",
                "message": f"会话池已使用 {active_sess}/{max_sess}（≥85%）。",
                "suggestion": "缩短 SESSION_EXPIRE_MINUTES 或触发 /api/admin/cleanup 回收过期会话。",
            }
        )

    disk = resources.get("disk") or {}
    free_pct = disk.get("free_pct")
    if isinstance(free_pct, (int, float)) and free_pct < 10.0:
        alerts.append(
            {
                "code": "DISK_SPACE_LOW",
                "severity": "critical" if free_pct < 5.0 else "warning",
                "component": "runtime_resources",
                "message": f"数据目录所在磁盘剩余空间仅 {disk.get('free_gb', 0)} GB（{free_pct}%）。",
                "suggestion": "在「存储清理与回收」执行快照、日志与旧向量清理。",
            }
        )

    slow_p95_ms = _env_float("MONITOR_ALERT_P95_MS", 8000.0)
    hists = metrics.get("histograms") or {}
    for metric_name, stat in hists.items():
        if isinstance(stat, dict) and float(stat.get("p95", 0.0) or 0.0) >= slow_p95_ms and int(stat.get("count", 0)) >= 3:
            alerts.append(
                {
                    "code": "SLOW_LATENCY_P95",
                    "severity": "warning",
                    "component": "request_boundary",
                    "message": f"指标 {metric_name} 的 P95 延迟达 {stat['p95']} ms（阈值 {slow_p95_ms} ms）。",
                    "suggestion": "检查慢 Span 日志并确认 Rerank / LLM 响应耗时。",
                }
            )
            break

    return alerts


def overall_health_status(
    components: Dict[str, Dict[str, Any]],
    alerts: List[Dict[str, str]],
) -> str:
    """根据组件与告警计算整体健康等级：``healthy`` | ``degraded`` | ``unhealthy``。"""
    if any(c.get("status") == "down" for c in components.values()):
        return "unhealthy"
    if any(a.get("severity") == "critical" for a in alerts):
        return "unhealthy"
    if any(c.get("status") == "degraded" for c in components.values()) or alerts:
        return "degraded"
    return "healthy"


def query_recent_traces(
    *,
    limit: int = 50,
    only_slow: bool = False,
    only_errors: bool = False,
) -> Dict[str, Any]:
    """联合查询近期 Span/事件日志与实时 HTTP 错误。"""
    from pcb_rag.observability import SLOW_SPAN_MS, traces_tail

    cap = max(1, min(200, int(limit)))
    raw = traces_tail(limit=max(cap * 3, 120))
    filtered: List[Dict[str, Any]] = []
    for row in reversed(raw):
        is_err = row.get("status") == "error" or row.get("level") in {"error", "warning"} or bool(row.get("error"))
        is_slow = bool(row.get("slow")) or float(row.get("duration_ms", 0.0) or 0.0) >= SLOW_SPAN_MS
        if only_errors and not is_err:
            continue
        if only_slow and not is_slow:
            continue
        filtered.append(row)
        if len(filtered) >= cap:
            break

    http_errors = list(reversed(get_traffic_monitor().snapshot().get("recent_errors", [])))[:cap]
    return {
        "traces": filtered,
        "http_errors": http_errors,
        "slow_threshold_ms": SLOW_SPAN_MS,
        "filters": {"limit": cap, "only_slow": only_slow, "only_errors": only_errors},
    }


def build_monitoring_snapshot(
    *,
    app_state: Dict[str, Any],
    pipeline: Any,
    session_info: Dict[str, Any],
    ingestion_info: Dict[str, Any],
    cache_stats: Dict[str, Any],
    modern_rag: Dict[str, Any],
    metrics: Dict[str, Any],
    probe: bool = False,
) -> Dict[str, Any]:
    """生成管理台与外部监控系统消费的一站式状态监控快照。"""
    traffic = get_traffic_monitor().snapshot()
    resources = collect_runtime_resources()
    components = collect_component_status(
        app_state=app_state,
        pipeline=pipeline,
        session_info=session_info,
        ingestion_info=ingestion_info,
        traffic=traffic,
        resources=resources,
        probe=probe,
    )
    alerts = evaluate_alerts(
        components=components,
        traffic=traffic,
        metrics=metrics,
        resources=resources,
        session_info=session_info,
    )
    status = overall_health_status(components, alerts)
    return {
        "status": status,
        "timestamp": round(time.time(), 3),
        "uptime_seconds": traffic["uptime_seconds"],
        "probed": bool(probe),
        "alerts": alerts,
        "components": components,
        "traffic": traffic,
        "resources": resources,
        "ingestion": ingestion_info,
        "session_manager": session_info,
        "cache": cache_stats,
        "modern_rag": modern_rag,
        "metrics": metrics,
    }


def _prom_escape(label: str) -> str:
    return str(label).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def render_prometheus_metrics(
    *,
    metrics: Dict[str, Any],
    traffic: Dict[str, Any],
    components: Optional[Dict[str, Dict[str, Any]]] = None,
    alerts: Optional[List[Dict[str, str]]] = None,
    resources: Optional[Dict[str, Any]] = None,
) -> str:
    """渲染标准 Prometheus / OpenMetrics 文本暴露格式（``text/plain; version=0.0.4``）。"""
    lines: List[str] = []
    status_val = 1 if not components or not any(c.get("status") == "down" for c in components.values()) else 0

    lines.extend(
        [
            "# HELP pcb_rag_up Whether core PCB-RAG service components are operational (1=up, 0=down).",
            "# TYPE pcb_rag_up gauge",
            f"pcb_rag_up {status_val}",
            "# HELP pcb_rag_uptime_seconds Process uptime in seconds.",
            "# TYPE pcb_rag_uptime_seconds gauge",
            f"pcb_rag_uptime_seconds {float(traffic.get('uptime_seconds', 0.0))}",
            "# HELP pcb_rag_requests_inflight Currently executing HTTP requests.",
            "# TYPE pcb_rag_requests_inflight gauge",
            f"pcb_rag_requests_inflight {int(traffic.get('inflight', 0))}",
            "# HELP pcb_rag_requests_queued Currently queued HTTP requests waiting for admission.",
            "# TYPE pcb_rag_requests_queued gauge",
            f"pcb_rag_requests_queued {int(traffic.get('queued', 0))}",
            "# HELP pcb_rag_requests_total Total HTTP requests handled partitioned by status class.",
            "# TYPE pcb_rag_requests_total counter",
        ]
    )
    for cls, count in sorted((traffic.get("status_classes") or {}).items()):
        lines.append(f'pcb_rag_requests_total{{class="{_prom_escape(cls)}"}} {int(count)}')

    lines.extend(
        [
            "# HELP pcb_rag_requests_rejected_429_total Total HTTP 429 admission rejections.",
            "# TYPE pcb_rag_requests_rejected_429_total counter",
            f"pcb_rag_requests_rejected_429_total {int(traffic.get('rejected_429', 0))}",
            "# HELP pcb_rag_requests_timeouts_504_total Total HTTP 504 request deadline timeouts.",
            "# TYPE pcb_rag_requests_timeouts_504_total counter",
            f"pcb_rag_requests_timeouts_504_total {int(traffic.get('timeouts_504', 0))}",
        ]
    )

    if components:
        lines.extend(
            [
                "# HELP pcb_rag_component_status Component status gauge (2=ok, 1=degraded, 0=down, -1=disabled).",
                "# TYPE pcb_rag_component_status gauge",
            ]
        )
        mapping = {"ok": 2, "degraded": 1, "down": 0, "disabled": -1}
        for name, info in sorted(components.items()):
            val = mapping.get(str(info.get("status", "disabled")), -1)
            lines.append(f'pcb_rag_component_status{{component="{_prom_escape(name)}"}} {val}')

    if alerts is not None:
        crit = sum(1 for a in alerts if a.get("severity") == "critical")
        warn = sum(1 for a in alerts if a.get("severity") == "warning")
        lines.extend(
            [
                "# HELP pcb_rag_alerts_active Active alert count by severity.",
                "# TYPE pcb_rag_alerts_active gauge",
                f'pcb_rag_alerts_active{{severity="critical"}} {crit}',
                f'pcb_rag_alerts_active{{severity="warning"}} {warn}',
            ]
        )

    if resources:
        rss = resources.get("rss_mb")
        if isinstance(rss, (int, float)):
            lines.extend(
                [
                    "# HELP pcb_rag_process_rss_bytes Resident memory size in bytes.",
                    "# TYPE pcb_rag_process_rss_bytes gauge",
                    f"pcb_rag_process_rss_bytes {int(rss * 1024 * 1024)}",
                ]
            )
        disk = resources.get("disk") or {}
        if isinstance(disk.get("free_pct"), (int, float)):
            lines.extend(
                [
                    "# HELP pcb_rag_disk_free_percent Free disk percentage on data volume.",
                    "# TYPE pcb_rag_disk_free_percent gauge",
                    f"pcb_rag_disk_free_percent {float(disk['free_pct'])}",
                ]
            )

    counters = metrics.get("counters") or {}
    if counters:
        lines.extend(
            [
                "# HELP pcb_rag_counter_total Internal RAG subsystem counters.",
                "# TYPE pcb_rag_counter_total counter",
            ]
        )
        for name, val in sorted(counters.items()):
            lines.append(f'pcb_rag_counter_total{{name="{_prom_escape(name)}"}} {float(val)}')

    hists = metrics.get("histograms") or {}
    if hists:
        lines.extend(
            [
                "# HELP pcb_rag_observation_ms Internal latency/observation quantiles in milliseconds.",
                "# TYPE pcb_rag_observation_ms summary",
            ]
        )
        for name, stat in sorted(hists.items()):
            esc_name = _prom_escape(name)
            lines.append(f'pcb_rag_observation_ms{{name="{esc_name}",quantile="0.5"}} {float(stat.get("p50", 0.0))}')
            lines.append(f'pcb_rag_observation_ms{{name="{esc_name}",quantile="0.95"}} {float(stat.get("p95", 0.0))}')
            lines.append(f'pcb_rag_observation_ms{{name="{esc_name}",quantile="0.99"}} {float(stat.get("p99", 0.0))}')
            lines.append(f'pcb_rag_observation_ms_count{{name="{esc_name}"}} {int(stat.get("count", 0))}')

    return "\n".join(lines) + "\n"
