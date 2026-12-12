"""ASGI request lifetime: bounded admission, identity, deadline and disconnects."""

from __future__ import annotations

import asyncio
import json
import os
import threading
import time

from starlette.responses import JSONResponse

from pcb_rag import security
from pcb_rag.monitoring import get_traffic_monitor
from pcb_rag.observability import observe, trace_context
from pcb_rag.runtime import DeadlineExceeded, request_scope
from pcb_rag.sessions import SessionAccessDenied, principal_from_token


class RequestBoundaryMiddleware:
    def __init__(self, app, *, concurrent=None, queued=None, timeout=None):
        self.app = app
        self.max_concurrent = int(concurrent or int(os.getenv("RAG_MAX_CONCURRENT", "8")))
        self.max_queued = int(os.getenv("RAG_MAX_QUEUED", "16")) if queued is None else int(queued)
        self.running = threading.BoundedSemaphore(self.max_concurrent)
        self.waiting = threading.BoundedSemaphore(self.max_queued)
        self.timeout = float(timeout or os.getenv("RAG_REQUEST_TIMEOUT", "120"))
        get_traffic_monitor().configure_limits(max_concurrent=self.max_concurrent, max_queued=self.max_queued)

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = {key.decode().lower(): value.decode() for key, value in scope.get("headers", [])}
        principal = principal_from_token(headers.get("authorization"))
        if principal is None:
            trusted = security.ACL_TRUST_HEADERS and security.ACL_TRUST_HEADERS_ACK
            principal = security.resolve_principal(headers if trusted else None)
        principal_token = security.set_request_principal(principal)
        path = scope.get("path", "")
        method = scope.get("method", "GET")
        expensive = path.startswith(("/api/retrieve", "/api/ask", "/api/chat", "/api/graph", "/mcp"))
        admitted = False
        started = False
        disconnected = False
        queue_slot = False
        resp_status = 200
        err_detail = ""
        req_t0 = time.perf_counter()
        monitor = get_traffic_monitor()
        messages = asyncio.Queue(maxsize=8)
        pump = None
        monitor.on_inflight_enter()
        with request_scope(self.timeout) as control, trace_context(headers.get("x-trace-id")) as trace:

            async def receive_pump():
                nonlocal disconnected
                while True:
                    message = await receive()
                    if message["type"] == "http.disconnect":
                        disconnected = True
                        control.cancelled.set()
                        await messages.put(message)
                        return
                    await messages.put(message)

            async def wrapped_send(message):
                nonlocal started, resp_status
                if disconnected:
                    return
                if message["type"] == "http.response.start":
                    started = True
                    resp_status = int(message.get("status", 200))
                    from pcb_rag.retrieval import get_pipeline

                    pipeline = get_pipeline()
                    extra = [
                        (b"x-trace-id", trace.encode()),
                        (b"x-kb-revision", control.revision.encode()),
                        (b"x-pipeline-fingerprint", pipeline.config.fingerprint.encode()),
                        (
                            b"x-rag-degraded",
                            ",".join(dict.fromkeys(control.degraded)).encode("ascii", errors="replace"),
                        ),
                    ]
                    message = dict(message, headers=list(message.get("headers", [])) + extra)
                await send(message)

            try:
                pump = asyncio.create_task(receive_pump())
                if expensive:
                    admitted = self.running.acquire(blocking=False)
                    if not admitted:
                        queue_slot = self.waiting.acquire(blocking=False)
                        if not queue_slot:
                            resp_status = 429
                            err_detail = "request queue is full"
                            await JSONResponse(
                                {"detail": "request queue is full"}, status_code=429, headers={"Retry-After": "1"}
                            )(scope, receive, send)
                            return
                        monitor.on_queue_enter()
                        while not admitted:
                            control.remaining()
                            await asyncio.sleep(0.01)
                            admitted = self.running.acquire(blocking=False)
                    if queue_slot:
                        self.waiting.release()
                        monitor.on_queue_exit()
                        queue_slot = False
                await asyncio.wait_for(self.app(scope, messages.get, wrapped_send), timeout=control.remaining())
            except (DeadlineExceeded, asyncio.TimeoutError):
                control.cancelled.set()
                resp_status = 504
                err_detail = "request deadline exceeded"
                if disconnected:
                    pass
                elif not started:
                    await JSONResponse({"detail": "request deadline exceeded"}, status_code=504)(scope, receive, send)
                elif not path.endswith("/stream"):
                    await send({"type": "http.response.body", "body": b"", "more_body": False})
                else:
                    body = "event: error\ndata: " + json.dumps({"message": "request deadline exceeded"}) + "\n\n"
                    await send({"type": "http.response.body", "body": body.encode(), "more_body": False})
            except SessionAccessDenied:
                resp_status = 404
                err_detail = "session not found or identity required"
                if not started:
                    await JSONResponse({"detail": "session not found or identity required"}, status_code=404)(
                        scope, receive, send
                    )
                else:
                    raise
            except Exception as exc:
                resp_status = 500
                err_detail = f"{type(exc).__name__}: {exc}"
                raise
            finally:
                duration_ms = (time.perf_counter() - req_t0) * 1000.0
                control.cancelled.set()
                if pump:
                    pump.cancel()
                    try:
                        await pump
                    except asyncio.CancelledError:
                        pass
                if admitted:
                    self.running.release()
                if queue_slot:
                    self.waiting.release()
                    monitor.on_queue_exit()
                monitor.on_inflight_exit()
                # 排除高频探针路径自身污染错误率统计，但记录全部业务/管理/异常请求
                if not path.startswith(("/health/live", "/favicon.ico")):
                    monitor.record_request(
                        method=method,
                        path=path,
                        status=resp_status,
                        duration_ms=duration_ms,
                        trace_id=trace,
                        detail=err_detail,
                        disconnected=disconnected,
                    )
                    if expensive:
                        observe("http.rag_request_ms", duration_ms)
                security.reset_request_principal(principal_token)
