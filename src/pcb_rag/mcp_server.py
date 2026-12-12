"""RAG-as-MCP Server：支持 stdio 与 Streamable HTTP（2024-11-05 ~ 2026-07-28）双传输。

纯标准库协议层（无需额外第三方 MCP SDK 即可运行），直接复用 ``pcb_rag.engine.KnowledgeBase``、
``pcb_rag.citation_verify``、``pcb_rag.graph_ppr``、``pcb_rag.toc_tree`` 与 ``pcb_rag.pcb_facts``，
可无缝接入 Claude Code、Cursor、Antigravity、Codex CLI 与远程多智能体网关。

启动方式::

    # 1) 本地 stdio 传输
    python -m pcb_rag.mcp_server
    # 或安装后：
    pcb-rag-mcp

    # 2) 远程无状态 Streamable HTTP（已挂载至 FastAPI 服务 POST /mcp）
    bash scripts/serve_api.sh
"""

from __future__ import annotations

import json
import sys
from typing import Any, Callable, Dict, List, Mapping, Optional, TextIO

from pcb_rag.citation_verify import verify_answer_citations
from pcb_rag.pcb_facts import detect_fact_conflicts, extract_qualified_facts

SUPPORTED_PROTOCOL_VERSIONS = ("2026-07-28", "2025-06-18", "2025-03-26", "2024-11-05")
PROTOCOL_VERSION = "2025-06-18"
SERVER_INFO = {"name": "pcb-rag", "version": "0.2.0"}


def _mcp_tools_schema() -> List[Dict[str, Any]]:
    return [
        {
            "name": "search_knowledge",
            "description": (
                "在 PCB 知识库中检索原文证据（国标/IPC 规范、工艺参数、EDA 指南）。"
                "返回结构化证据列表、出处、章节、页码与路由降级信息，不直接生成答案。"
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "检索查询语句"},
                    "top_k": {"type": "integer", "minimum": 1, "maximum": 30, "default": 8},
                    "score_threshold": {"type": "number", "minimum": 0.0, "default": 0.0},
                },
                "required": ["query"],
            },
        },
        {
            "name": "ask_knowledge",
            "description": (
                "检索 PCB 知识库并生成带句级引用校验的答案，返回答案正文、证据列表、"
                "逐条引用支撑状态（supported/contradicted/unverified）与无效角标。"
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "用户工程问题"},
                    "top_k": {"type": "integer", "minimum": 1, "maximum": 30, "default": 10},
                },
                "required": ["query"],
            },
        },
        {
            "name": "verify_citations",
            "description": (
                "对带 [n] 角标的回答与对应证据列表执行 CiteFix/VERICITE 句级工程核验，"
                "检测数值/单位/比较符/标准版本矛盾并给出纠偏引用编号建议。"
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "answer": {"type": "string", "description": "带 [1][2] 角标的待核验回答"},
                    "evidences": {
                        "type": "array",
                        "description": "证据条目列表，每项含 index(整数)、text(原文) 及可选 source_path/section",
                        "items": {
                            "type": "object",
                            "properties": {
                                "index": {"type": "integer"},
                                "text": {"type": "string"},
                                "source_path": {"type": "string"},
                                "section": {"type": "string"},
                            },
                            "required": ["index", "text"],
                        },
                    },
                },
                "required": ["answer", "evidences"],
            },
        },
        {
            "name": "explore_entity",
            "description": (
                "查询 PCB 知识图谱中实体的邻域关系，并可选运行 HippoRAG 2 Personalized PageRank "
                "返回多跳关联实体与高相关证据 chunk_id。"
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "entity": {"type": "string", "description": "实体名称，如 镀金层厚度、黑盘、IPC-6012E"},
                    "max_edges": {"type": "integer", "minimum": 1, "maximum": 50, "default": 12},
                    "include_ppr": {"type": "boolean", "default": True, "description": "是否附带 HippoRAG PPR 多跳扩散结果"},
                },
                "required": ["entity"],
            },
        },
        {
            "name": "check_fact_conflicts",
            "description": (
                "抽取文本中的 PCB 标准号、版本、数值与单位，并自动检测跨版本或同参数数值冲突。"
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "待抽取与比对的规范/证据文本"},
                    "source_path": {"type": "string", "default": "", "description": "可选来源文件名"},
                },
                "required": ["text"],
            },
        },
        {
            "name": "browse_document_tree",
            "description": (
                "PageIndex 风格规范目录树工具：浏览 PCB 标准/手册的章节层级大纲，"
                "或按问题沿目录树与条款交叉引用定位精准章节与 chunk_id。"
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["outline", "search"],
                        "default": "search",
                        "description": "outline 返回文档章节树；search 按问题沿目录树定位条款",
                    },
                    "query": {"type": "string", "default": "", "description": "action=search 时的查询问题"},
                    "doc_filter": {"type": "string", "default": "", "description": "action=outline 时按文档名或标准号过滤"},
                    "max_depth": {"type": "integer", "minimum": 1, "maximum": 5, "default": 3},
                    "top_k": {"type": "integer", "minimum": 1, "maximum": 20, "default": 6},
                },
            },
        },
        {
            "name": "knowledge_status",
            "description": "检查 PCB-RAG 知识库向量库、词法索引、图谱与快照版本的健康状态。",
            "inputSchema": {"type": "object", "properties": {}},
        },
    ]


class PCBRagMCPServer:
    """无状态 MCP JSON-RPC 2.0 服务适配器。"""

    def __init__(self, kb_factory: Optional[Callable[[], Any]] = None) -> None:
        self._kb_factory = kb_factory
        self._kb: Any = None

    def _get_kb(self) -> Any:
        if self._kb is None:
            if self._kb_factory is not None:
                self._kb = self._kb_factory()
            else:
                from pcb_rag.engine import get_knowledge_base

                self._kb = get_knowledge_base()
        return self._kb

    def list_tools(self) -> List[Dict[str, Any]]:
        return _mcp_tools_schema()

    def call_tool(self, name: str, arguments: Optional[Dict[str, Any]] = None) -> tuple[Dict[str, Any], bool]:
        args = dict(arguments or {})
        try:
            if name == "search_knowledge":
                kb = self._get_kb()
                top_k = max(1, min(int(args.get("top_k", 8) or 8), 30))
                threshold = float(args.get("score_threshold", 0.0) or 0.0)
                result = kb.retrieve(str(args.get("query", "")), top_k=top_k, score_threshold=threshold)
                return result.to_dict(), False

            if name == "ask_knowledge":
                kb = self._get_kb()
                top_k = max(1, min(int(args.get("top_k", 10) or 10), 30))
                result = kb.answer(str(args.get("query", "")), top_k=top_k)
                return result.to_dict(), False

            if name == "verify_citations":
                answer = str(args.get("answer", ""))
                evidences = args.get("evidences")
                if not isinstance(evidences, list):
                    return {"error": "evidences 必须为数组"}, True
                report = verify_answer_citations(answer, evidences, llm=None)
                return report, False

            if name == "explore_entity":
                kb = self._get_kb()
                entity = str(args.get("entity", ""))
                max_edges = max(1, min(int(args.get("max_edges", 12) or 12), 50))
                payload = kb.graph_neighbors(entity, max_edges=max_edges).to_dict()
                if args.get("include_ppr", True) and payload.get("found"):
                    state = getattr(getattr(kb, "pipeline", None), "state", None) or {}
                    graph = state.get("graph")
                    if graph is not None:
                        from pcb_rag.graph_ppr import hipporag_ppr_retrieve

                        ppr = hipporag_ppr_retrieve(graph, {payload["entity"]: 1.0}, top_k=8, top_entities=8)
                        payload["ppr_entities"] = [
                            {"entity": ent, "score": score} for ent, score in ppr.entities
                        ]
                        payload["ppr_passages"] = [
                            {"chunk_id": hit["chunk_id"], "score": round(hit["score"], 6)}
                            for hit in ppr.passages
                        ]
                return payload, False

            if name == "check_fact_conflicts":
                text = str(args.get("text", ""))
                meta = {"source_path": str(args.get("source_path", ""))} if args.get("source_path") else None
                facts = extract_qualified_facts(text, meta)
                conflicts = detect_fact_conflicts(facts)
                return {
                    "facts": facts,
                    "conflicts": conflicts,
                    "fact_count": len(facts),
                    "conflict_count": len(conflicts),
                }, False

            if name == "browse_document_tree":
                kb = self._get_kb()
                state = getattr(getattr(kb, "pipeline", None), "state", None) or {}
                toc = state.get("toc_tree")
                if toc is None and state.get("source_nodes"):
                    from pcb_rag.toc_tree import build_toc_tree_from_nodes

                    toc = build_toc_tree_from_nodes(
                        list(state["source_nodes"].values()),
                        revision=str(state.get("revision") or ""),
                    )
                if toc is None or toc.is_empty:
                    return {"ready": False, "documents": [], "hits": [], "degraded": ["toc_tree_unavailable"]}, False
                action = str(args.get("action") or "search").strip().lower()
                if action == "outline":
                    depth = max(1, min(int(args.get("max_depth", 3) or 3), 5))
                    return {
                        "ready": True,
                        "revision": toc.revision,
                        "documents": toc.outline(doc_filter=str(args.get("doc_filter") or ""), max_depth=depth),
                    }, False
                q_str = str(args.get("query") or "").strip()
                if not q_str:
                    return {"error": "action=search 需要提供 query"}, True
                top_k = max(1, min(int(args.get("top_k", 6) or 6), 20))
                hits = toc.search(q_str, top_k=top_k)
                return {"ready": True, "revision": toc.revision, "query": q_str, "hits": hits}, False

            if name == "knowledge_status":
                kb = self._get_kb()
                return kb.health(), False

            return {"error": f"未知工具: {name}"}, True
        except Exception as exc:
            return {"error": f"{type(exc).__name__}: {exc}"}, True

    def handle_message(self, message: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """处理单条 MCP JSON-RPC 2.0 消息；通知类消息返回 ``None``。"""
        if not isinstance(message, dict):
            return {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid Request"}}

        req_id = message.get("id")
        method = str(message.get("method") or "")
        params = message.get("params") if isinstance(message.get("params"), dict) else {}

        # 2026-07-28 规范支持 _meta 中的协议版本声明；遇到未知版本返回标准 -32022 错误
        meta = params.get("_meta") if isinstance(params.get("_meta"), dict) else {}
        declared_version = str(meta.get("io.modelcontextprotocol/protocolVersion") or "").strip()
        if declared_version and declared_version not in SUPPORTED_PROTOCOL_VERSIONS:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {
                    "code": -32022,
                    "message": f"Unsupported protocolVersion: {declared_version}",
                    "data": {"supportedProtocolVersions": list(SUPPORTED_PROTOCOL_VERSIONS)},
                },
            }

        # JSON-RPC 通知无 id，按规范不回包
        if req_id is None and method.startswith("notifications/"):
            return None

        if method == "initialize":
            client_proto = str(params.get("protocolVersion") or PROTOCOL_VERSION)
            negotiated = client_proto if client_proto in SUPPORTED_PROTOCOL_VERSIONS else PROTOCOL_VERSION
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": negotiated,
                    "supportedProtocolVersions": list(SUPPORTED_PROTOCOL_VERSIONS),
                    "capabilities": {"tools": {}, "resources": {}},
                    "serverInfo": SERVER_INFO,
                },
            }

        if method == "server/discover":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": SUPPORTED_PROTOCOL_VERSIONS[0],
                    "supportedProtocolVersions": list(SUPPORTED_PROTOCOL_VERSIONS),
                    "capabilities": {"tools": {}, "resources": {}},
                    "serverInfo": SERVER_INFO,
                    "tools": self.list_tools(),
                },
            }

        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": self.list_tools()}}

        if method == "tools/call":
            tool_name = str(params.get("name") or "")
            tool_args = params.get("arguments")
            if not tool_name:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": "Missing tool name"},
                }
            payload, is_error = self.call_tool(tool_name, tool_args if isinstance(tool_args, dict) else {})
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False, indent=2)}],
                    "structuredContent": payload,
                    "isError": is_error,
                },
            }

        if method == "resources/list":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "resources": [
                        {
                            "uri": "pcb-rag://health",
                            "name": "PCB-RAG Health Status",
                            "description": "知识库检索组件、图谱与快照版本状态",
                            "mimeType": "application/json",
                        }
                    ]
                },
            }

        if method == "resources/read":
            uri = str(params.get("uri") or "")
            if uri == "pcb-rag://health":
                payload, _ = self.call_tool("knowledge_status", {})
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "contents": [
                            {
                                "uri": uri,
                                "mimeType": "application/json",
                                "text": json.dumps(payload, ensure_ascii=False, indent=2),
                            }
                        ]
                    },
                }
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": f"Unknown resource URI: {uri}"},
            }

        if req_id is None:
            return None
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    def handle_http_request(
        self,
        payload: Any,
        headers: Optional[Mapping[str, str]] = None,
    ) -> tuple[int, Dict[str, str], Optional[Any]]:
        """无状态 Streamable HTTP（2025-03-26 / 2025-06-18 / 2026-07-28）请求处理器。

        支持单个 JSON-RPC 2.0 对象与 JSON-RPC Batch 数组；校验 ``MCP-Protocol-Version`` 头
        并返回标准状态码（200 / 202 / 400）与协商版本响应头。
        """
        norm_headers = {str(k).lower(): str(v).strip() for k, v in (headers or {}).items()}
        req_version = norm_headers.get("mcp-protocol-version", "")
        if req_version and req_version not in SUPPORTED_PROTOCOL_VERSIONS:
            return (
                400,
                {"MCP-Protocol-Version": PROTOCOL_VERSION},
                {
                    "jsonrpc": "2.0",
                    "id": payload.get("id") if isinstance(payload, dict) else None,
                    "error": {
                        "code": -32022,
                        "message": f"Unsupported MCP-Protocol-Version: {req_version}",
                        "data": {"supportedProtocolVersions": list(SUPPORTED_PROTOCOL_VERSIONS)},
                    },
                },
            )
        resp_version = req_version or PROTOCOL_VERSION
        resp_headers = {"MCP-Protocol-Version": resp_version}

        if isinstance(payload, list):
            if not payload:
                return (
                    400,
                    resp_headers,
                    {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Empty batch"}},
                )
            responses = []
            for item in payload:
                out = self.handle_message(item)
                if out is not None:
                    responses.append(out)
            if not responses:
                return 202, resp_headers, None
            return 200, resp_headers, responses

        if not isinstance(payload, dict):
            return (
                400,
                resp_headers,
                {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid Request"}},
            )
        out = self.handle_message(payload)
        if out is None:
            return 202, resp_headers, None
        if isinstance(out.get("result"), dict) and out["result"].get("protocolVersion"):
            resp_headers["MCP-Protocol-Version"] = str(out["result"]["protocolVersion"])
        return 200, resp_headers, out

    def serve_stdio(self, stdin: Optional[TextIO] = None, stdout: Optional[TextIO] = None) -> int:
        """按行读写 NDJSON JSON-RPC 2.0 消息（MCP stdio 传输规范）。"""
        in_stream = stdin or sys.stdin
        out_stream = stdout or sys.stdout
        for raw_line in in_stream:
            line = raw_line.strip()
            if not line:
                continue
            try:
                message = json.loads(line)
            except ValueError:
                response = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": "Parse error"},
                }
            else:
                response = self.handle_message(message)
            if response is not None:
                out_stream.write(json.dumps(response, ensure_ascii=False) + "\n")
                out_stream.flush()
        return 0


def main() -> int:
    from pcb_rag.env_loader import load_project_env

    load_project_env()
    return PCBRagMCPServer().serve_stdio()


if __name__ == "__main__":
    raise SystemExit(main())
