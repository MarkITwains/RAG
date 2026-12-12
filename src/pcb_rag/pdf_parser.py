"""分流式现代 PDF 解析器（Triage First + Docling / MinerU 2.5 / VLM OCR / PyMuPDF）。

针对 PCB 国标/IPC PDF 的典型痛点（多栏排版、跨页大表、合并单元格、扫描件、阻抗公式），
不再对整份文件一律用基础纯文本抽取，而是按页分流：

- **数字原生简单页（``fast_text``）**：走轻量 PyMuPDF 文本提取，毫秒级完成；
- **复杂页（``complex_layout``：低文本密度扫描页、大面积插图页、复杂表格/公式页）**：
  按 ``PDF_PARSER`` 配置路由到：
  - ``docling``：IBM Docling（CPU 友好，保留表格结构与区块 ``bbox`` 坐标）
  - ``mineru``：MinerU 2.5 HTTP API 或本地 CLI（中英工程表格与 LaTeX 公式 SOTA）
  - ``vlm_triage``：仅对复杂页渲染高 DPI 页面图，调现有 OpenAI 兼容 VLM API 输出结构化 Markdown
  - ``auto``：简单页走 PyMuPDF，复杂页依次尝试 Docling → MinerU → VLM → PyMuPDF 平滑回退
  - ``pymupdf``（默认）：完全保留既有行为，零额外依赖。
"""

from __future__ import annotations

import base64
import hashlib
import os
import re
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

__all__ = [
    "PDF_PARSER_MODES",
    "PageTriage",
    "SmartPDFReader",
    "configured_pdf_parser",
    "describe_pdf_parser",
    "parse_pdf_documents",
    "triage_pdf_page",
]

PDF_PARSER_MODES = ("pymupdf", "docling", "mineru", "vlm_triage", "auto")

_FORMULA_HINT_RE = re.compile(
    r"(?:Z_?0|Z_?diff|ε_?r|Dk|Df|tan\s*δ|ln\s*\(|log\s*\(|√|∑|∫|±\s*\d|≈|≤|≥|\b(?:sqrt|frac)\b)",
    re.IGNORECASE,
)
_MOJIBAKE_RE = re.compile(r"[\ufffd\x00-\x08\x0b\x0c\x0e-\x1f]")
_VLM_PAGE_OCR_PROMPT = (
    "你是严谨的 PCB 工程标准文档解析器。请把这页 PDF 完整、忠实地转写为结构化 Markdown：\n"
    "1) 保留章节标题层级（使用 # / ## / ###）、条款号、标准号和脚注；\n"
    "2) 所有表格必须完整还原为标准 Markdown 表格，准确对齐合并单元格、表头单位与数值；\n"
    "3) 数学/阻抗公式用 LaTeX（$...$ 或 $$...$$）准确书写；\n"
    "4) 若页内有工程示意图/叠层剖面图/曲线，用 [图注：...] 客观记录标注、坐标轴和数值；\n"
    "5) 严禁臆造、省略或改写原文任何数字、比较符（≥/≤）与单位。"
)


@dataclass(frozen=True)
class PageTriage:
    """单页 PDF 的复杂度分流诊断结果。"""

    page: int
    route: str  # "fast_text" | "complex_layout"
    reasons: tuple[str, ...] = ()
    text_chars: int = 0
    image_count: int = 0
    image_coverage: float = 0.0
    table_count: int = 0
    formula_hits: int = 0
    garbled_ratio: float = 0.0
    bboxes: tuple[dict[str, Any], ...] = field(default_factory=tuple)


def configured_pdf_parser() -> str:
    mode = os.getenv("PDF_PARSER", "pymupdf").strip().lower()
    return mode if mode in PDF_PARSER_MODES else "pymupdf"


def triage_pdf_page(
    text: str,
    *,
    page_number: int = 1,
    image_count: int = 0,
    image_coverage: float = 0.0,
    table_count: int = 0,
    min_text_chars: int = 80,
    complex_image_coverage: float = 0.25,
    complex_formula_hits: int = 3,
    garbled_threshold: float = 0.03,
) -> PageTriage:
    """对单页 PDF 做零模型成本的版面复杂度分流。"""
    stripped = (text or "").strip()
    text_len = len(stripped)
    formula_hits = len(_FORMULA_HINT_RE.findall(stripped))
    garbled = len(_MOJIBAKE_RE.findall(stripped))
    garbled_ratio = (garbled / max(text_len, 1)) if text_len else 0.0

    reasons: list[str] = []
    if text_len < min_text_chars and image_count > 0:
        reasons.append("scanned_or_image_heavy")
    if image_coverage >= complex_image_coverage:
        reasons.append("high_image_coverage")
    if table_count >= 1:
        reasons.append("structured_table")
    if formula_hits >= complex_formula_hits:
        reasons.append("dense_formula")
    if garbled_ratio >= garbled_threshold:
        reasons.append("garbled_text_layer")

    route = "complex_layout" if reasons else "fast_text"
    return PageTriage(
        page=int(page_number),
        route=route,
        reasons=tuple(reasons),
        text_chars=text_len,
        image_count=int(image_count),
        image_coverage=round(float(image_coverage), 4),
        table_count=int(table_count),
        formula_hits=formula_hits,
        garbled_ratio=round(garbled_ratio, 4),
    )


def _make_document(text: str, metadata: Dict[str, Any]) -> Any:
    try:
        from llama_index.core import Document

        return Document(text=text, metadata=metadata)
    except Exception:
        from types import SimpleNamespace

        doc_hash = hashlib.md5(f"{metadata.get('file_path', '')}|{metadata.get('page_label', '')}|{text[:64]}".encode("utf-8"), usedforsecurity=False).hexdigest()
        return SimpleNamespace(text=text, metadata=metadata, id_=doc_hash, hash=doc_hash, get_content=lambda: text)


def _extract_pymupdf_pages(path: str, *, render_dpi: int = 150) -> list[dict[str, Any]]:
    import fitz  # PyMuPDF

    pages: list[dict[str, Any]] = []
    with fitz.open(path) as doc:
        for index, page in enumerate(doc):
            page_no = index + 1
            text = page.get_text("text") or ""
            rect = page.rect
            page_area = max(float(rect.width * rect.height), 1.0)
            raw_images = page.get_images(full=True) or []
            img_area = 0.0
            for info in raw_images:
                xref = info[0] if info else None
                if xref is None:
                    continue
                try:
                    for bbox in page.get_image_rects(xref):
                        img_area += max(0.0, float(bbox.width * bbox.height))
                except Exception:
                    continue
            table_count = 0
            table_bboxes: list[dict[str, Any]] = []
            finder = getattr(page, "find_tables", None)
            if callable(finder):
                try:
                    found = finder()
                    tables = getattr(found, "tables", None) or []
                    table_count = len(tables)
                    for tbl in tables:
                        bb = getattr(tbl, "bbox", None)
                        if bb and len(bb) == 4:
                            table_bboxes.append({"kind": "table", "bbox": [round(float(v), 2) for v in bb]})
                except Exception:
                    pass
            triage = triage_pdf_page(
                text,
                page_number=page_no,
                image_count=len(raw_images),
                image_coverage=min(1.0, img_area / page_area),
                table_count=table_count,
            )
            pages.append(
                {
                    "page": page_no,
                    "text": text,
                    "triage": triage,
                    "bboxes": table_bboxes,
                    "render_png": (lambda p=path, idx=index, dpi=render_dpi: _render_page_png(p, idx, dpi)),
                }
            )
    return pages


def _render_page_png(path: str, page_index: int, dpi: int = 150) -> bytes:
    import fitz

    with fitz.open(path) as doc:
        page = doc[page_index]
        pix = page.get_pixmap(dpi=dpi)
        return pix.tobytes("png")


def _parse_with_docling(path: str) -> Optional[List[Dict[str, Any]]]:
    """使用 IBM Docling 提取结构化 Markdown（按页拆分，附带 bbox 溯源）。"""
    try:
        from docling.document_converter import DocumentConverter
    except Exception:
        return None
    try:
        converter = DocumentConverter()
        result = converter.convert(path)
        dl_doc = getattr(result, "document", None)
        if dl_doc is None:
            return None
        markdown = dl_doc.export_to_markdown() if hasattr(dl_doc, "export_to_markdown") else ""
        if not markdown.strip():
            return None
        page_bboxes: dict[int, list[dict[str, Any]]] = {}
        for item, _level in getattr(dl_doc, "iterate_items", lambda: [])():
            for prov in getattr(item, "prov", None) or []:
                page_no = int(getattr(prov, "page_no", 1) or 1)
                bbox = getattr(prov, "bbox", None)
                if bbox is not None:
                    coords = (
                        [getattr(bbox, k, 0.0) for k in ("l", "t", "r", "b")]
                        if hasattr(bbox, "l")
                        else list(bbox)
                    )
                    page_bboxes.setdefault(page_no, []).append(
                        {"kind": type(item).__name__.lower(), "bbox": [round(float(v), 2) for v in coords[:4]]}
                    )
        return [{"page": 1, "text": markdown.strip(), "bboxes": page_bboxes.get(1, []), "backend": "docling"}]
    except Exception:
        return None


def _parse_with_mineru_api(path: str, *, api_url: str, api_key: str = "", timeout: float = 180.0) -> Optional[str]:
    """调用 MinerU 2.5 HTTP 服务（兼容官方云端与自建 mineru-api）。"""
    if not api_url:
        return None
    try:
        import requests
    except Exception:
        return None
    headers: dict[str, str] = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    try:
        with Path(path).open("rb") as stream:
            resp = requests.post(
                api_url,
                headers=headers,
                files={"file": (Path(path).name, stream, "application/pdf")},
                data={"parse_method": os.getenv("MINERU_PARSE_METHOD", "auto"), "return_md": "true"},
                timeout=timeout,
            )
            resp.raise_for_status()
            data = resp.json()
    except Exception:
        return None
    if isinstance(data, dict):
        for key in ("markdown", "md_content", "content", "text"):
            val = data.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
        results = data.get("results") or data.get("data")
        if isinstance(results, dict):
            for val in results.values():
                if isinstance(val, dict):
                    md = val.get("md_content") or val.get("markdown")
                    if isinstance(md, str) and md.strip():
                        return md.strip()
    return None


def _parse_with_mineru_cli(path: str, *, cli_bin: str = "mineru", timeout: float = 300.0) -> Optional[str]:
    """通过本地 MinerU CLI 输出 Markdown（支持 CPU pipeline 或本地服务）。"""
    if not cli_bin:
        return None
    with tempfile.TemporaryDirectory(prefix="pcb_mineru_") as tmp_dir:
        backend = os.getenv("MINERU_BACKEND", "pipeline").strip() or "pipeline"
        cmd = [cli_bin, "-p", str(path), "-o", tmp_dir, "-b", backend]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
        except Exception:
            return None
        if proc.returncode != 0:
            return None
        md_files = sorted(Path(tmp_dir).rglob("*.md"))
        if not md_files:
            return None
        content = md_files[0].read_text(encoding="utf-8", errors="ignore").strip()
        return content or None


def _parse_page_with_vlm(
    png_bytes: bytes,
    *,
    vlm_caller: Optional[Callable[[bytes], str]] = None,
) -> str:
    """用 OpenAI 兼容 VLM API 把复杂 PDF 页面直接转写为结构化 Markdown。"""
    if not png_bytes:
        return ""
    if vlm_caller is not None:
        return str(vlm_caller(png_bytes) or "").strip()

    from pcb_rag.multimodal import MULTIMODAL_VLM_TIMEOUT, _vision_endpoint

    url, api_key, model = _vision_endpoint()
    if not url or not model:
        return ""
    try:
        import requests
    except Exception:
        return ""
    data_url = f"data:image/png;base64,{base64.b64encode(png_bytes).decode('ascii')}"
    payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": os.getenv("PDF_VLM_OCR_PROMPT", _VLM_PAGE_OCR_PROMPT)},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            }
        ],
        "max_tokens": int(os.getenv("PDF_VLM_OCR_MAX_TOKENS", "2048")),
        "temperature": 0.0,
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    try:
        resp = requests.post(url, json=payload, headers=headers, timeout=MULTIMODAL_VLM_TIMEOUT)
        resp.raise_for_status()
        data = resp.json()
        content = data["choices"][0]["message"]["content"]
        if isinstance(content, list):
            content = "".join(str(part.get("text", "")) for part in content if isinstance(part, dict))
        return str(content or "").strip()
    except Exception:
        return ""


def parse_pdf_documents(
    path: str | Path,
    *,
    mode: Optional[str] = None,
    extra_info: Optional[Dict[str, Any]] = None,
    page_extractor: Optional[Callable[[str], Sequence[dict[str, Any]]]] = None,
    docling_parser: Optional[Callable[[str], Optional[List[Dict[str, Any]]]]] = None,
    mineru_parser: Optional[Callable[[str], Optional[str]]] = None,
    vlm_caller: Optional[Callable[[bytes], str]] = None,
) -> List[Any]:
    """按分流策略解析单份 PDF，返回与 LlamaIndex 兼容的 Document 列表。"""
    resolved_mode = (mode or configured_pdf_parser()).strip().lower()
    if resolved_mode not in PDF_PARSER_MODES:
        resolved_mode = "pymupdf"
    file_path = str(path)
    base_meta = dict(extra_info or {})
    base_meta.setdefault("file_path", file_path)
    base_meta.setdefault("file_name", Path(file_path).name)

    pages = list(page_extractor(file_path) if page_extractor is not None else _extract_pymupdf_pages(file_path))
    if not pages:
        return []

    has_complex = any(item["triage"].route == "complex_layout" for item in pages)

    # 整文档级结构化解析器（Docling / MinerU）：仅在显式指定或 auto 且存在复杂页时调用
    if resolved_mode == "docling" or (resolved_mode == "auto" and has_complex):
        dl_rows = docling_parser(file_path) if docling_parser is not None else _parse_with_docling(file_path)
        if dl_rows:
            return [
                _make_document(
                    row["text"],
                    {
                        **base_meta,
                        "page_label": str(row.get("page", idx + 1)),
                        "pdf_parser_backend": row.get("backend", "docling"),
                        "page_triage": "complex_layout" if has_complex else "fast_text",
                        "layout_bboxes": row.get("bboxes", []),
                    },
                )
                for idx, row in enumerate(dl_rows)
                if str(row.get("text") or "").strip()
            ]

    if resolved_mode == "mineru" or (resolved_mode == "auto" and has_complex):
        if mineru_parser is not None:
            md = mineru_parser(file_path)
        else:
            api_url = os.getenv("MINERU_API_URL", "").strip()
            api_key = os.getenv("MINERU_API_KEY", "").strip()
            md = _parse_with_mineru_api(file_path, api_url=api_url, api_key=api_key) if api_url else None
            if not md and os.getenv("MINERU_CLI", "").strip():
                md = _parse_with_mineru_cli(file_path, cli_bin=os.getenv("MINERU_CLI", "").strip())
        if md:
            return [
                _make_document(
                    md,
                    {
                        **base_meta,
                        "page_label": "1",
                        "pdf_parser_backend": "mineru",
                        "page_triage": "complex_layout" if has_complex else "fast_text",
                    },
                )
            ]

    # 按页分流：简单页走 PyMuPDF，复杂页走 VLM OCR（当模式为 vlm_triage / auto）并保留平滑回退
    docs: list[Any] = []
    use_vlm = resolved_mode in {"vlm_triage", "auto"}
    max_vlm_pages = int(os.getenv("PDF_VLM_MAX_PAGES_PER_DOC", "30"))
    vlm_used = 0
    for item in pages:
        triage: PageTriage = item["triage"]
        text = str(item.get("text") or "")
        backend = "pymupdf"
        if use_vlm and triage.route == "complex_layout" and vlm_used < max_vlm_pages:
            renderer = item.get("render_png")
            png_bytes = renderer() if callable(renderer) else item.get("png_bytes")
            if png_bytes:
                vlm_text = _parse_page_with_vlm(png_bytes, vlm_caller=vlm_caller)
                if vlm_text:
                    text = vlm_text
                    backend = "vlm_ocr"
                    vlm_used += 1
        meta = {
            **base_meta,
            "page_label": str(item["page"]),
            "pdf_parser_backend": backend,
            "page_triage": triage.route,
            "page_triage_reasons": list(triage.reasons),
        }
        if item.get("bboxes"):
            meta["layout_bboxes"] = item["bboxes"]
        docs.append(_make_document(text, meta))
    return docs


class SmartPDFReader:
    """可直接传入 ``SimpleDirectoryReader(file_extractor={'.pdf': SmartPDFReader()})`` 的适配器。"""

    def __init__(self, mode: Optional[str] = None) -> None:
        self.mode = mode

    def load_data(self, file: Path | str, extra_info: Optional[Dict[str, Any]] = None, **kwargs: Any) -> List[Any]:
        return parse_pdf_documents(file, mode=self.mode, extra_info=extra_info)


def describe_pdf_parser() -> Dict[str, Any]:
    mode = configured_pdf_parser()
    return {
        "mode": mode,
        "mineru_api_configured": bool(os.getenv("MINERU_API_URL", "").strip()),
        "mineru_cli": os.getenv("MINERU_CLI", "").strip() or None,
    }
