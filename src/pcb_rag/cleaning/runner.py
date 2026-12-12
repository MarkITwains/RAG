"""目录级批量输入数据清理器、隔离区管理、审计报告与 CLI 入口。

支持读取 ``.txt`` / ``.md`` / ``.text``（以及可选 ``.pdf`` / ``.docx``），
将清洗后的干净 UTF-8 文档写入 ``--output-dir``，将残缺/高乱码/重复文档移入
``--quarantine-dir``（并附隔离清单），同时输出完整可追溯的 ``cleaning_report.json``。

绝不原地覆盖 ``--input-dir``（除非显式传入 ``--in-place``）。

CLI 用法::

    # 1) 预览体检与清理效果（不写入任何文件）
    python -m pcb_rag.cleaning --input-dir ./data/nonFixed_docs --dry-run

    # 2) 将原始语料清洗至标准入库目录，重复/劣质文件输出到隔离区
    python -m pcb_rag.cleaning \\
      --input-dir ./data/nonFixed_docs \\
      --output-dir ./data/clear_docs \\
      --quarantine-dir ./data/quarantine_docs \\
      --report ./data/cleaning_report.json
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from pcb_rag.cleaning.base import CleaningDocument, CleaningPipeline, CleaningProfile
from pcb_rag.cleaning.quality import CorpusDeduplicator
from pcb_rag.cleaning.stages import default_stages
from pcb_rag.revisions import atomic_json

TEXT_EXTENSIONS = frozenset({".txt", ".md", ".text"})
RICH_EXTENSIONS = frozenset({".pdf", ".docx"})

__all__ = [
    "clean_directory",
    "load_file_for_cleaning",
    "main",
]


def load_file_for_cleaning(path: Path) -> CleaningDocument:
    """将磁盘文件载入为 ``CleaningDocument``（文本文件保留原始字节以便自动修编码）。"""
    ext = path.suffix.lower()
    if ext in TEXT_EXTENSIONS:
        return CleaningDocument(
            source_path=str(path),
            raw_bytes=path.read_bytes(),
            metadata={"file_ext": ext, "file_name": path.name},
        )
    if ext == ".pdf":
        from pcb_rag.pdf_parser import parse_pdf_documents

        docs = parse_pdf_documents(path)
        joined = "\n\n".join(str(getattr(d, "text", "") or "") for d in docs if str(getattr(d, "text", "") or "").strip())
        return CleaningDocument(
            source_path=str(path),
            text=joined,
            encoding="utf-8",
            metadata={"file_ext": ext, "file_name": path.name, "pages": len(docs)},
        )
    if ext == ".docx":
        import docx  # python-docx

        document = docx.Document(str(path))
        parts: List[str] = [p.text for p in document.paragraphs if p.text and p.text.strip()]
        for table in document.tables:
            rows = [[cell.text.strip() for cell in row.cells] for row in table.rows]
            rows = [r for r in rows if any(r)]
            if len(rows) >= 2:
                header = "| " + " | ".join(rows[0]) + " |"
                sep = "| " + " | ".join("---" for _ in rows[0]) + " |"
                body = ["| " + " | ".join(r) + " |" for r in rows[1:]]
                parts.append("\n".join([header, sep, *body]))
        return CleaningDocument(
            source_path=str(path),
            text="\n\n".join(parts),
            encoding="utf-8",
            metadata={"file_ext": ext, "file_name": path.name},
        )
    raise ValueError(f"unsupported file extension for cleaning: {ext}")


def clean_directory(
    input_dir: str | Path,
    *,
    output_dir: Optional[str | Path] = None,
    quarantine_dir: Optional[str | Path] = None,
    report_path: Optional[str | Path] = None,
    pipeline: Optional[CleaningPipeline] = None,
    profile: Optional[CleaningProfile] = None,
    include_rich_docs: bool = False,
    dry_run: bool = True,
) -> Dict[str, Any]:
    """批量清理输入目录，执行多阶段清洗、语料级去重与质量门控，输出结构化审计报告。"""
    started = time.monotonic()
    src_root = Path(input_dir)
    if not src_root.is_dir():
        raise FileNotFoundError(f"input directory does not exist: {src_root}")

    active_profile = profile or (pipeline.profile if pipeline is not None else CleaningProfile.from_env())
    active_pipeline = pipeline or CleaningPipeline(default_stages(), profile=active_profile)
    deduper = CorpusDeduplicator(
        exact=active_profile.dedupe_exact,
        content_threshold=active_profile.dedupe_content_threshold,
        near_warn_threshold=active_profile.near_dup_warn_threshold,
    )

    allowed_exts = set(TEXT_EXTENSIONS) | (set(RICH_EXTENSIONS) if include_rich_docs else set())
    all_files = sorted(p for p in src_root.rglob("*") if p.is_file())
    stray_files: List[str] = []
    target_files: List[Path] = []
    for path in all_files:
        if path.suffix.lower() in allowed_exts:
            target_files.append(path)
        else:
            stray_files.append(str(path.relative_to(src_root)).replace("\\", "/"))

    out_root = Path(output_dir) if output_dir else None
    quar_root = Path(quarantine_dir) if quarantine_dir else None

    file_summaries: List[Dict[str, Any]] = []
    decision_counts: Counter[str] = Counter()
    stage_edit_totals: Counter[str] = Counter()
    encoding_counts: Counter[str] = Counter()
    total_chars_before = 0
    total_chars_after = 0

    for path in target_files:
        rel_path = path.relative_to(src_root)
        rel_str = str(rel_path).replace("\\", "/")
        try:
            doc = load_file_for_cleaning(path)
            doc.source_path = rel_str
            res = active_pipeline.clean_document(doc, profile=active_profile)
            deduper.check_and_register(res, quarantine_on_dup=active_profile.quarantine_on_duplicate)
        except Exception as exc:
            decision_counts["error"] += 1
            file_summaries.append(
                {
                    "source_path": rel_str,
                    "decision": "error",
                    "reasons": [f"{type(exc).__name__}: {exc}"],
                }
            )
            continue

        decision_counts[res.decision] += 1
        encoding_counts[res.document.encoding] += 1
        total_chars_before += res.chars_before
        total_chars_after += res.chars_after
        for st in res.document.stage_history:
            stage_edit_totals[st["stage"]] += int(st.get("edits", 0) or 0)

        summary = res.to_summary()

        # 落盘：accept / warn 写入 output_dir（富文档统一输出为 .txt），quarantine 写入 quarantine_dir
        if not dry_run:
            out_rel = rel_path if rel_path.suffix.lower() in TEXT_EXTENSIONS else rel_path.with_suffix(".txt")
            if res.decision == "quarantine":
                if quar_root is not None:
                    dest = quar_root / out_rel
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_text(res.document.text, encoding="utf-8")
                    summary["quarantined_path"] = str(dest)
            elif out_root is not None:
                dest = out_root / out_rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(res.document.text, encoding="utf-8")
                summary["output_path"] = str(dest)

        file_summaries.append(summary)

    report: Dict[str, Any] = {
        "dry_run": dry_run,
        "input_dir": str(src_root.resolve()),
        "output_dir": str(out_root.resolve()) if out_root else None,
        "quarantine_dir": str(quar_root.resolve()) if quar_root else None,
        "profile": asdict(active_profile),
        "stages": active_pipeline.stage_names,
        "totals": {
            "scanned_files": len(target_files),
            "stray_files": len(stray_files),
            "accepted": decision_counts["accept"],
            "warned": decision_counts["warn"],
            "quarantined": decision_counts["quarantine"],
            "errors": decision_counts["error"],
            "chars_before": total_chars_before,
            "chars_after": total_chars_after,
        },
        "stage_edits": dict(stage_edit_totals),
        "encodings": dict(encoding_counts),
        "stray_files": stray_files,
        "near_duplicate_hints": list(deduper.near_duplicate_pairs),
        "files": file_summaries,
        "elapsed_ms": round((time.monotonic() - started) * 1000.0, 2),
    }

    if report_path:
        atomic_json(Path(report_path), report)
    if not dry_run and quar_root is not None and decision_counts["quarantine"] > 0:
        atomic_json(
            quar_root / "quarantine_manifest.json",
            [row for row in file_summaries if row.get("decision") == "quarantine"],
        )

    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI 入口：批量预览或执行输入语料清理（默认 ``--dry-run`` 不改写文件）。"""
    from pcb_rag.env_loader import load_project_env

    load_project_env()
    parser = argparse.ArgumentParser(description="PCB-RAG 输入数据清理框架（编码/OCR/标准号/表格/去重/质检）")
    parser.add_argument("--input-dir", "-i", default=os.getenv("DATA_DIR", "./data/clear_docs"), help="原始输入目录")
    parser.add_argument("--output-dir", "-o", default="", help="清洗后输出目录（未指定 --execute 时仅预览）")
    parser.add_argument("--quarantine-dir", "-q", default="", help="隔离区目录（存放重复或低质量文档）")
    parser.add_argument("--report", "-r", default="", help="输出 JSON 审计报告路径")
    parser.add_argument("--profile", choices=("minimal", "pcb_standard", "strict"), default=None, help="清理配置档案")
    parser.add_argument("--rules-file", default="", help="外置自定义正则规则 JSON 文件")
    parser.add_argument("--disable-stage", action="append", default=[], help="禁用的阶段名（可多次指定）")
    parser.add_argument("--include-rich-docs", action="store_true", help="一并清洗 .pdf 与 .docx（输出为 .txt）")
    parser.add_argument("--execute", action="store_true", help="实际写出清洗后文件（不传则默认 dry-run 预览）")
    parser.add_argument("--in-place", action="store_true", help="允许 output-dir 与 input-dir 相同（原地覆写，慎用）")
    parser.add_argument("--json", action="store_true", help="以完整 JSON 打印结果")
    args = parser.parse_args(argv)

    dry_run = not args.execute
    out_dir = args.output_dir.strip() or (args.input_dir if args.in_place else "")
    if not dry_run:
        if not out_dir:
            parser.error("--execute requires --output-dir (or explicit --in-place)")
        if Path(out_dir).resolve() == Path(args.input_dir).resolve() and not args.in_place:
            parser.error("output-dir equals input-dir; pass --in-place explicitly to overwrite source files")

    profile = CleaningProfile.from_env(
        name=args.profile,
        custom_rules_file=args.rules_file.strip() or None,
    )
    pipeline = CleaningPipeline(default_stages(), profile=profile)
    for name in args.disable_stage:
        pipeline.disable(name.strip())

    report = clean_directory(
        args.input_dir,
        output_dir=out_dir or None,
        quarantine_dir=args.quarantine_dir.strip() or None,
        report_path=args.report.strip() or None,
        pipeline=pipeline,
        profile=profile,
        include_rich_docs=args.include_rich_docs,
        dry_run=dry_run,
    )

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        t = report["totals"]
        print(
            json.dumps(
                {
                    "dry_run": report["dry_run"],
                    "profile": report["profile"]["name"],
                    "totals": t,
                    "stage_edits": report["stage_edits"],
                    "near_duplicate_hints": len(report["near_duplicate_hints"]),
                    "elapsed_ms": report["elapsed_ms"],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    return 1 if report["totals"]["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
