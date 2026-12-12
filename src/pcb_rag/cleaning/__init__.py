"""PCB-RAG 可插拔输入数据清理框架。

快速用法::

    from pcb_rag.cleaning import build_default_pipeline, clean_text, clean_directory

    # 1) 单段文本清洗
    res = clean_text("GB/T 4721一2021 规定厚度为 0 · 05 mm。")
    print(res.document.text, res.quality)

    # 2) 自定义阶段扩展
    pipe = build_default_pipeline("pcb_standard")
    pipe.disable("privacy_scrub")

    # 3) 目录级批量体检 / 清理（默认 dry_run=True）
    report = clean_directory("./data/nonFixed_docs", dry_run=True)
"""

from __future__ import annotations

from typing import Any, Dict, Sequence

from pcb_rag.cleaning.base import (
    CleaningDocument,
    CleaningPipeline,
    CleaningProfile,
    CleaningStage,
    DocumentCleaningResult,
    StageMetrics,
)
from pcb_rag.cleaning.quality import CorpusDeduplicator, assess_document_quality
from pcb_rag.cleaning.runner import clean_directory, load_file_for_cleaning
from pcb_rag.cleaning.stages import (
    CustomRegexStage,
    EncodingRepairStage,
    NoiseFilterStage,
    OcrGarbageStage,
    PcbStandardRepairStage,
    PrivacyScrubStage,
    TableAndLayoutStage,
    UnicodeNormalizeStage,
    WhitespacePolishStage,
    default_stages,
)

__all__ = [
    "CleaningDocument",
    "CleaningPipeline",
    "CleaningProfile",
    "CleaningStage",
    "CorpusDeduplicator",
    "CustomRegexStage",
    "DocumentCleaningResult",
    "EncodingRepairStage",
    "NoiseFilterStage",
    "OcrGarbageStage",
    "PcbStandardRepairStage",
    "PrivacyScrubStage",
    "StageMetrics",
    "TableAndLayoutStage",
    "UnicodeNormalizeStage",
    "WhitespacePolishStage",
    "assess_document_quality",
    "build_default_pipeline",
    "clean_directory",
    "clean_text",
    "default_stages",
    "load_file_for_cleaning",
]


def build_default_pipeline(
    profile: str | CleaningProfile | None = None,
    *,
    custom_rules: Sequence[Dict[str, Any]] = (),
) -> CleaningPipeline:
    """构建带全部默认阶段的清理管线实例。"""
    if isinstance(profile, CleaningProfile):
        resolved = profile
    elif isinstance(profile, str) and profile.strip():
        resolved = CleaningProfile.preset(profile.strip())
    else:
        resolved = CleaningProfile.from_env()
    return CleaningPipeline(default_stages(custom_rules=custom_rules), profile=resolved)


def clean_text(
    text: str,
    *,
    source_path: str = "<memory>",
    profile: str | CleaningProfile | None = None,
    custom_rules: Sequence[Dict[str, Any]] = (),
) -> DocumentCleaningResult:
    """便捷函数：对单段文本运行默认清理管线并返回结构化结果。"""
    pipe = build_default_pipeline(profile=profile, custom_rules=custom_rules)
    return pipe.clean_text(text, source_path=source_path)
