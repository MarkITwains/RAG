"""输入数据清理框架的核心抽象：文档载体、阶段协议、配置档案与可编排管线。

纯标准库实现（零重型依赖），支持：
- 插件式阶段注册（``register`` / ``insert_before`` / ``disable`` / ``enable``）
- 逐阶段可观测统计（命中次数、字符变化、耗时、诊断标记）
- 确定性与幂等性保障（支持自定义外置正则规则文件）
- 质量门控与隔离决策（``accept`` / ``warn`` / ``quarantine``）
"""

from __future__ import annotations

import hashlib
import os
import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence

__all__ = [
    "CleaningDocument",
    "CleaningPipeline",
    "CleaningProfile",
    "CleaningStage",
    "DocumentCleaningResult",
    "StageMetrics",
]


@dataclass
class CleaningDocument:
    """流经输入清理管线的标准文档对象（兼容字节流与已解码文本）。"""

    source_path: str
    text: str = ""
    raw_bytes: Optional[bytes] = None
    encoding: str = "utf-8"
    metadata: Dict[str, Any] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)
    flags: List[str] = field(default_factory=list)
    stage_history: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def content_hash(self) -> str:
        return hashlib.blake2b((self.text or "").encode("utf-8"), digest_size=16).hexdigest()

    def add_flag(self, flag: str) -> None:
        if flag and flag not in self.flags:
            self.flags.append(flag)

    def add_warning(self, message: str) -> None:
        if message and message not in self.warnings:
            self.warnings.append(message)


@dataclass(frozen=True)
class StageMetrics:
    """单个清理阶段的执行统计。"""

    stage: str
    changed: bool = False
    chars_before: int = 0
    chars_after: int = 0
    edits: int = 0
    elapsed_ms: float = 0.0
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CleaningProfile:
    """输入数据清理配置档案（内置 ``minimal`` / ``pcb_standard`` / ``strict`` 三档）。"""

    name: str = "pcb_standard"
    repair_encoding: bool = True
    normalize_unicode: bool = True
    clean_ocr_garbage: bool = True
    preserve_table_spacing: bool = True
    repair_pcb_standards: bool = True
    repair_ocr_decimals: bool = True
    repair_section_numbers: bool = True
    normalize_units: bool = True
    strip_toc_lines: bool = True
    strip_page_numbers: bool = True
    strip_lone_punctuation: bool = True
    strip_repeated_headers: bool = True
    header_repeat_min: int = 4
    convert_aligned_tables: bool = True
    repair_hyphenation: bool = True
    scrub_pii: bool = False
    dedupe_exact: bool = True
    dedupe_content_threshold: float = 0.50
    near_dup_warn_threshold: float = 0.15
    min_chars: int = 80
    warn_short_chars: int = 1500
    max_garbage_ratio: float = 0.12
    min_effective_density: float = 0.25
    quarantine_on_duplicate: bool = True
    quarantine_on_low_quality: bool = True
    custom_rules_file: str = ""

    @classmethod
    def preset(cls, name: str = "pcb_standard", **overrides: Any) -> "CleaningProfile":
        key = (name or "pcb_standard").strip().lower()
        if key == "minimal":
            base: Dict[str, Any] = {
                "name": "minimal",
                "repair_pcb_standards": False,
                "repair_ocr_decimals": False,
                "strip_toc_lines": False,
                "strip_page_numbers": False,
                "strip_lone_punctuation": False,
                "strip_repeated_headers": False,
                "convert_aligned_tables": False,
                "quarantine_on_duplicate": False,
                "quarantine_on_low_quality": False,
            }
        elif key == "strict":
            base = {
                "name": "strict",
                "min_chars": 200,
                "max_garbage_ratio": 0.06,
                "min_effective_density": 0.35,
                "dedupe_content_threshold": 0.45,
                "scrub_pii": True,
                "quarantine_on_duplicate": True,
                "quarantine_on_low_quality": True,
            }
        else:
            base = {"name": "pcb_standard"}
        for k, v in overrides.items():
            if v is not None:
                base[k] = v
        return cls(**base)

    @classmethod
    def from_env(cls, **overrides: Any) -> "CleaningProfile":
        def _env_bool(key: str, default: Optional[bool] = None) -> Optional[bool]:
            raw = os.getenv(key)
            if raw is None or raw == "":
                return default
            return raw.strip().lower() not in {"0", "false", "no", "off"}

        explicit_name = overrides.pop("name", None)
        preset_name = (
            str(explicit_name).strip().lower()
            if explicit_name
            else os.getenv("DATA_CLEANING_PROFILE", "pcb_standard").strip().lower()
        ) or "pcb_standard"
        env_overrides: Dict[str, Any] = {
            "scrub_pii": _env_bool("DATA_CLEANING_SCRUB_PII"),
            "strip_toc_lines": _env_bool("DATA_CLEANING_STRIP_TOC"),
            "strip_repeated_headers": _env_bool("DATA_CLEANING_STRIP_HEADERS"),
            "convert_aligned_tables": _env_bool("DATA_CLEANING_CONVERT_TABLES"),
            "quarantine_on_duplicate": _env_bool("DATA_CLEANING_QUARANTINE_DUPS"),
            "quarantine_on_low_quality": _env_bool("DATA_CLEANING_QUARANTINE_LOW_QUALITY"),
            "custom_rules_file": os.getenv("DATA_CLEANING_RULES_FILE", "").strip() or None,
        }
        if os.getenv("DATA_CLEANING_MIN_CHARS"):
            env_overrides["min_chars"] = max(0, int(os.getenv("DATA_CLEANING_MIN_CHARS", "80")))
        if os.getenv("DATA_CLEANING_MAX_GARBAGE_RATIO"):
            env_overrides["max_garbage_ratio"] = float(os.getenv("DATA_CLEANING_MAX_GARBAGE_RATIO", "0.12"))
        for key, value in overrides.items():
            if value is not None:
                env_overrides[key] = value
        return cls.preset(preset_name, **env_overrides)


class CleaningStage(ABC):
    """可插拔文本清理阶段基类。"""

    name: str = "unnamed_stage"

    def enabled(self, profile: CleaningProfile) -> bool:
        return True

    @abstractmethod
    def process(self, doc: CleaningDocument, profile: CleaningProfile) -> Dict[str, Any]:
        """原地更新 ``doc``，返回包含 ``edits`` 与阶段统计明细的字典。"""


@dataclass
class DocumentCleaningResult:
    """单份文档的完整清理与质检结果。"""

    document: CleaningDocument
    decision: str  # "accept" | "warn" | "quarantine" | "error"
    reasons: List[str] = field(default_factory=list)
    quality: Dict[str, Any] = field(default_factory=dict)
    duplicate_of: Optional[str] = None
    duplicate_similarity: float = 0.0
    chars_before: int = 0
    chars_after: int = 0
    elapsed_ms: float = 0.0

    def to_summary(self) -> Dict[str, Any]:
        return {
            "source_path": self.document.source_path,
            "encoding": self.document.encoding,
            "decision": self.decision,
            "reasons": list(self.reasons),
            "flags": list(self.document.flags),
            "warnings": list(self.document.warnings),
            "duplicate_of": self.duplicate_of,
            "duplicate_similarity": round(float(self.duplicate_similarity), 4),
            "chars_before": self.chars_before,
            "chars_after": self.chars_after,
            "content_hash": self.document.content_hash,
            "quality": self.quality,
            "stages": list(self.document.stage_history),
            "elapsed_ms": round(self.elapsed_ms, 2),
        }


class CleaningPipeline:
    """可编排、可观测、支持插件扩展的多阶段输入数据清理管线。"""

    def __init__(
        self,
        stages: Sequence[CleaningStage] = (),
        *,
        profile: Optional[CleaningProfile] = None,
    ) -> None:
        self._stages: List[CleaningStage] = list(stages)
        self._disabled: set[str] = set()
        self.profile: CleaningProfile = profile or CleaningProfile()

    @property
    def stage_names(self) -> List[str]:
        return [stage.name for stage in self._stages]

    def register(self, stage: CleaningStage) -> "CleaningPipeline":
        """追加一个自定义清理阶段到管线末尾（若同名已存在则替换）。"""
        for idx, existing in enumerate(self._stages):
            if existing.name == stage.name:
                self._stages[idx] = stage
                return self
        self._stages.append(stage)
        return self

    def insert_before(self, target_name: str, stage: CleaningStage) -> "CleaningPipeline":
        """在指定阶段之前插入自定义阶段。"""
        for idx, existing in enumerate(self._stages):
            if existing.name == target_name:
                self._stages.insert(idx, stage)
                return self
        self._stages.append(stage)
        return self

    def disable(self, stage_name: str) -> "CleaningPipeline":
        self._disabled.add(stage_name)
        return self

    def enable(self, stage_name: str) -> "CleaningPipeline":
        self._disabled.discard(stage_name)
        return self

    def clean_document(
        self,
        doc: CleaningDocument,
        *,
        profile: Optional[CleaningProfile] = None,
    ) -> DocumentCleaningResult:
        """对单份文档顺序执行所有启用的清理阶段并产出质量评估。"""
        from pcb_rag.cleaning.quality import assess_document_quality

        active_profile = profile or self.profile
        t0 = time.monotonic()
        started_from_bytes = bool(doc.raw_bytes is not None and not doc.text)
        chars_before = len(doc.text)

        for stage in self._stages:
            if stage.name in self._disabled or not stage.enabled(active_profile):
                continue
            st_start = time.monotonic()
            before_text = doc.text
            before_len = len(before_text)
            details = stage.process(doc, active_profile) or {}
            after_len = len(doc.text)
            if started_from_bytes and chars_before == 0 and after_len > 0:
                # 首次从字节流解码出文本后记录真实字符基线，避免将 UTF-8 字节数误当作字符数
                chars_before = after_len
            metrics = StageMetrics(
                stage=stage.name,
                changed=(doc.text != before_text),
                chars_before=before_len,
                chars_after=after_len,
                edits=int(details.get("edits", 0) or 0),
                elapsed_ms=round((time.monotonic() - st_start) * 1000.0, 3),
                details={k: v for k, v in details.items() if k != "edits"},
            )
            doc.stage_history.append(metrics.to_dict())

        quality = assess_document_quality(doc.text, profile=active_profile)
        reasons: List[str] = list(quality.get("reasons") or [])
        decision = "accept"
        if quality.get("reject"):
            decision = "quarantine" if active_profile.quarantine_on_low_quality else "warn"
        elif quality.get("warnings") or doc.warnings:
            decision = "warn"
            for w in quality.get("warnings") or []:
                doc.add_warning(w)

        return DocumentCleaningResult(
            document=doc,
            decision=decision,
            reasons=reasons,
            quality=quality,
            chars_before=chars_before,
            chars_after=len(doc.text),
            elapsed_ms=(time.monotonic() - t0) * 1000.0,
        )

    def clean_text(
        self,
        text: str,
        *,
        source_path: str = "<memory>",
        profile: Optional[CleaningProfile] = None,
    ) -> DocumentCleaningResult:
        doc = CleaningDocument(source_path=source_path, text=text or "")
        return self.clean_document(doc, profile=profile)
