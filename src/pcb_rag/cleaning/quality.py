"""输入文档质量门控（Quality Gate）与语料级两级去重器（精确哈希 + 内容级 Shingle）。

结合 ``scripts/audit_corpus.py`` 在真实 PCB 语料上总结的严谨口径：
- **L1 精确去重**：基于清洗后文本（折叠空白）的 Blake2b 哈希；
- **L2 内容级重复判定**：20-gram Shingle Jaccard >= 0.50（能精准揪出如“同一标准改名存了两份”
  或“尾部多出 1.txt 副本”的重复，且不误伤共享前言的不同国标）；
- **L3 近重复提示**：8-gram Shingle Jaccard >= 0.15（仅作人工核查提示，不自动隔离）；
- **文档级质量门控**：乱码率、有效字符密度、最小长度、章节完整性（缺章预警）。
"""

from __future__ import annotations

import hashlib
import re
from typing import Any, Dict, List, Optional, Set, Tuple

from pcb_rag.cleaning.base import CleaningProfile, DocumentCleaningResult

__all__ = [
    "CorpusDeduplicator",
    "assess_document_quality",
]

_EFFECTIVE_CHAR_RE = re.compile(r"[\u4e00-\u9fffA-Za-z0-9]")
# 仅匹配行首真实章节号（1~25，排除 0.x 小数、带单位数值行如 "20 mm" / "10 ℃" 及过长正文行）
_CHAPTER_HEAD_RE = re.compile(
    r"^[ \t]*([1-9]|1\d|2[0-5])(?:\.\d{1,2}){0,2}[ \t]+"
    r"(?!(?:mm|cm|um|μm|µm|nm|mil|oz|℃|°C|%|MPa|GPa|kPa|Pa|kV|V|mA|A|W|MHz|GHz|kHz|Hz|Ω|ps|ns|ms|min|h|g|kg|s)\b)"
    r"([\u4e00-\u9fffA-Za-z][^\n|]{1,60})$",
    re.MULTILINE,
)
_WS_RE = re.compile(r"\s+")


def assess_document_quality(text: str, *, profile: Optional[CleaningProfile] = None) -> Dict[str, Any]:
    """对单份清洗后文档做多维质检并给出 ``reject`` / ``warnings`` 判定。"""
    from pcb_rag.preprocess_docs import calculate_chinese_ratio, calculate_garbage_ratio

    cfg = profile or CleaningProfile()
    body = (text or "").strip()
    n_chars = len(body)

    if n_chars == 0:
        return {
            "score": 0.0,
            "reject": True,
            "reasons": ["empty_document"],
            "warnings": [],
            "metrics": {"chars": 0, "garbage_ratio": 0.0, "effective_density": 0.0, "chinese_ratio": 0.0},
        }

    garbage_ratio = calculate_garbage_ratio(body)
    chinese_ratio = calculate_chinese_ratio(body)
    effective_count = len(_EFFECTIVE_CHAR_RE.findall(body))
    effective_density = effective_count / max(n_chars, 1)

    heads = [int(m.group(1)) for m in _CHAPTER_HEAD_RE.finditer(body)]
    chapters = sorted(set(heads))
    missing_interior: List[int] = []
    if len(chapters) >= 3:
        lo, hi = chapters[0], chapters[-1]
        missing_interior = [c for c in range(lo, hi + 1) if c not in chapters]
    chapter_gap = len(missing_interior) >= 2

    reasons: List[str] = []
    warnings: List[str] = []
    score = 1.0

    if n_chars < cfg.min_chars:
        reasons.append(f"too_short:{n_chars}<{cfg.min_chars}")
        score -= 0.65
    elif n_chars < cfg.warn_short_chars:
        warnings.append(f"short_document:{n_chars}")
        score -= 0.12

    if garbage_ratio > cfg.max_garbage_ratio:
        reasons.append(f"high_garbage_ratio:{garbage_ratio:.3f}>{cfg.max_garbage_ratio:.3f}")
        score -= 0.55
    elif garbage_ratio > cfg.max_garbage_ratio * 0.5:
        warnings.append(f"moderate_garbage_ratio:{garbage_ratio:.3f}")
        score -= 0.15

    if effective_density < cfg.min_effective_density:
        reasons.append(f"low_effective_density:{effective_density:.3f}<{cfg.min_effective_density:.3f}")
        score -= 0.45

    if chapter_gap:
        warnings.append(f"chapter_gap:missing={missing_interior}")
        score -= 0.08

    score = max(0.0, min(1.0, score))
    return {
        "score": round(score, 4),
        "reject": bool(reasons),
        "reasons": reasons,
        "warnings": warnings,
        "metrics": {
            "chars": n_chars,
            "garbage_ratio": round(garbage_ratio, 5),
            "effective_density": round(effective_density, 4),
            "chinese_ratio": round(chinese_ratio, 4),
            "chapters_found": chapters,
            "missing_chapters": missing_interior,
            "chapter_gap": chapter_gap,
        },
    }


def _compact(text: str) -> str:
    return _WS_RE.sub("", text or "")


def _shingle_hashes(compact: str, n: int, step: int = 1, cap: int = 20_000) -> Set[bytes]:
    length = len(compact)
    if length < n:
        return {hashlib.blake2b(compact.encode("utf-8"), digest_size=8).digest()} if compact else set()
    stride = max(step, (length - n) // cap + 1) if cap else step
    return {
        hashlib.blake2b(compact[i : i + n].encode("utf-8"), digest_size=8).digest()
        for i in range(0, length - n + 1, stride)
    }


def _jaccard(a: Set[bytes], b: Set[bytes]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if not inter:
        return 0.0
    return inter / len(a | b)


class CorpusDeduplicator:
    """跨文档两级去重与近重复审计器（面向整批输入语料）。"""

    def __init__(
        self,
        *,
        exact: bool = True,
        content_threshold: float = 0.50,
        near_warn_threshold: float = 0.15,
    ) -> None:
        self.exact = bool(exact)
        self.content_threshold = float(content_threshold)
        self.near_warn_threshold = float(near_warn_threshold)
        self._exact_hashes: Dict[str, str] = {}
        self._docs_20: List[Tuple[str, int, Set[bytes]]] = []
        self._docs_8: List[Tuple[str, int, Set[bytes]]] = []
        self.near_duplicate_pairs: List[Dict[str, Any]] = []

    def check_and_register(self, result: DocumentCleaningResult, *, quarantine_on_dup: bool = True) -> None:
        """检查文档是否与已收录语料重复；若非重复则登记入库。"""
        doc = result.document
        if result.decision == "quarantine" or not doc.text.strip():
            return

        compact = _compact(doc.text)
        if not compact:
            return

        # L1：精确内容去重（忽略空白差异）
        if self.exact:
            digest = hashlib.blake2b(compact.encode("utf-8"), digest_size=16).hexdigest()
            existing = self._exact_hashes.get(digest)
            if existing is not None:
                result.duplicate_of = existing
                result.duplicate_similarity = 1.0
                result.reasons.append(f"exact_duplicate_of:{existing}")
                doc.add_flag("exact_duplicate")
                if quarantine_on_dup:
                    result.decision = "quarantine"
                else:
                    result.decision = "warn"
                return

        # L2：20-gram 内容级重复（精确捕获重命名副本、略微 OCR 差异副本）
        grams_20 = _shingle_hashes(compact, n=20, step=2)
        c_len = len(compact)
        best_dup: Optional[Tuple[float, str]] = None
        for prev_path, prev_len, prev_grams in self._docs_20:
            if max(c_len, prev_len) > 3.0 * max(1, min(c_len, prev_len)):
                continue
            sim = _jaccard(grams_20, prev_grams)
            if sim >= self.content_threshold and (best_dup is None or sim > best_dup[0]):
                best_dup = (sim, prev_path)

        if best_dup is not None:
            sim, prev_path = best_dup
            result.duplicate_of = prev_path
            result.duplicate_similarity = sim
            result.reasons.append(f"content_duplicate_of:{prev_path}({sim:.2f})")
            doc.add_flag("content_duplicate")
            if quarantine_on_dup:
                result.decision = "quarantine"
            else:
                result.decision = "warn"
            return

        # L3：8-gram 近重复预警（不自动隔离，记录供人工审核）
        if c_len >= 2000 and self.near_warn_threshold > 0:
            grams_8 = _shingle_hashes(compact, n=8, step=3)
            for prev_path, _prev_len, prev_g8 in self._docs_8:
                sim8 = _jaccard(grams_8, prev_g8)
                if sim8 >= self.near_warn_threshold:
                    self.near_duplicate_pairs.append(
                        {"a": prev_path, "b": doc.source_path, "jaccard_8gram": round(sim8, 3)}
                    )
                    doc.add_warning(f"near_duplicate_hint:{prev_path}({sim8:.2f})")
            self._docs_8.append((doc.source_path, c_len, grams_8))

        if self.exact:
            self._exact_hashes[digest] = doc.source_path
        self._docs_20.append((doc.source_path, c_len, grams_20))
