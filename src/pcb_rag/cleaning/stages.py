"""输入数据清理框架的内置阶段集合（面向 PCB 工程规范、EDA 手册与技术 PDF/TXT）。

全部基于纯标准库（复用 ``pcb_rag.preprocess_docs`` 与 ``pcb_rag.multimodal`` 的纯逻辑工具），
每个阶段均满足**幂等性**与**可独立开关**，支持通过外置 JSON 规则文件追加自定义正则清洗规则。
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from pcb_rag.cleaning.base import CleaningDocument, CleaningProfile, CleaningStage

__all__ = [
    "CustomRegexStage",
    "EncodingRepairStage",
    "NoiseFilterStage",
    "OcrGarbageStage",
    "PcbStandardRepairStage",
    "PrivacyScrubStage",
    "TableAndLayoutStage",
    "UnicodeNormalizeStage",
    "WhitespacePolishStage",
    "default_stages",
]

# ---------------------------------------------------------------------------
# 正则常量
# ---------------------------------------------------------------------------
_ZERO_WIDTH_RE = re.compile(r"[\ufeff\u200b\u200c\u200d\u2060\u00ad]")
_CTRL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

# PCB 单位集合（严格限定在数字后触发，防止误改普通英文单词）
_PCB_UNITS = (
    r"mm|cm|um|μm|µm|nm|mil|oz|℃|°C|%|MPa|GPa|kPa|Pa|N/mm|N/m|kV|V|mA|A|W|"
    r"MHz|GHz|kHz|Hz|Ω|ohm|ps|ns|ms|s|min|h|g|kg|GB|MB"
)

# 1) 标准号中的 OCR 损坏：
#    - "GB/T 4721一2021" -> "GB/T 4721-2021"
#    - "GB/ T 18373" / "GB / T 18373" -> "GB/T 18373"
_STD_SLASH_SPACE_RE = re.compile(r"\b(GB|SJ)\s*/\s*(T)\b", re.IGNORECASE)
_STD_CN_HYPHEN_RE = re.compile(
    r"\b((?:GB/T|GB|SJ/T|SJ|IPC|ISO|IEC|MIL|UL|ASTM)\s*[-–—]?\s*\d+(?:\.\d+)*[A-Za-z]?)\s*[一—–]\s*(\d{4})\b",
    re.IGNORECASE,
)

# 2) OCR 中点小数点损坏："0 · 05 mm" -> "0.05 mm"、"6 · 4 mm" -> "6.4 mm"
_OCR_MIDDOT_DECIMAL_RE = re.compile(
    rf"(?<![\d\.])(\d{{1,5}})\s*[·•]\s*(\d{{1,5}})\s*({_PCB_UNITS})(?![A-Za-z])"
)
# 3) OCR 小数点后多余空格："2. 66 GHz" -> "2.66 GHz"、"0. 05 mm" -> "0.05 mm"
_OCR_SPACED_DECIMAL_RE = re.compile(
    rf"(?<![\d\.])(\d{{1,5}})\.\s+(\d{{1,5}})\s*({_PCB_UNITS})(?![A-Za-z])"
)
# 4) 行首多级章节号点号后多余空格："1. 3. 1　计算机系统推荐配置" -> "1.3.1 计算机系统推荐配置"
_SPACED_SECTION_RE = re.compile(
    r"^([ \t]*)([1-9]\d?(?:\.\s+\d{1,2}){1,3})([ \t]+)(?!\s*(?:" + _PCB_UNITS + r")\b)([^\s|].*)$",
    re.MULTILINE,
)
# 5) 句中条款号误识别为逗号："GB/T 4721-2021中6，2的规定" -> "GB/T 4721-2021中6.2的规定"
_INLINE_CLAUSE_COMMA_RE = re.compile(
    r"(中|第|见|按|条|款|详见|参见)\s*([1-9]\d?)\s*[，,]\s*(\d{1,2}(?:\.\d{1,2})?)\s*(的|条|款|节|规定|要求)"
)
# 6) 单位符号规整："0.05 um" / "0.05 µm" / "0.05 μ m" -> "0.05 μm"；"260 ° C" -> "260 ℃"
_UNIT_UM_RE = re.compile(r"(\d+(?:\.\d+)?)\s*[uµμ]\s*m\b")
_UNIT_CELSIUS_RE = re.compile(r"(\d+(?:\.\d+)?)\s*°\s*C\b")

# 噪声行识别
_TOC_DOT_LEADER_RE = re.compile(r"^.{1,80}?(?:\.{5,}|…{3,}|·{5,}|_{5,})\s*\d{1,4}\s*$")
_PAGE_NUMBER_LINE_RE = re.compile(
    r"^\s*(?:[-–—]\s*\d{1,4}\s*[-–—]|第\s*\d{1,4}\s*页(?:\s*[/／]\s*共?\s*\d{1,4}\s*页)?|Page\s+\d{1,4}(?:\s+of\s+\d{1,4})?)\s*$",
    re.IGNORECASE,
)
_LONE_PUNCT_LINE_RE = re.compile(r"^\s*[\.·•…,~`^;；:：]{1,2}\s*$")
_MD_TABLE_SEP_RE = re.compile(r"^\s*\|?(?:\s*:?-{2,}:?\s*\|)+\s*:?-{2,}:?\s*\|?\s*$")
_SECTION_START_RE = re.compile(r"^\s*(?:\d+(?:\.\d+){0,4}\s+\S|第[一二三四五六七八九十百\d]+[章节条款]|附录\s*[A-Za-z]|#+\s+)")

# 英文跨行断词连字符："imped-\nance" -> "impedance"（不误合并带连字符的型号如 FR-\n4 或 IPC-\n6012）
_EN_HYPHEN_BREAK_RE = re.compile(r"([a-z]{3,})-\n([a-z]{2,})")

# 可选企业脱敏规则（仅 scrub_pii=True 时启用）
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
_CN_PHONE_RE = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")
_SECRET_TOKEN_RE = re.compile(r"\b(?:sk-[A-Za-z0-9_\-]{20,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})\b")


class EncodingRepairStage(CleaningStage):
    """阶段 1：字节编码检测、UTF-8/GBK/GB18030 解码与 Mojibake 乱码逆修复。"""

    name = "encoding_repair"

    def enabled(self, profile: CleaningProfile) -> bool:
        return profile.repair_encoding

    def process(self, doc: CleaningDocument, profile: CleaningProfile) -> Dict[str, Any]:
        from pcb_rag.preprocess_docs import (
            detect_encoding,
            score_text_quality,
            try_mojibake_repair,
        )

        edits = 0
        method = "passthrough"

        if doc.raw_bytes is not None and not doc.text:
            raw = doc.raw_bytes
            detected, _conf = detect_encoding(raw)
            detected_norm = (detected or "utf-8").strip().lower()
            candidates: List[str] = [detected_norm]
            for fallback in ("utf-8-sig", "utf-8", "gb18030", "gbk", "gb2312"):
                if fallback not in candidates:
                    candidates.append(fallback)
            best_text = ""
            best_enc = "utf-8"
            best_score = float("inf")
            for enc in candidates:
                try:
                    decoded = raw.decode(enc)
                except (UnicodeDecodeError, LookupError):
                    continue
                sc = score_text_quality(decoded)
                if sc < best_score:
                    best_score = sc
                    best_text = decoded
                    best_enc = enc.lower()
                if sc < 0.05:
                    break
            if not best_text and raw:
                best_text = raw.decode("utf-8", errors="replace")
                best_enc = "utf-8(forced)"
            doc.text = best_text
            doc.encoding = best_enc
            method = f"decoded:{best_enc}"
            if best_enc not in {"utf-8", "utf-8-sig"}:
                edits += 1
                doc.add_flag(f"reencoded:{best_enc}")

        if doc.text:
            repaired = try_mojibake_repair(doc.text)
            if repaired is not None:
                before_score = score_text_quality(doc.text)
                if repaired[2] + 0.02 < before_score:
                    doc.text = repaired[0]
                    doc.encoding = repaired[1]
                    method = repaired[1]
                    edits += 1
                    doc.add_flag("mojibake_repaired")

        return {"edits": edits, "encoding": doc.encoding, "method": method}


class UnicodeNormalizeStage(CleaningStage):
    """阶段 2：换行统一、零宽/控制字符移除与全角空白规范化。"""

    name = "unicode_normalize"

    def enabled(self, profile: CleaningProfile) -> bool:
        return profile.normalize_unicode

    def process(self, doc: CleaningDocument, profile: CleaningProfile) -> Dict[str, Any]:
        if not doc.text:
            return {"edits": 0}
        text = doc.text
        edits = 0

        new_text = text.replace("\r\n", "\n").replace("\r", "\n")
        if new_text != text:
            edits += 1
            text = new_text

        new_text, n_zw = _ZERO_WIDTH_RE.subn("", text)
        edits += n_zw
        text = new_text

        new_text, n_ctrl = _CTRL_CHAR_RE.subn("", text)
        edits += n_ctrl
        text = new_text

        # 全角空白（\u3000）与不间断空格（\u00a0）转标准空格，避免破坏中文章节/段落识别
        new_text = text.replace("\u3000", " ").replace("\u00a0", " ")
        if new_text != text:
            edits += text.count("\u3000") + text.count("\u00a0")
            text = new_text

        doc.text = text
        return {"edits": edits}


class OcrGarbageStage(CleaningStage):
    """阶段 3：清理 OCR 替换字符与非法私用区 Unicode，保留表格列对齐空格。"""

    name = "ocr_garbage"

    def enabled(self, profile: CleaningProfile) -> bool:
        return profile.clean_ocr_garbage

    def process(self, doc: CleaningDocument, profile: CleaningProfile) -> Dict[str, Any]:
        from pcb_rag.preprocess_docs import GARBAGE_PATTERNS, calculate_garbage_ratio, is_valid_char

        if not doc.text:
            return {"edits": 0, "garbage_before": 0.0, "garbage_after": 0.0}

        text = doc.text
        before_ratio = calculate_garbage_ratio(text)
        edits = 0

        if "\ufffd" in text:
            edits += text.count("\ufffd")
            text = text.replace("\ufffd", "")

        for pattern in GARBAGE_PATTERNS:
            text, count = re.subn(pattern, "", text)
            edits += count

        kept_chars: List[str] = []
        dropped = 0
        for ch in text:
            if ch.isspace() or is_valid_char(ch):
                kept_chars.append(ch)
            else:
                dropped += 1
        edits += dropped
        cleaned = "".join(kept_chars)
        after_ratio = calculate_garbage_ratio(cleaned)

        # 防御性回退：若清洗反而让乱码率上升，保持原样
        if after_ratio <= before_ratio + 0.005:
            doc.text = cleaned
        else:
            doc.add_warning("ocr_garbage_rollback")
            edits = 0
            after_ratio = before_ratio

        return {
            "edits": edits,
            "garbage_before": round(before_ratio, 5),
            "garbage_after": round(after_ratio, 5),
        }


class PcbStandardRepairStage(CleaningStage):
    """阶段 4：PCB 工业标准专项 OCR 修复（标准号、数值小数点、章节号、单位符号）。"""

    name = "pcb_standard_repair"

    def enabled(self, profile: CleaningProfile) -> bool:
        return any(
            (
                profile.repair_pcb_standards,
                profile.repair_ocr_decimals,
                profile.repair_section_numbers,
                profile.normalize_units,
            )
        )

    def process(self, doc: CleaningDocument, profile: CleaningProfile) -> Dict[str, Any]:
        from pcb_rag.preprocess_docs import normalize_ocr_section_numbers

        if not doc.text:
            return {"edits": 0}
        text = doc.text
        counts = {
            "standard_codes": 0,
            "decimals": 0,
            "section_numbers": 0,
            "units": 0,
        }

        if profile.repair_pcb_standards:
            text, n1 = _STD_SLASH_SPACE_RE.subn(lambda m: f"{m.group(1).upper()}/{m.group(2).upper()}", text)
            text, n2 = _STD_CN_HYPHEN_RE.subn(lambda m: f"{m.group(1)}-{m.group(2)}", text)
            counts["standard_codes"] = n1 + n2

        if profile.repair_ocr_decimals:
            text, n1 = _OCR_MIDDOT_DECIMAL_RE.subn(r"\1.\2 \3", text)
            text, n2 = _OCR_SPACED_DECIMAL_RE.subn(r"\1.\2 \3", text)
            counts["decimals"] = n1 + n2

        if profile.repair_section_numbers:
            before_sec = text
            text = normalize_ocr_section_numbers(text)
            if text != before_sec:
                counts["section_numbers"] += 1

            def _compact_section(match: re.Match) -> str:
                indent, sec, _ws, tail = match.groups()
                compact = re.sub(r"\.\s+", ".", sec)
                return f"{indent}{compact} {tail}"

            text, n_sp = _SPACED_SECTION_RE.subn(_compact_section, text)
            text, n_in = _INLINE_CLAUSE_COMMA_RE.subn(r"\1\2.\3\4", text)
            counts["section_numbers"] += n_sp + n_in

        if profile.normalize_units:
            text, n_u1 = _UNIT_UM_RE.subn(r"\1 μm", text)
            text, n_u2 = _UNIT_CELSIUS_RE.subn(r"\1 ℃", text)
            counts["units"] = n_u1 + n_u2

        doc.text = text
        return {"edits": sum(counts.values()), **counts}


class NoiseFilterStage(CleaningStage):
    """阶段 5：剥离目录点线行、孤立页码行、孤立噪点标点行与跨页重复页眉/页脚。"""

    name = "noise_filter"

    def enabled(self, profile: CleaningProfile) -> bool:
        return any(
            (
                profile.strip_toc_lines,
                profile.strip_page_numbers,
                profile.strip_lone_punctuation,
                profile.strip_repeated_headers,
            )
        )

    def process(self, doc: CleaningDocument, profile: CleaningProfile) -> Dict[str, Any]:
        if not doc.text:
            return {"edits": 0}
        lines = doc.text.splitlines()
        counts = {"toc_lines": 0, "page_numbers": 0, "lone_punct": 0, "repeated_headers": 0}

        # 统计跨页高频重复短行（排除章节标题、表格行、注释行与参数短语）
        repeated_candidates: set[str] = set()
        if profile.strip_repeated_headers and len(lines) >= 20:
            freq = Counter(
                line.strip()
                for line in lines
                if 4 <= len(line.strip()) <= 80
                and "|" not in line
                and not _SECTION_START_RE.match(line)
                and not line.strip().startswith(("注", "表", "图", "a)", "b)", "c)"))
            )
            for candidate, cnt in freq.items():
                if cnt >= max(3, int(profile.header_repeat_min)):
                    repeated_candidates.add(candidate)

        seen_headers: set[str] = set()
        out: List[str] = []
        for line in lines:
            stripped = line.strip()
            if not stripped:
                out.append("")
                continue
            if profile.strip_toc_lines and _TOC_DOT_LEADER_RE.match(stripped):
                counts["toc_lines"] += 1
                continue
            if profile.strip_page_numbers and _PAGE_NUMBER_LINE_RE.match(stripped):
                counts["page_numbers"] += 1
                continue
            if (
                profile.strip_lone_punctuation
                and _LONE_PUNCT_LINE_RE.match(stripped)
                and not _MD_TABLE_SEP_RE.match(stripped)
            ):
                counts["lone_punct"] += 1
                continue
            if stripped in repeated_candidates:
                # 首次出现保留（常为文档首页标题/标准号），后续重复页眉页脚全部剥离
                if stripped in seen_headers:
                    counts["repeated_headers"] += 1
                    continue
                seen_headers.add(stripped)
            out.append(line)

        doc.text = "\n".join(out)
        return {"edits": sum(counts.values()), **counts}


class TableAndLayoutStage(CleaningStage):
    """阶段 6：对齐文本表转标准 Markdown 表格 + 英文跨行断词连字符修复。"""

    name = "table_and_layout"

    def enabled(self, profile: CleaningProfile) -> bool:
        return profile.convert_aligned_tables or profile.repair_hyphenation

    def process(self, doc: CleaningDocument, profile: CleaningProfile) -> Dict[str, Any]:
        if not doc.text:
            return {"edits": 0}
        text = doc.text
        edits = 0
        tables_converted = 0

        if profile.repair_hyphenation:
            text, n_hyph = _EN_HYPHEN_BREAK_RE.subn(r"\1\2", text)
            edits += n_hyph

        if profile.convert_aligned_tables:
            from pcb_rag.multimodal import text_tables_to_markdown

            converted = text_tables_to_markdown(text)
            if converted and converted != text:
                tables_converted = converted.count("\n| ---") - text.count("\n| ---")
                edits += max(1, tables_converted)
                text = converted
                doc.metadata["has_markdown_table"] = True

        doc.text = text
        return {"edits": edits, "tables_converted": max(0, tables_converted)}


class WhitespacePolishStage(CleaningStage):
    """阶段 7：空白规整（保留 Markdown 表格行结构与合理段落空行）。"""

    name = "whitespace_polish"

    def process(self, doc: CleaningDocument, profile: CleaningProfile) -> Dict[str, Any]:
        if not doc.text:
            return {"edits": 0}
        before = doc.text
        polished_lines: List[str] = []
        for raw_line in before.splitlines():
            if "|" in raw_line and raw_line.strip().startswith("|"):
                # 保留 Markdown 表格结构，仅去行尾空白
                polished_lines.append(raw_line.rstrip())
            elif profile.preserve_table_spacing and not profile.convert_aligned_tables:
                polished_lines.append(raw_line.rstrip())
            else:
                collapsed = re.sub(r"[ \t\f\v]+", " ", raw_line).strip()
                polished_lines.append(collapsed)
        text = "\n".join(polished_lines)
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
        doc.text = text
        return {"edits": 1 if text != before else 0}


class PrivacyScrubStage(CleaningStage):
    """阶段 8（可选）：企业语料脱敏，屏蔽邮箱、手机号与疑似 API 密钥。"""

    name = "privacy_scrub"

    def enabled(self, profile: CleaningProfile) -> bool:
        return profile.scrub_pii

    def process(self, doc: CleaningDocument, profile: CleaningProfile) -> Dict[str, Any]:
        if not doc.text:
            return {"edits": 0}
        text = doc.text
        text, n_sec = _SECRET_TOKEN_RE.subn("[REDACTED_SECRET]", text)
        text, n_mail = _EMAIL_RE.subn("[REDACTED_EMAIL]", text)
        text, n_phone = _CN_PHONE_RE.subn("[REDACTED_PHONE]", text)
        total = n_sec + n_mail + n_phone
        if total:
            doc.add_flag("pii_scrubbed")
        doc.text = text
        return {"edits": total, "secrets": n_sec, "emails": n_mail, "phones": n_phone}


class CustomRegexStage(CleaningStage):
    """外置可配置正则替换阶段（从 JSON 文件或规则列表加载，便于业务方无代码扩展）。

    规则 JSON 格式::

        [
          {"name": "fix_typo_1", "pattern": "聚醋薄膜", "replacement": "聚酯薄膜"},
          {"name": "strip_watermark", "pattern": "内部资料严禁外传", "replacement": "", "flags": "I"}
        ]
    """

    name = "custom_regex"

    def __init__(self, rules: Sequence[Dict[str, Any]] = ()) -> None:
        self._explicit_rules: List[Dict[str, Any]] = list(rules)
        self._cached_file: Tuple[str, List[Dict[str, Any]]] = ("", [])

    def _load_rules(self, profile: CleaningProfile) -> List[Dict[str, Any]]:
        rules = list(self._explicit_rules)
        path_str = (profile.custom_rules_file or "").strip()
        if path_str:
            if self._cached_file[0] != path_str:
                target = Path(path_str)
                loaded = json.loads(target.read_text(encoding="utf-8")) if target.is_file() else []
                self._cached_file = (path_str, loaded if isinstance(loaded, list) else [])
            rules.extend(self._cached_file[1])
        return rules

    def enabled(self, profile: CleaningProfile) -> bool:
        return bool(self._explicit_rules or (profile.custom_rules_file or "").strip())

    def process(self, doc: CleaningDocument, profile: CleaningProfile) -> Dict[str, Any]:
        if not doc.text:
            return {"edits": 0}
        text = doc.text
        hits: Dict[str, int] = {}
        total = 0
        for idx, rule in enumerate(self._load_rules(profile)):
            pattern = str(rule.get("pattern") or "")
            if not pattern:
                continue
            replacement = str(rule.get("replacement") or "")
            flag_str = str(rule.get("flags") or "").upper()
            flags = 0
            if "I" in flag_str:
                flags |= re.IGNORECASE
            if "M" in flag_str:
                flags |= re.MULTILINE
            if "S" in flag_str:
                flags |= re.DOTALL
            text, cnt = re.subn(pattern, replacement, text, flags=flags)
            if cnt:
                rule_name = str(rule.get("name") or f"rule_{idx}")
                hits[rule_name] = cnt
                total += cnt
        doc.text = text
        return {"edits": total, "rule_hits": hits}


def default_stages(custom_rules: Sequence[Dict[str, Any]] = ()) -> List[CleaningStage]:
    """返回标准顺序的默认清理阶段列表。"""
    return [
        EncodingRepairStage(),
        UnicodeNormalizeStage(),
        OcrGarbageStage(),
        PcbStandardRepairStage(),
        NoiseFilterStage(),
        TableAndLayoutStage(),
        WhitespacePolishStage(),
        PrivacyScrubStage(),
        CustomRegexStage(custom_rules),
    ]
