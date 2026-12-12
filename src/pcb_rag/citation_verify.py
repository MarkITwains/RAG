"""句级引用支撑校验与 CiteFix 式引用纠偏（零重型依赖纯逻辑模块）。

参考 CiteFix (2025) 与 VERICITE (2026) 的分层核验思路，把"编号合法（[1] 存在）"
与"证据真正支撑该陈述"明确区分开：

- **L1 确定性工程核验**（毫秒级，零 LLM 成本）：
  结合 ``pcb_rag.pcb_facts`` 抽取声明与证据中的标准号、版本、数值、比较符与单位，
  精准识别数值篡改、比较符反转、标准版本错配（判定 ``contradicted``），并对一致的
  工程事实与领域词项重合判定 ``supported``；若某句引错了编号但其他证据块能明确支撑，
  给出 CiteFix 风格的 ``suggested_citation_id`` 纠偏建议。
- **L2 可选 NLI / LLM 复核**（仅在传入 ``llm`` 且 L1 无法判定重述句时触发）：
  通过 ``model_complete`` 做单句蕴含判断，避免对明显命中或明显矛盾浪费调用。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Sequence

from pcb_rag.pcb_facts import COMPARATORS, STANDARD, VALUE

_CITATION_GROUP_RE = re.compile(r"\[(\d+(?:\s*[,，、]\s*\d+)*)\]")
_STANDARD_PARTS_RE = re.compile(
    r"(?<![A-Za-z0-9])(GB\s*/?\s*T?|SJ\s*/?\s*T?|IPC|ISO|IEC|MIL|UL|ASTM)"
    r"\s*[-–—]?\s*(\d+(?:\.\d+)?)([A-Za-z](?![A-Za-z]))?(?:\s*[-–—:]\s*(\d{4}))?",
    re.IGNORECASE,
)
_RANGE_SPLIT_RE = re.compile(r"\s*[~～—–至-]\s*")
_STOPWORDS = frozenset(
    {
        "根据",
        "依据",
        "参考",
        "文档",
        "资料",
        "规定",
        "要求",
        "说明",
        "表示",
        "应该",
        "应当",
        "可以",
        "需要",
        "进行",
        "采用",
        "以及",
        "或者",
        "其中",
        "如下",
        "一般",
        "通常",
        "主要",
        "用于",
        "具有",
        "关于",
        "对于",
        "的是",
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "are",
        "was",
        "shall",
        "should",
    }
)
_OPPOSITE_COMPARATORS = frozenset(
    {
        (">=", "<="),
        ("<=", ">="),
        (">", "<"),
        ("<", ">"),
        (">=", "<"),
        ("<", ">="),
        ("<=", ">"),
        (">", "<="),
    }
)

_LLM_VERIFY_PROMPT = """你是严格的 PCB 工程引文核验员。请判断“参考证据”是否能够逻辑支撑“待核验陈述”。

待核验陈述：
{claim}

参考证据：
{evidence}

规则：
- 若证据明确支持陈述的核心结论与数值/条件，verdict 为 "supported"
- 若证据中的数值、标准版本、方向或结论与陈述矛盾，verdict 为 "contradicted"
- 若证据未提及或不足以判定，verdict 为 "unverified"

只输出 JSON：{{"verdict": "supported|contradicted|unverified", "reason": "简短原因"}}"""

_LLM_REWRITE_CONTRADICTIONS_PROMPT = """你是严谨的 PCB 工程技术审核员。下面这份回答中有若干句子的数值、比较符（≥/≤）或标准版本与所引用的原文证据存在明确矛盾。

请只修正存在矛盾的部分，使每条陈述与对应编号的原文证据完全一致，不要臆造未出现在证据中的数字或条款，并保留正确的 [n] 角标与其余未出错段落。

原始回答：
{answer}

检测到的矛盾项：
{contradictions}

相关原文证据：
{evidences}

请直接输出修正后的完整回答（不要输出解释或额外前后缀）："""


@dataclass(frozen=True)
class CitedClaim:
    sentence: str
    clean_text: str
    citation_ids: tuple[int, ...]


def _normalize_unit(unit: str) -> str:
    low = (unit or "").strip().lower()
    if low in {"μm", "µm", "um"}:
        return "um"
    if low in {"℃", "°c"}:
        return "c"
    if low in {"ω", "ohm"}:
        return "ohm"
    return low


def _parse_numeric_tuple(raw: str) -> tuple[float, ...] | None:
    parts = [p.strip() for p in _RANGE_SPLIT_RE.split((raw or "").strip()) if p.strip()]
    if not parts:
        return None
    nums: list[float] = []
    for part in parts:
        try:
            nums.append(float(part))
        except ValueError:
            return None
    return tuple(nums)


def _numbers_close(a: tuple[float, ...], b: tuple[float, ...], rel_tol: float = 1e-4) -> bool:
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if abs(x - y) > max(1e-9, rel_tol * max(abs(x), abs(y))):
            return False
    return True


def _extract_numeric_facts(text: str) -> list[dict[str, Any]]:
    facts: list[dict[str, Any]] = []
    for match in VALUE.finditer(text or ""):
        nums = _parse_numeric_tuple(match.group("value"))
        if nums is None:
            continue
        raw_comp = (match.group("comparator") or "").strip()
        comp = COMPARATORS.get(raw_comp, raw_comp)
        facts.append(
            {
                "comparator": comp,
                "values": nums,
                "raw_value": match.group("value").strip(),
                "unit": _normalize_unit(match.group("unit")),
                "raw_unit": match.group("unit").strip(),
            }
        )
    return facts


def _extract_standard_facts(text: str) -> list[dict[str, str]]:
    found: list[dict[str, str]] = []
    seen: set[tuple[str, str, str]] = set()
    for match in _STANDARD_PARTS_RE.finditer(text or ""):
        family = re.sub(r"[\s/]+", "", match.group(1)).lower()
        number = match.group(2).strip()
        edition = ((match.group(3) or "") or (match.group(4) or "")).lower()
        key = (family, number, edition)
        if key not in seen:
            seen.add(key)
            found.append({"family": family, "number": number, "edition": edition, "raw": match.group(0).strip()})
    return found


def _extract_substantive_terms(text: str) -> set[str]:
    cleaned = _CITATION_GROUP_RE.sub(" ", text or "")
    cleaned = cleaned.translate(str.maketrans({"μ": "u", "µ": "u"}))
    terms: set[str] = set()
    for token in re.findall(r"[A-Za-z0-9_+\-./]+", cleaned):
        low = token.lower().strip(".,;:")
        if len(low) >= 2 and low not in _STOPWORDS and not re.fullmatch(r"\d+(?:\.\d+)?", low):
            terms.add(low)
    for chunk in re.findall(r"[\u4e00-\u9fff]+", cleaned):
        if len(chunk) < 2:
            continue
        for i in range(len(chunk) - 1):
            gram = chunk[i : i + 2]
            if gram not in _STOPWORDS:
                terms.add(gram)
    return terms


def _split_sentences(text: str) -> list[str]:
    if not text:
        return []
    out: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        # 按中文句末标点或英文句号后接空白/引用分句，避免误切 0.05 或 GB/T 4588.4
        parts = re.split(r"(?<=[。！？；;!?])(?:\s*)|(?<=\.)(?=\s+(?:[A-Z\u4e00-\u9fff]|\[))", line)
        for part in parts:
            stripped = part.strip()
            if stripped:
                out.append(stripped)
    return out


def extract_cited_claims(answer: str) -> list[CitedClaim]:
    """从答案中抽取所有带 ``[n]`` 角标的句级声明。"""
    claims: list[CitedClaim] = []
    for sentence in _split_sentences(answer or ""):
        ids: list[int] = []
        for match in _CITATION_GROUP_RE.finditer(sentence):
            for num in re.findall(r"\d+", match.group(1)):
                cid = int(num)
                if cid not in ids:
                    ids.append(cid)
        if not ids:
            continue
        clean = _CITATION_GROUP_RE.sub("", sentence)
        clean = re.sub(r"^[\-\*•\d\.\)\s]+", "", clean).strip(" 。，,;；:：")
        claims.append(CitedClaim(sentence=sentence, clean_text=clean, citation_ids=tuple(ids)))
    return claims


def _llm_verify_single(claim: str, evidence_text: str, llm: Any) -> dict[str, Any] | None:
    try:
        from pcb_rag.usage import model_complete

        prompt = _LLM_VERIFY_PROMPT.format(claim=claim[:800], evidence=evidence_text[:2500])
        response = model_complete(llm, prompt)
        raw = response.text if hasattr(response, "text") else str(response)
        raw = re.sub(r"<think>.*?</think>", "", raw or "", flags=re.DOTALL)
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if not match:
            return None
        data = json.loads(match.group(0))
        verdict = str(data.get("verdict", "")).strip().lower()
        if verdict in {"supported", "contradicted", "unverified"}:
            return {
                "support_status": verdict,
                "confidence": "medium" if verdict != "unverified" else "unverified",
                "reason": str(data.get("reason") or "llm_nli_verified")[:120],
                "method": "llm_nli",
            }
    except Exception:
        return None
    return None


def verify_claim_against_evidence(
    claim_text: str,
    evidence_text: str,
    *,
    evidence_meta: dict[str, Any] | None = None,
    llm: Any = None,
) -> dict[str, Any]:
    """对单条声明与单条证据执行 L1 确定性工程核验（可选 L2 LLM 复核）。"""
    clean_claim = (claim_text or "").strip()
    meta = evidence_meta or {}
    # 证据上下文同时包含原文与来源路径/章节标题（标准号常出现在文件名/标题里）
    full_evidence = "\n".join(
        part
        for part in (
            str(meta.get("source_path") or ""),
            str(meta.get("section") or ""),
            str(evidence_text or ""),
        )
        if part
    )
    if not clean_claim or not evidence_text:
        return {
            "support_status": "unverified",
            "confidence": "unverified",
            "reason": "empty_claim_or_evidence",
            "overlap": 0.0,
            "method": "deterministic",
        }

    claim_terms = _extract_substantive_terms(clean_claim)
    ev_terms = _extract_substantive_terms(full_evidence)
    matched_terms = claim_terms & ev_terms
    overlap = (len(matched_terms) / len(claim_terms)) if claim_terms else 0.0

    # 1) 标准号与版本核验
    claim_stds = _extract_standard_facts(clean_claim)
    ev_stds = _extract_standard_facts(full_evidence)
    ev_std_by_base: dict[tuple[str, str], set[str]] = {}
    for st in ev_stds:
        ev_std_by_base.setdefault((st["family"], st["number"]), set()).add(st["edition"])

    std_matched = 0
    std_missing = 0
    for st in claim_stds:
        base = (st["family"], st["number"])
        ev_editions = ev_std_by_base.get(base)
        if ev_editions is None:
            # 允许仅凭标准数字匹配（如 GB/T 4677 vs GBT4677）
            number_editions = {e for (_fam, num), eds in ev_std_by_base.items() if num == st["number"] for e in eds}
            if not number_editions:
                std_missing += 1
                continue
            ev_editions = number_editions
        if st["edition"]:
            non_empty_ev = {e for e in ev_editions if e}
            if st["edition"] in ev_editions:
                std_matched += 1
            elif non_empty_ev:
                return {
                    "support_status": "contradicted",
                    "confidence": "high",
                    "reason": f"standard_edition_mismatch:{st['raw']}",
                    "overlap": round(overlap, 4),
                    "method": "deterministic",
                }
            else:
                std_missing += 1
        else:
            std_matched += 1

    # 2) 数值 + 单位 + 比较符核验
    claim_nums = _extract_numeric_facts(clean_claim)
    ev_nums = _extract_numeric_facts(evidence_text)
    num_matched = 0
    num_missing = 0
    for nf in claim_nums:
        same_unit = [ef for ef in ev_nums if ef["unit"] == nf["unit"]]
        same_value = [ef for ef in same_unit if _numbers_close(nf["values"], ef["values"])]
        if same_value:
            # 若声明带明确方向比较符（>= / <=），而证据中同值事实全部方向相反，则判矛盾
            if nf["comparator"] in {">=", "<=", ">", "<"}:
                ev_comps = {ef["comparator"] for ef in same_value if ef["comparator"]}
                if ev_comps and all((nf["comparator"], ec) in _OPPOSITE_COMPARATORS for ec in ev_comps):
                    return {
                        "support_status": "contradicted",
                        "confidence": "high",
                        "reason": f"comparator_mismatch:{nf['raw_value']}{nf['raw_unit']}",
                        "overlap": round(overlap, 4),
                        "method": "deterministic",
                    }
            num_matched += 1
        elif same_unit:
            return {
                "support_status": "contradicted",
                "confidence": "high",
                "reason": f"numeric_value_mismatch:{nf['raw_value']}{nf['raw_unit']}",
                "overlap": round(overlap, 4),
                "method": "deterministic",
            }
        else:
            num_missing += 1

    # 3) 综合支撑判定
    has_structured_facts = bool(claim_nums or claim_stds)
    if has_structured_facts:
        if num_missing == 0 and std_missing == 0 and (num_matched + std_matched) > 0:
            if not claim_terms or overlap >= 0.18 or len(matched_terms) >= 1:
                return {
                    "support_status": "supported",
                    "confidence": "high",
                    "reason": "facts_matched",
                    "overlap": round(overlap, 4),
                    "method": "deterministic",
                }
        verdict = {
            "support_status": "unverified",
            "confidence": "low" if (num_matched or std_matched) else "unverified",
            "reason": "facts_missing_in_evidence",
            "overlap": round(overlap, 4),
            "method": "deterministic",
        }
    else:
        # 纯描述性陈述：要求足够的实质词项重合，防止"要求[1]。"这类短语被误判为 supported
        if len(claim_terms) >= 2 and (
            (overlap >= 0.45 and len(matched_terms) >= 2) or (len(matched_terms) >= 4 and overlap >= 0.30)
        ):
            return {
                "support_status": "supported",
                "confidence": "medium",
                "reason": "lexical_entailment",
                "overlap": round(overlap, 4),
                "method": "deterministic",
            }
        verdict = {
            "support_status": "unverified",
            "confidence": "unverified",
            "reason": "insufficient_overlap",
            "overlap": round(overlap, 4),
            "method": "deterministic",
        }

    # 4) 可选 L2：针对无法通过词面判定的重述句调用 LLM 做 NLI 复核
    if llm is not None and len(clean_claim) >= 6:
        llm_res = _llm_verify_single(clean_claim, evidence_text, llm)
        if llm_res is not None:
            llm_res["overlap"] = round(overlap, 4)
            return llm_res

    return verdict


def _find_repair_candidate(
    claim_text: str,
    original_id: int,
    by_index: dict[int, dict[str, Any]],
) -> int | None:
    """CiteFix 思路：当声明未获原编号证据支撑时，在同批证据中寻找能明确支撑它的编号。"""
    best_id: int | None = None
    best_rank = (-1, -1.0)
    for idx, entry in by_index.items():
        if idx == original_id:
            continue
        check = verify_claim_against_evidence(
            claim_text,
            str(entry.get("text") or ""),
            evidence_meta=entry,
            llm=None,
        )
        if check["support_status"] != "supported":
            continue
        conf_rank = 2 if check["confidence"] == "high" else 1
        rank = (conf_rank, float(check.get("overlap", 0.0)))
        if rank > best_rank:
            best_rank = rank
            best_id = idx
    return best_id


def verify_answer_citations(
    answer: str,
    entries: Sequence[dict[str, Any]],
    *,
    llm: Any = None,
) -> dict[str, Any]:
    """对答案中的所有句级引用执行支撑核验并生成汇总与 CiteFix 纠偏建议。"""
    by_index = {int(entry["index"]): entry for entry in entries if "index" in entry}
    claims = extract_cited_claims(answer)
    claim_reports: list[dict[str, Any]] = []
    by_citation: dict[int, list[dict[str, Any]]] = {}

    for claim in claims:
        for cid in claim.citation_ids:
            entry = by_index.get(cid)
            if entry is None:
                continue
            check = verify_claim_against_evidence(
                claim.clean_text,
                str(entry.get("text") or ""),
                evidence_meta=entry,
                llm=llm,
            )
            suggested = None
            if check["support_status"] != "supported":
                suggested = _find_repair_candidate(claim.clean_text, cid, by_index)
            record = {
                "sentence": claim.sentence,
                "claim": claim.clean_text,
                "citation_id": cid,
                "support_status": check["support_status"],
                "confidence": check["confidence"],
                "reason": check["reason"],
                "overlap": check["overlap"],
                "method": check["method"],
                "suggested_citation_id": suggested,
            }
            claim_reports.append(record)
            by_citation.setdefault(cid, []).append(record)

    citation_status: dict[int, dict[str, Any]] = {}
    for cid, checks in by_citation.items():
        statuses = {c["support_status"] for c in checks}
        if "contradicted" in statuses:
            agg_status = "contradicted"
            agg_conf = "high"
        elif "supported" in statuses:
            agg_status = "supported"
            agg_conf = "high" if any(c["confidence"] == "high" for c in checks if c["support_status"] == "supported") else "medium"
        else:
            agg_status = "unverified"
            agg_conf = "unverified"
        suggestions = sorted({c["suggested_citation_id"] for c in checks if c["suggested_citation_id"] is not None})
        citation_status[cid] = {
            "support_status": agg_status,
            "confidence": agg_conf,
            "claim_checks": checks,
            "suggested_citation_ids": suggestions,
        }

    total = len(claim_reports)
    supported = sum(1 for c in claim_reports if c["support_status"] == "supported")
    contradicted = sum(1 for c in claim_reports if c["support_status"] == "contradicted")
    unverified = total - supported - contradicted
    repairs = [
        {
            "claim": c["claim"],
            "from_citation_id": c["citation_id"],
            "to_citation_id": c["suggested_citation_id"],
            "reason": c["reason"],
        }
        for c in claim_reports
        if c["suggested_citation_id"] is not None
    ]
    return {
        "claims": claim_reports,
        "by_citation": citation_status,
        "repair_suggestions": repairs,
        "summary": {
            "total_claims": total,
            "supported": supported,
            "contradicted": contradicted,
            "unverified": unverified,
            "support_rate": round(supported / total, 4) if total else 0.0,
        },
    }


def auto_repair_citations(answer: str, entries: Sequence[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
    """根据 CiteFix 纠偏建议，在句级范围内自动修正明显错标的单引用角标。"""
    report = verify_answer_citations(answer, entries, llm=None)
    repaired = answer
    applied: list[dict[str, Any]] = []
    for item in report["claims"]:
        target = item.get("suggested_citation_id")
        if target is None:
            continue
        sentence = item["sentence"]
        old_tag = f"[{item['citation_id']}]"
        new_tag = f"[{target}]"
        if old_tag in sentence and sentence in repaired:
            updated_sentence = sentence.replace(old_tag, new_tag, 1)
            repaired = repaired.replace(sentence, updated_sentence, 1)
            applied.append(
                {
                    "claim": item["claim"],
                    "from_citation_id": item["citation_id"],
                    "to_citation_id": target,
                }
            )
    return repaired, applied


def _rewrite_contradictions_once(
    answer: str,
    contradicted_claims: Sequence[dict[str, Any]],
    by_index: dict[int, dict[str, Any]],
    llm: Any,
) -> str | None:
    """对 L1/L2 检出明确矛盾的回答发起一次定向局部修正。"""
    from pcb_rag.runtime import DeadlineExceeded
    from pcb_rag.usage import UsageBudgetExceeded, model_complete

    contradiction_lines: list[str] = []
    evidence_ids: list[int] = []
    for item in contradicted_claims[:6]:
        cid = int(item["citation_id"])
        if cid not in evidence_ids and cid in by_index:
            evidence_ids.append(cid)
        contradiction_lines.append(
            f"- 句子：{item['sentence']} | 引用 [{cid}] | 矛盾原因：{item['reason']}"
        )
    evidence_lines = [
        f"[{cid}] {str(by_index[cid].get('source_path') or '')} {str(by_index[cid].get('section') or '')}\n"
        f"{str(by_index[cid].get('text') or '')[:1500]}"
        for cid in evidence_ids
    ]
    if not contradiction_lines or not evidence_lines:
        return None
    prompt = _LLM_REWRITE_CONTRADICTIONS_PROMPT.format(
        answer=answer[:4000],
        contradictions="\n".join(contradiction_lines),
        evidences="\n\n".join(evidence_lines),
    )
    try:
        response = model_complete(llm, prompt)
    except (DeadlineExceeded, UsageBudgetExceeded):
        raise
    except Exception:
        return None
    raw = response.text if hasattr(response, "text") else str(response)
    cleaned = re.sub(r"<think>.*?</think>", "", raw or "", flags=re.DOTALL).strip()
    return cleaned or None


def apply_citation_guard(
    answer: str,
    entries: Sequence[dict[str, Any]],
    *,
    llm: Any = None,
    verify_llm: Any = None,
    auto_repair: bool = True,
    rewrite_contradictions: bool = False,
    max_rewrites: int = 1,
) -> dict[str, Any]:
    """统一句级引文核验 + CiteFix 角标自动修正 + 可选矛盾定向重写闭环。

    - ``auto_repair=True``：零 LLM 成本，仅在同批证据中存在唯一明确支撑块时修正错标角标；
    - ``rewrite_contradictions=True``：仅当仍存在 ``contradicted``（数值/比较符/标准版本矛盾）
      且传入 ``llm`` 时，发起至多 ``max_rewrites`` 次定向修正，并且只在矛盾数严格减少时采纳。
    """
    current = answer or ""
    report = verify_answer_citations(current, entries, llm=verify_llm)
    applied_repairs: list[dict[str, Any]] = []

    if auto_repair and report["repair_suggestions"]:
        repaired, applied_repairs = auto_repair_citations(current, entries)
        if applied_repairs and repaired != current:
            current = repaired
            report = verify_answer_citations(current, entries, llm=verify_llm)

    rewritten = False
    rewrite_rejected = False
    by_index = {int(entry["index"]): entry for entry in entries if "index" in entry}
    attempts = max(0, int(max_rewrites))
    for _ in range(attempts):
        if not rewrite_contradictions or llm is None:
            break
        contradicted = [c for c in report["claims"] if c["support_status"] == "contradicted"]
        if not contradicted:
            break
        candidate = _rewrite_contradictions_once(current, contradicted, by_index, llm)
        if not candidate or candidate == current:
            break
        if auto_repair:
            candidate, extra_repairs = auto_repair_citations(candidate, entries)
            if extra_repairs:
                applied_repairs.extend(extra_repairs)
        new_report = verify_answer_citations(candidate, entries, llm=verify_llm)
        if new_report["summary"]["contradicted"] < report["summary"]["contradicted"]:
            current = candidate
            report = new_report
            rewritten = True
        else:
            rewrite_rejected = True
            break

    return {
        "answer": current,
        "repaired_citations": applied_repairs,
        "contradiction_rewritten": rewritten,
        "rewrite_rejected": rewrite_rejected,
        "report": report,
    }


# 保持导出显式可读，便于静态分析与测试引用
__all__ = [
    "CitedClaim",
    "STANDARD",
    "apply_citation_guard",
    "auto_repair_citations",
    "extract_cited_claims",
    "verify_answer_citations",
    "verify_claim_against_evidence",
]
