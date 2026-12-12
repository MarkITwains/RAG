"""输入数据清理框架（``pcb_rag.cleaning``）单元测试与契约回归测试。"""

from __future__ import annotations

import hashlib
import json

import pytest
from fastapi.testclient import TestClient

from pcb_rag import api_server as api
from pcb_rag import security
from pcb_rag.cleaning import (
    CleaningDocument,
    CleaningProfile,
    CleaningStage,
    build_default_pipeline,
    clean_directory,
    clean_text,
)
from pcb_rag.cleaning.runner import main as cleaning_cli_main


class TestPcbDomainCleaningStages:
    def test_repairs_real_pcb_ocr_standards_decimals_sections_and_units(self):
        # 复现真实 PCB 国标语料中的典型 OCR 缺陷（源自 GBT4725-2022 与 Altium 教程）
        raw = (
            "\ufeff1. 3. 1\u3000计算机系统推荐配置\n"
            "　　本文件适用于厚度为0 · 05 mm、6 · 4 mm的单面或双面覆铜板。\n"
            "处理器频率 2. 66 GHz，镀金层厚度应不小于 0.05 um，耐热温度 260 °C。\n"
            "应符合 GB/T 4721一2021 中6，2的规定及 GB/ T 18373 的要求。\n"
            "6，1铜箔\n"
            "6 · 2 E玻纤布\n"
            "imped-\nance control for high speed PCB\n"
        )
        res = clean_text(raw, profile="pcb_standard")
        out = res.document.text

        assert "1.3.1 计算机系统推荐配置" in out
        assert "0.05 mm" in out
        assert "6.4 mm" in out
        assert "2.66 GHz" in out
        assert "0.05 μm" in out
        assert "260 ℃" in out
        assert "GB/T 4721-2021" in out
        assert "中6.2的规定" in out
        assert "GB/T 18373" in out
        assert "6.1 铜箔" in out
        assert "6.2 E玻纤布" in out
        assert "impedance control" in out
        assert "\ufeff" not in out and "\u3000" not in out

        # 强幂等性：对清洗后的文本再跑一遍管线，内容完全不变
        res2 = clean_text(out, profile="pcb_standard")
        assert res2.document.text == out

    def test_strips_toc_page_numbers_lone_punct_and_repeated_headers_while_keeping_tables(self):
        header = "GB/T 4677-2002 印制板测试方法"
        body_lines = [header, "1 范围", "目录项 3.6 孔壁铜厚 ............ 18", "- 12 -", "第 3 页", "."]
        # 构造跨页重复页眉 >= 4 次
        for idx in range(1, 6):
            body_lines.extend([header, f"第 {idx} 段正文内容：外层铜厚应不小于 35 μm，确保导体载流能力。"])
        # 对齐文本表应保留并转为标准 Markdown 表格
        body_lines.extend(
            [
                "",
                "项目        要求        试验方法",
                "镀层厚度    ≥0.8 μm     GB/T 4677",
                "附着力      无脱落      IPC-TM-650",
            ]
        )
        raw = "\n".join(body_lines)
        res = clean_text(raw, profile="pcb_standard")
        out = res.document.text

        assert "............ 18" not in out
        assert "- 12 -" not in out
        assert "第 3 页" not in out
        # 首次标题保留 1 次，其余 5 次重复页眉被剥离
        assert out.count(header) == 1
        assert "| 项目 | 要求 | 试验方法 |" in out
        assert "| 镀层厚度 | ≥0.8 μm | GB/T 4677 |" in out
        # 确保合法 ASCII 大写 I/J 与希腊工程符号（μ、Ω、ε、δ）不会被误杀
        assert "| 附着力 | 无脱落 | IPC-TM-650 |" in out
        assert "35 μm" in out

    def test_preserves_pcb_greek_symbols_and_ascii_standard_codes(self):
        raw = (
            "差分阻抗 Z0 = 100 Ω ± 10%，介电常数 εr ≤ 4.2，损耗角正切 tan δ ≤ 0.02，"
            "线宽公差 Δw = ±15 μm，遵循 IPC-2221 与 JEDEC J-STD-020 标准。\n"
            "清理古体乱码字符 ͶĄ 后仍完整保留所有 I/J 缩写与工程符号。"
        )
        res = clean_text(raw, profile="pcb_standard")
        out = res.document.text
        for token in ("100 Ω", "εr", "tan δ", "Δw", "±15 μm", "IPC-2221", "JEDEC J-STD-020"):
            assert token in out
        assert "Ͷ" not in out and "Ą" not in out
        assert res.quality["metrics"]["garbage_ratio"] == 0.0

    def test_encoding_repair_and_mojibake_recovery(self):
        original = "中华人民共和国国家标准印制电路板孔壁铜厚与阻抗控制技术要求规范正文内容。" * 3
        gbk_doc = CleaningDocument(source_path="gbk.txt", raw_bytes=original.encode("gbk"))
        pipe = build_default_pipeline("pcb_standard")
        res = pipe.clean_document(gbk_doc)
        assert "印制电路板" in res.document.text
        assert res.document.encoding in {"gbk", "gb18030", "gb2312"}

        mojibake_text = original.encode("utf-8").decode("latin-1")
        res_m = pipe.clean_text(mojibake_text)
        assert "印制电路板" in res_m.document.text
        assert "mojibake_repaired" in res_m.document.flags

    def test_strict_profile_scrubs_pii_and_custom_rules_and_plugin_stages_work(self, tmp_path):
        rules_file = tmp_path / "rules.json"
        rules_file.write_text(
            json.dumps(
                [{"name": "fix_film_typo", "pattern": "聚醋薄膜", "replacement": "聚酯薄膜"}], ensure_ascii=False
            ),
            encoding="utf-8",
        )

        class _WatermarkStage(CleaningStage):
            name = "strip_watermark"

            def process(self, doc, profile):
                before = doc.text
                doc.text = doc.text.replace("[机密水印]", "")
                return {"edits": 1 if doc.text != before else 0}

        profile = CleaningProfile.preset("strict", custom_rules_file=str(rules_file))
        pipe = build_default_pipeline(profile)
        pipe.insert_before("whitespace_polish", _WatermarkStage())
        assert "strip_watermark" in pipe.stage_names

        raw = (
            "[机密水印] 本规范适用于聚醋薄膜覆铜板，联系人 engineer@example.com，"
            "电话 13812345678，临时密钥 sk-1234567890abcdefghij1234。"
            "所有性能参数必须满足 GB/T 13556-2017 第 4 章关于耐热性与剥离强度的详细工程要求。" * 3
        )
        res = pipe.clean_text(raw, profile=profile)
        out = res.document.text
        assert "[机密水印]" not in out
        assert "聚酯薄膜" in out
        assert "engineer@example.com" not in out and "[REDACTED_EMAIL]" in out
        assert "13812345678" not in out and "[REDACTED_PHONE]" in out
        assert "sk-1234567890" not in out and "[REDACTED_SECRET]" in out
        assert "pii_scrubbed" in res.document.flags


class TestCorpusDeduplicationQualityGateAndCLI:
    def test_directory_cleaning_quarantines_duplicates_and_low_quality_without_touching_source(self, tmp_path):
        in_dir = tmp_path / "raw"
        out_dir = tmp_path / "clean"
        quar_dir = tmp_path / "quarantine"
        report_file = tmp_path / "report.json"
        in_dir.mkdir()

        good_body = (
            "1 范围\n本规范规定高密度互连印制板的设计与测试要求。\n"
            "2 要求\n外层最小铜厚应不小于 35 μm，孔壁铜厚不小于 25 μm，依据 GB/T 4588.4-2017 执行检验。\n"
            "3 试验方法\n按 GB/T 4677-2002 进行金相切片与热冲击试验，记录三点均值与局部最小值。\n"
        )
        (in_dir / "a_ipc.txt").write_text(good_body, encoding="utf-8")
        # 副本文件名不同但内容高度一致（20-gram Jaccard >> 0.50）
        (in_dir / "b_ipc_copy1.txt").write_text(good_body + "\n补充一行不影响重复判定。", encoding="utf-8")
        # 过短残缺文档
        (in_dir / "c_broken.txt").write_text("表 1", encoding="utf-8")
        # 杂散非文本文件
        (in_dir / "notes.bin").write_bytes(b"\x00\x01")

        # 1) dry-run 不创建输出文件
        preview = clean_directory(in_dir, output_dir=out_dir, quarantine_dir=quar_dir, dry_run=True)
        assert preview["totals"]["accepted"] + preview["totals"]["warned"] == 1
        assert preview["totals"]["quarantined"] == 2
        assert preview["totals"]["stray_files"] == 1
        assert not out_dir.exists()

        # 2) 执行写出：合格进 output_dir，重复与残缺进 quarantine_dir，源文件不动
        done = clean_directory(
            in_dir,
            output_dir=out_dir,
            quarantine_dir=quar_dir,
            report_path=report_file,
            dry_run=False,
        )
        assert done["totals"]["quarantined"] == 2
        assert (out_dir / "a_ipc.txt").is_file()
        assert not (out_dir / "b_ipc_copy1.txt").exists()
        assert (quar_dir / "b_ipc_copy1.txt").is_file()
        assert (quar_dir / "c_broken.txt").is_file()
        assert (quar_dir / "quarantine_manifest.json").is_file()
        assert report_file.is_file()

        by_name = {row["source_path"]: row for row in done["files"]}
        assert by_name["b_ipc_copy1.txt"]["decision"] == "quarantine"
        assert by_name["b_ipc_copy1.txt"]["duplicate_of"] == "a_ipc.txt"
        assert by_name["c_broken.txt"]["decision"] == "quarantine"

    def test_cli_blocks_accidental_in_place_overwrite_and_supports_execute(self, tmp_path, capsys):
        in_dir = tmp_path / "in"
        out_dir = tmp_path / "out"
        in_dir.mkdir()
        (in_dir / "doc.txt").write_text(
            "1 范围\nGB/T 4721一2021 规定覆铜板厚度为 0 · 05 mm，详细指标按第 6 章验收。\n" * 4,
            encoding="utf-8",
        )

        # 未加 --in-place 且 output == input 时必须拒绝
        with pytest.raises(SystemExit) as exc_info:
            cleaning_cli_main(["--input-dir", str(in_dir), "--output-dir", str(in_dir), "--execute"])
        assert exc_info.value.code == 2

        code = cleaning_cli_main(["--input-dir", str(in_dir), "--output-dir", str(out_dir), "--execute"])
        assert code == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["dry_run"] is False
        assert "0.05 mm" in (out_dir / "doc.txt").read_text(encoding="utf-8")


class TestAdminCleaningPreviewAPI:
    def test_admin_cleaning_preview_text_and_auth(self, offline_pipeline, monkeypatch, tmp_path):
        token_file = tmp_path / "principals.json"
        token_file.write_text(
            json.dumps(
                {
                    hashlib.sha256(b"u-tok").hexdigest(): {"tenant_id": "A", "user_id": "u"},
                    hashlib.sha256(b"a-tok").hexdigest(): {"tenant_id": "A", "user_id": "a", "roles": ["admin"]},
                }
            ),
            encoding="utf-8",
        )
        monkeypatch.setenv("AUTH_TOKEN_PRINCIPALS_FILE", str(token_file))
        monkeypatch.setattr(api, "API_TOKEN", "fallback-clean-token-1234")
        monkeypatch.setattr(api, "get_pipeline", lambda: offline_pipeline.pipeline)
        monkeypatch.setattr(security, "ACL_TRUST_HEADERS", False)
        monkeypatch.setattr(security, "ACL_TRUST_HEADERS_ACK", False)

        client = TestClient(api.app)
        assert (
            client.post(
                "/api/admin/cleaning/preview", headers={"Authorization": "Bearer u-tok"}, json={"text": "x"}
            ).status_code
            == 403
        )

        resp = client.post(
            "/api/admin/cleaning/preview",
            headers={"Authorization": "Bearer a-tok"},
            json={
                "profile": "pcb_standard",
                "text": "GB/T 4721一2021 规定厚度为 0 · 05 mm，详见 6，2 要求，所有测试均需按标准大气条件执行。" * 2,
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["mode"] == "text"
        assert "GB/T 4721-2021" in body["cleaned_text"]
        assert "0.05 mm" in body["cleaned_text"]
        assert body["quality"]["score"] > 0.5


class TestIngestCleaningIntegration:
    def test_ingest_opt_in_cleaning_and_quarantine(self, monkeypatch, tmp_path):
        from pcb_rag import ingest

        good = (
            "1 范围\nGB/T 4721一2021 规定覆铜板厚度为 0 · 05 mm，特征阻抗 50 Ω，"
            "介电常数 εr 需按 IPC-TM-650 试验方法验证并记录完整检验报告。\n" * 3
        )
        (tmp_path / "a_good.txt").write_text(good, encoding="utf-8")
        (tmp_path / "b_dup.txt").write_text(good, encoding="utf-8")
        (tmp_path / "c_short.txt").write_text("短文本", encoding="utf-8")

        monkeypatch.setattr(ingest, "AUTO_FIX_ENCODING", False)
        monkeypatch.setenv("DATA_CLEANING_ENABLED", "1")
        monkeypatch.setenv("DATA_CLEANING_QUARANTINE_ON_INGEST", "1")
        monkeypatch.setenv("DATA_CLEANING_PROFILE", "pcb_standard")

        docs = ingest._load_ingest_documents(str(tmp_path))
        assert len(docs) == 1
        assert "GB/T 4721-2021" in docs[0].text
        assert "0.05 mm" in docs[0].text
        assert "50 Ω" in docs[0].text
        assert docs[0].metadata["cleaning_profile"] == "pcb_standard"
        assert docs[0].metadata["cleaning_decision"] in {"accept", "warn"}

        # 验证版本指纹键纳入了 CLEANING_IMPLEMENTATION
        cfg = ingest.artifact_config()
        assert "CLEANING_IMPLEMENTATION" in cfg
