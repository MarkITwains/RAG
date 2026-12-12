"""PCB-RAG 全链路清理与保留策略（Retention / GC）回归测试。"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timedelta

from fastapi.testclient import TestClient

from pcb_rag import api_server as api
from pcb_rag import security
from pcb_rag.cache import SemanticCache, get_cache
from pcb_rag.cleanup import (
    RetentionPolicy,
    cleanup_caches,
    cleanup_jsonl_log,
    cleanup_migrations,
    cleanup_milvus_graph_collections,
    cleanup_milvus_multivector,
    cleanup_milvus_vectors,
    cleanup_rerank_db,
    cleanup_sessions,
    cleanup_snapshots,
    main as cleanup_cli_main,
    run_cleanup,
)
from pcb_rag.rerank_control import RerankControl
from pcb_rag.revisions import RevisionStore
from pcb_rag.sessions import SessionManager


class _FakeMilvusGCClient:
    def __init__(self, rows: dict[str, list[dict]], collections: list[str]):
        self.rows = {k: list(v) for k, v in rows.items()}
        self.collections = list(collections)
        self.dropped: list[str] = []
        self.deleted_ids: dict[str, list[str]] = {}

    def has_collection(self, collection_name: str) -> bool:
        return collection_name in self.rows or collection_name in self.collections

    def list_collections(self) -> list[str]:
        return list(self.collections)

    def drop_collection(self, collection_name: str) -> None:
        self.dropped.append(collection_name)
        if collection_name in self.collections:
            self.collections.remove(collection_name)

    def query(self, *, collection_name: str, filter: str = "", output_fields=None, limit: int = 100, offset: int = 0):
        data = self.rows.get(collection_name, [])
        if 'revision != ""' in filter:
            data = [r for r in data if str(r.get("revision") or "") != ""]
        return data[offset : offset + limit]

    def delete(self, *, collection_name: str, ids: list[str]) -> None:
        id_set = set(ids)
        self.deleted_ids.setdefault(collection_name, []).extend(ids)
        self.rows[collection_name] = [r for r in self.rows.get(collection_name, []) if str(r["id"]) not in id_set]


class TestSnapshotAndMigrationCleanup:
    def test_protects_active_previous_fresh_pending_and_prunes_old_snapshots_and_tmp(self, tmp_path):
        now = 1_750_000_000.0
        state_file = tmp_path / "kb_state_pcb.json"
        snap_root = tmp_path / "kb_state_pcb_snapshots"
        for name, age_hours in [
            ("rev_active", 1),
            ("rev_prev", 2),
            ("rev_pending_fresh", 3),
            ("rev_old_1", 20),
            ("rev_old_2", 40),
        ]:
            d = snap_root / name
            d.mkdir(parents=True)
            f = d / "chunks.jsonl"
            f.write_text('{"id":"x","text":"data"}\n' * 10, encoding="utf-8")
            mtime = now - age_hours * 3600
            os.utime(f, (mtime, mtime))
            os.utime(d, (mtime, mtime))

        # 两个 .tmp 文件：一个超时应删，一个刚写入应保留
        stale_tmp = tmp_path / "orphan.tmp"
        stale_tmp.write_text("stale", encoding="utf-8")
        os.utime(stale_tmp, (now - 7200, now - 7200))
        fresh_tmp = snap_root / "writing.tmp"
        fresh_tmp.write_text("busy", encoding="utf-8")
        os.utime(fresh_tmp, (now - 60, now - 60))

        store = RevisionStore(state_file)
        store.write(
            {
                "version": 1,
                "active": {
                    "revision": "rev_active",
                    "collection": "pcb",
                    "docs": {"d1": {"revision": "doc_r2"}},
                    "artifacts": {"chunks": str(snap_root / "rev_active" / "chunks.jsonl")},
                },
                "previous": {
                    "revision": "rev_prev",
                    "collection": "pcb",
                    "docs": {"d1": {"revision": "doc_r1"}},
                    "artifacts": {"chunks": str(snap_root / "rev_prev" / "chunks.jsonl")},
                },
                "pending": {
                    "revision": "rev_pending_fresh",
                    "collection": "pcb",
                    "started_at": now - 3600,
                    "docs": {"d1": {"revision": "doc_r3"}},
                    "stages": {},
                },
            }
        )

        policy = RetentionPolicy(keep_snapshots=2, keep_previous=True, pending_ttl_hours=24.0, tmp_ttl_hours=1.0)
        preview = cleanup_snapshots(store, policy=policy, dry_run=True, now=now)
        assert preview["dry_run"] is True
        assert {item["revision"] for item in preview["snapshots"]} == {"rev_old_1", "rev_old_2"}
        assert preview["tmp_files"] == [str(stale_tmp)]
        assert (snap_root / "rev_old_1").is_dir() and stale_tmp.is_file()

        executed = cleanup_snapshots(store, policy=policy, dry_run=False, now=now)
        assert executed["deleted"] == 3
        assert executed["reclaimed_bytes"] > 0
        # 受保护目录与新鲜临时文件全部完好
        assert (snap_root / "rev_active").is_dir()
        assert (snap_root / "rev_prev").is_dir()
        assert (snap_root / "rev_pending_fresh").is_dir()
        assert fresh_tmp.is_file()
        # 过期快照与超期临时文件已被清除
        assert not (snap_root / "rev_old_1").exists()
        assert not (snap_root / "rev_old_2").exists()
        assert not stale_tmp.exists()

    def test_clears_stale_pending_only_when_explicitly_requested(self, tmp_path):
        now = 1_750_000_000.0
        store = RevisionStore(tmp_path / "state.json")
        store.write(
            {
                "version": 1,
                "active": {"revision": "r1", "collection": "pcb", "docs": {}, "artifacts": {}},
                "pending": {
                    "revision": "r_stuck",
                    "collection": "pcb",
                    "started_at": now - 48 * 3600,
                    "docs": {},
                    "stages": {},
                },
            }
        )
        # 默认不清空 pending 指针
        res_keep = cleanup_snapshots(store, policy=RetentionPolicy(clear_stale_pending=False), dry_run=False, now=now)
        assert res_keep["stale_pending_cleared"] is False
        assert store.read()["pending"]["revision"] == "r_stuck"

        # 显式允许后才清空
        res_clear = cleanup_snapshots(store, policy=RetentionPolicy(clear_stale_pending=True), dry_run=False, now=now)
        assert res_clear["stale_pending_cleared"] is True
        assert store.read()["pending"] == {}

    def test_migration_cleanup_never_deletes_live_referenced_migration_dir(self, tmp_path):
        now = 1_750_000_000.0
        mig_root = tmp_path / "migrations"
        active_mig = mig_root / "pcb_v2"
        old_mig = mig_root / "pcb_abandoned"
        (active_mig / "state_snapshots" / "rev_v2").mkdir(parents=True)
        active_chunk = active_mig / "state_snapshots" / "rev_v2" / "chunks.jsonl"
        active_chunk.write_text('{"id":"1","text":"live"}\n', encoding="utf-8")
        old_mig.mkdir(parents=True)
        (old_mig / "state.json").write_text("{}", encoding="utf-8")
        old_ts = now - 15 * 86400
        os.utime(active_mig, (old_ts, old_ts))
        os.utime(old_mig, (old_ts, old_ts))

        store = RevisionStore(tmp_path / "kb_state.json")
        store.write(
            {
                "version": 1,
                "active": {
                    "revision": "rev_v2",
                    "collection": "pcb_v2",
                    "docs": {},
                    "artifacts": {"chunks": str(active_chunk)},
                },
                "pending": {},
            }
        )
        res = cleanup_migrations(store, policy=RetentionPolicy(migration_retention_days=7.0), dry_run=False, now=now)
        assert res["deleted"] == 1
        assert active_mig.is_dir()
        assert not old_mig.exists()


class TestMilvusVectorAndGraphCleanup:
    def test_deletes_only_stale_versioned_rows_and_preserves_legacy_and_protected(self):
        client = _FakeMilvusGCClient(
            rows={
                "pcb_kb": [
                    {"id": "a1", "revision": "doc_active"},
                    {"id": "p1", "revision": "doc_prev"},
                    {"id": "old1", "revision": "doc_dead_1"},
                    {"id": "old2", "revision": "doc_dead_2"},
                    {"id": "legacy1", "revision": ""},
                ],
                "pcb_kb_mv": [
                    {"id": "mv_ok", "revision": "doc_active"},
                    {"id": "mv_dead", "revision": "doc_dead_1"},
                ],
            },
            collections=["pcb_kb", "pcb_kb_mv"],
        )
        # 空受保护集时拒绝误删
        skipped = cleanup_milvus_vectors(client, "pcb_kb", [], dry_run=False)
        assert skipped["skipped"] == "no_protected_revisions"
        assert len(client.rows["pcb_kb"]) == 5

        preview = cleanup_milvus_vectors(client, "pcb_kb", ["doc_active", "doc_prev"], dry_run=True)
        assert preview["candidates"] == 2 and preview["deleted"] == 0

        done = cleanup_milvus_vectors(client, "pcb_kb", ["doc_active", "doc_prev"], dry_run=False)
        assert done["deleted"] == 2
        assert {r["id"] for r in client.rows["pcb_kb"]} == {"a1", "p1", "legacy1"}

        mv_done = cleanup_milvus_multivector(client, "pcb_kb_mv", ["doc_active"], dry_run=False)
        assert mv_done["deleted"] == 1
        assert [r["id"] for r in client.rows["pcb_kb_mv"]] == ["mv_ok"]

    def test_drops_only_orphan_graph_semantic_collections(self):
        client = _FakeMilvusGCClient(
            rows={},
            collections=[
                "pcb_kb",
                "other_collection",
                "pcb_kb_entities_aabbccddeeff",
                "pcb_kb_relations_112233445566",
                "pcb_kb_communities_deadbeef0001",
                "pcb_kb_entities_not_a_12hex_hash",
            ],
        )
        res = cleanup_milvus_graph_collections(
            client,
            "pcb_kb",
            protected_collections=["pcb_kb_entities_aabbccddeeff"],
            dry_run=False,
        )
        assert res["deleted"] == 2
        assert set(client.dropped) == {"pcb_kb_relations_112233445566", "pcb_kb_communities_deadbeef0001"}
        assert "pcb_kb" in client.collections
        assert "other_collection" in client.collections
        assert "pcb_kb_entities_aabbccddeeff" in client.collections
        assert "pcb_kb_entities_not_a_12hex_hash" in client.collections


class TestRuntimeCacheSessionLogAndRerankCleanup:
    def test_cache_purges_expired_and_stale_revisions(self):
        cache = SemanticCache(max_size=16, ttl_seconds=60, enabled=True)
        cache.set("q_old_rev", "v1", scope="t1|revision=rev_1|pipeline=p")
        cache.set("q_live_rev", "v2", scope="t1|revision=rev_2|pipeline=p")
        cache.set("q_expired", "v3", scope="t1|revision=rev_2|pipeline=p")
        # 人为把 q_expired 设为已过期
        for k, entry in cache._store.items():
            if entry.query == "q_expired":
                entry.created_at -= 120.0

        assert cache.purge_expired(dry_run=True) == 1
        assert cache.purge_expired(dry_run=False) == 1
        assert cache.purge_stale_revisions("rev_2", dry_run=False) == 1
        assert cache.stats()["size"] == 1

        global_cache = get_cache("cleanup_test_cache")
        global_cache.clear()
        global_cache.set("q1", "x", scope="a|revision=old_rev|p")
        res = cleanup_caches(active_revision="new_rev", dry_run=False)
        assert res["stale_revision"] >= 1
        global_cache.clear()

    def test_session_cleanup_removes_expired_and_orphan_messages_and_vacuums(self, tmp_path):
        db_file = tmp_path / "sessions.db"
        sm = SessionManager(expire_minutes=10, store="sqlite", db_path=db_file)
        try:
            s_live = sm.create_session(owner="u1")
            s_old = sm.create_session(owner="u1")
            sm.add_message(s_live, "user", "keep me", owner="u1")
            sm.add_message(s_old, "user", "expire me", owner="u1")
            # 模拟过期会话与孤儿消息
            sm._sessions[s_old]["updated_at"] = datetime.now() - timedelta(minutes=30)
            with sm._db:
                sm._db.execute(
                    "INSERT INTO messages (session_id, role, content, timestamp) VALUES (?, ?, ?, ?)",
                    ("ghost-session", "user", "orphan", datetime.now().isoformat()),
                )

            preview = cleanup_sessions(sm, vacuum=True, dry_run=True)
            assert preview["expired_sessions"] == 1
            assert preview["orphan_messages"] == 1
            assert preview["deleted"] == 0

            done = cleanup_sessions(sm, vacuum=True, dry_run=False)
            assert done["expired_sessions"] == 1
            assert done["orphan_messages"] == 1
            assert done["compacted"] is True
            assert sm.exists(s_live, owner="u1") is True
            assert sm.exists(s_old, owner="u1") is False
            assert sm.cleanup_orphan_messages() == 0
        finally:
            sm.close()

    def test_jsonl_log_rotation_trims_by_age_and_size_atomically(self, tmp_path):
        now = 1_750_000_000.0
        log_path = tmp_path / "traces.jsonl"
        lines = [
            json.dumps({"ts": now - 20 * 86400, "name": "ancient", "pad": "x" * 60}),
            json.dumps({"ts": now - 2 * 86400, "name": "recent_1", "pad": "a" * 80}),
            json.dumps({"ts": now - 1 * 86400, "name": "recent_2", "pad": "b" * 80}),
            json.dumps({"ts": now - 60, "name": "latest", "pad": "c" * 80}),
        ]
        log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        # 保留 14 天内且总大小 <= 300 字节（每条约 135 字节，只能装下最新 2 条）
        preview = cleanup_jsonl_log(log_path, max_bytes=300, max_age_days=14.0, dry_run=True, now=now)
        assert preview["candidates"] == 2
        assert len(log_path.read_text(encoding="utf-8").splitlines()) == 4

        done = cleanup_jsonl_log(log_path, max_bytes=300, max_age_days=14.0, dry_run=False, now=now)
        assert done["deleted"] == 2
        assert done["reclaimed_bytes"] > 0
        remaining = [json.loads(line)["name"] for line in log_path.read_text(encoding="utf-8").splitlines()]
        assert remaining == ["recent_2", "latest"]

    def test_rerank_db_prunes_only_old_settled_non_active_scopes(self, tmp_path):
        now = 1_750_000_000.0
        db_path = tmp_path / "control.sqlite3"
        old_ctrl = RerankControl(db_path, "production:2025-01-01", 0, 0)
        t_old = old_ctrl.reserve(
            provider="p",
            model="m",
            query="q",
            documents=["d"],
            interval=0,
            phase="p",
            activity="a",
            current_time=now - 60 * 86400,
        )
        old_ctrl.finish(t_old, status="success", actual_tokens=10)
        with old_ctrl.connect() as db:
            old_iso = "2025-01-02T00:00:00+00:00"
            db.execute(
                "UPDATE requests SET started_at=?, finished_at=? WHERE scope=?",
                (old_iso, old_iso, "production:2025-01-01"),
            )
            db.execute("UPDATE budgets SET updated_at=? WHERE scope=?", (old_iso, "production:2025-01-01"))

        active_ctrl = RerankControl(db_path, "production:active", 1000, 10)
        t_live = active_ctrl.reserve(
            provider="p",
            model="m",
            query="q",
            documents=["d"],
            interval=0,
            phase="p",
            activity="a",
            current_time=now - 60,
        )
        active_ctrl.finish(t_live, status="success", actual_tokens=20)

        done = cleanup_rerank_db(
            db_path,
            active_scope="production:active",
            retention_days=30.0,
            vacuum=True,
            dry_run=False,
            now=now,
        )
        assert done["pruned_requests"] == 1
        assert done["pruned_scopes"] == 1
        # 活跃 scope 完整保留
        assert len(active_ctrl.records()) == 1
        assert active_ctrl.snapshot()["accounted_tokens"] == 20


class TestOrchestratorCLIAndAdminAPI:
    def test_cli_dry_run_default_and_execute_flag(self, tmp_path, capsys):
        state_file = tmp_path / "kb_state_cli.json"
        snap_root = tmp_path / "kb_state_cli_snapshots"
        (snap_root / "rev_live").mkdir(parents=True)
        (snap_root / "rev_old").mkdir(parents=True)
        (snap_root / "rev_old" / "chunks.jsonl").write_text("old-data\n", encoding="utf-8")
        RevisionStore(state_file).write(
            {
                "version": 1,
                "active": {"revision": "rev_live", "collection": "cli", "docs": {}, "artifacts": {}},
                "pending": {},
            }
        )

        code = cleanup_cli_main(
            ["--state", str(state_file), "--collection", "cli", "--targets", "snapshots", "--keep-snapshots", "1"]
        )
        assert code == 0
        out = json.loads(capsys.readouterr().out)
        assert out["dry_run"] is True
        assert out["totals"]["candidates"] == 1
        assert (snap_root / "rev_old").is_dir()

        code2 = cleanup_cli_main(
            [
                "--execute",
                "--state",
                str(state_file),
                "--collection",
                "cli",
                "--targets",
                "snapshots",
                "--keep-snapshots",
                "1",
            ]
        )
        assert code2 == 0
        out2 = json.loads(capsys.readouterr().out)
        assert out2["dry_run"] is False
        assert out2["totals"]["deleted"] == 1
        assert not (snap_root / "rev_old").exists()

    def test_admin_cleanup_endpoints_auth_conflict_guard_and_execution(self, offline_pipeline, monkeypatch, tmp_path):
        from pcb_rag import management

        token_file = tmp_path / "principals.json"
        token_file.write_text(
            json.dumps(
                {
                    hashlib.sha256(b"user-tok").hexdigest(): {"tenant_id": "A", "user_id": "u1"},
                    hashlib.sha256(b"admin-tok").hexdigest(): {"tenant_id": "A", "user_id": "adm", "roles": ["admin"]},
                }
            ),
            encoding="utf-8",
        )
        monkeypatch.setenv("AUTH_TOKEN_PRINCIPALS_FILE", str(token_file))
        monkeypatch.setattr(api, "API_TOKEN", "fallback-service-token-1234")
        monkeypatch.setattr(api, "get_pipeline", lambda: offline_pipeline.pipeline)
        monkeypatch.setattr(api, "_app_state", offline_pipeline.pipeline.state)
        monkeypatch.setattr(security, "ACL_TRUST_HEADERS", False)
        monkeypatch.setattr(security, "ACL_TRUST_HEADERS_ACK", False)
        sm = SessionManager(store="memory")
        monkeypatch.setattr(api, "_session_manager", sm)

        client = TestClient(api.app)
        # 非管理员拒绝
        assert client.get("/api/admin/cleanup/preview", headers={"Authorization": "Bearer user-tok"}).status_code == 403

        admin_headers = {"Authorization": "Bearer admin-tok"}
        preview = client.get("/api/admin/cleanup/preview", headers=admin_headers)
        assert preview.status_code == 200
        assert preview.json()["dry_run"] is True

        # 非法目标名返回 400
        bad = client.post(
            "/api/admin/cleanup", headers=admin_headers, json={"dry_run": True, "targets": ["nonexistent"]}
        )
        assert bad.status_code == 400

        # 入库任务运行中时，拒绝非 dry_run 存储回收（409）
        monkeypatch.setattr(management.JOBS, "status", lambda: {"status": "running"})
        blocked = client.post(
            "/api/admin/cleanup", headers=admin_headers, json={"dry_run": False, "targets": ["snapshots"]}
        )
        assert blocked.status_code == 409

        # 允许纯运行时目标或空闲时执行
        monkeypatch.setattr(management.JOBS, "status", lambda: {"status": "idle"})
        ok = client.post(
            "/api/admin/cleanup", headers=admin_headers, json={"dry_run": False, "targets": ["caches", "sessions"]}
        )
        assert ok.status_code == 200
        assert ok.json()["dry_run"] is False

    def test_run_cleanup_isolates_errors_per_category(self, tmp_path):
        store = RevisionStore(tmp_path / "state.json")
        store.write(
            {
                "version": 1,
                "active": {"revision": "r1", "collection": "pcb", "docs": {"d1": {"revision": "dr1"}}, "artifacts": {}},
                "pending": {},
            }
        )

        class _BrokenClient:
            def has_collection(self, collection_name: str):
                raise RuntimeError("milvus unreachable")

        report = run_cleanup(
            store=store,
            milvus_client=_BrokenClient(),
            collection="pcb",
            targets=["vectors", "caches"],
            dry_run=True,
        )
        assert "vectors" in report["errors"]
        assert "caches" in report["categories"] and "error" not in report["categories"]["caches"]
