"""PCB-RAG 统一存储清理与保留策略（Retention / GC）引擎。

遵循「默认只预览（dry-run）、保护回滚、持锁防并发、按类隔离」四条安全铁律：

1. **快照与暂存目录（``snapshots``）**：保留 ``active``、``previous``（默认开启回滚保护）、
   未超期的 ``pending`` 以及最近 ``CLEANUP_KEEP_SNAPSHOTS`` 份快照，回收历史死快照与超时 ``*.tmp``；
2. **迁移目录（``migrations``）**：仅回收不被当前 ``active`` / ``previous`` 引用的过期迁移目录；
3. **Milvus 死向量行（``vectors``）**：仅删除 ``revision != ""`` 且不在受保护集合中的旧版物理行，
   绝不误删未迁移旧数据或回滚所需行；
4. **Milvus 孤儿图谱集合（``graph_collections``）**：按 ``{prefix}_(entities|relations|communities)_<12hex>``
   精确匹配，仅删除不再被 ``active`` / ``previous`` / 活跃 ``pending`` 引用的旧图向量集合；
5. **Milvus 多向量旧行（``multivector``）**：同步回收 ``{collection}_mv`` 中的过期版本行；
6. **语义缓存（``caches``）**：主动清理 TTL 过期项及切换版本后的旧 ``revision`` 死条目；
7. **会话库（``sessions``）**：清理过期会话、SQLite 孤儿消息，并按需执行 ``VACUUM`` 真正释放磁盘；
8. **观测与账本日志（``logs``）**：按体积上限与保留天数原子滚动裁剪 ``traces.jsonl`` 与 ``RAG_USAGE_LEDGER``；
9. **Rerank 账本库（``rerank_db``）**：清理超期且已结算的历史非活跃 scope 请求行并可选 ``VACUUM``。

CLI 用法::

    # 1) 默认 dry-run 预览（不删除任何数据）
    python -m pcb_rag.cleanup

    # 2) 显式执行清理
    python -m pcb_rag.cleanup --execute --keep-snapshots 2

    # 3) 只清理日志、缓存与本地快照
    python -m pcb_rag.cleanup --execute --targets snapshots,logs,caches
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Sequence, Set

from pcb_rag.revisions import RevisionStore, state_path

ALL_TARGETS: tuple[str, ...] = (
    "snapshots",
    "migrations",
    "vectors",
    "graph_collections",
    "multivector",
    "caches",
    "sessions",
    "logs",
    "rerank_db",
)

SAFE_RUNTIME_TARGETS: tuple[str, ...] = ("caches", "sessions", "logs")

__all__ = [
    "ALL_TARGETS",
    "RetentionPolicy",
    "SAFE_RUNTIME_TARGETS",
    "cleanup_caches",
    "cleanup_jsonl_log",
    "cleanup_migrations",
    "cleanup_milvus_graph_collections",
    "cleanup_milvus_multivector",
    "cleanup_milvus_vectors",
    "cleanup_rerank_db",
    "cleanup_sessions",
    "cleanup_snapshots",
    "collect_protected_revisions",
    "main",
    "run_cleanup",
]


def _env_bool(key: str, default: bool) -> bool:
    raw = os.getenv(key)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off"}


@dataclass(frozen=True)
class RetentionPolicy:
    """清理保留策略（所有默认值均偏向保守安全）。"""

    keep_snapshots: int = 2
    keep_previous: bool = True
    pending_ttl_hours: float = 24.0
    clear_stale_pending: bool = False
    tmp_ttl_hours: float = 1.0
    migration_retention_days: float = 7.0
    trace_max_mb: float = 50.0
    trace_retention_days: float = 14.0
    ledger_max_mb: float = 50.0
    ledger_retention_days: float = 30.0
    rerank_retention_days: float = 30.0
    vacuum_sqlite: bool = True

    @classmethod
    def from_env(cls, **overrides: Any) -> "RetentionPolicy":
        values: dict[str, Any] = {
            "keep_snapshots": max(0, int(os.getenv("CLEANUP_KEEP_SNAPSHOTS", "2"))),
            "keep_previous": _env_bool("CLEANUP_KEEP_PREVIOUS", True),
            "pending_ttl_hours": max(0.0, float(os.getenv("CLEANUP_PENDING_TTL_HOURS", "24"))),
            "clear_stale_pending": _env_bool("CLEANUP_CLEAR_STALE_PENDING", False),
            "tmp_ttl_hours": max(0.0, float(os.getenv("CLEANUP_TMP_TTL_HOURS", "1"))),
            "migration_retention_days": max(0.0, float(os.getenv("CLEANUP_MIGRATION_RETENTION_DAYS", "7"))),
            "trace_max_mb": max(1.0, float(os.getenv("CLEANUP_TRACE_MAX_MB", "50"))),
            "trace_retention_days": max(0.0, float(os.getenv("CLEANUP_TRACE_RETENTION_DAYS", "14"))),
            "ledger_max_mb": max(1.0, float(os.getenv("CLEANUP_LEDGER_MAX_MB", "50"))),
            "ledger_retention_days": max(0.0, float(os.getenv("CLEANUP_LEDGER_RETENTION_DAYS", "30"))),
            "rerank_retention_days": max(0.0, float(os.getenv("CLEANUP_RERANK_RETENTION_DAYS", "30"))),
            "vacuum_sqlite": _env_bool("CLEANUP_VACUUM_SQLITE", True),
        }
        for key, value in overrides.items():
            if value is not None:
                values[key] = value
        return cls(**values)


def _dir_size(path: Path) -> int:
    total = 0
    if not path.exists():
        return 0
    if path.is_file():
        try:
            return path.stat().st_size
        except OSError:
            return 0
    for item in path.rglob("*"):
        if item.is_file() and not item.is_symlink():
            try:
                total += item.stat().st_size
            except OSError:
                continue
    return total


def _is_within(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _graph_collections_from_artifact(artifact_path: Any) -> Set[str]:
    if not artifact_path:
        return set()
    target = Path(str(artifact_path))
    if not target.is_file():
        return set()
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except Exception:
        return set()
    cols = payload.get("collections") if isinstance(payload, dict) else None
    if not isinstance(cols, dict):
        return set()
    return {str(name).strip() for name in cols.values() if str(name).strip()}


def collect_protected_revisions(
    store: RevisionStore,
    *,
    policy: RetentionPolicy | None = None,
    now: float | None = None,
) -> Dict[str, Any]:
    """计算受保护的版本集合、文档 revision 集合、图谱集合与产物路径（严禁被清理误删）。"""
    policy = policy or RetentionPolicy()
    ts = time.time() if now is None else float(now)
    state = store.read()
    active = state.get("active") or {}
    previous = state.get("previous") or {}
    pending = state.get("pending") or {}

    pending_started = float(pending.get("started_at") or 0.0) if pending else 0.0
    pending_age_hours = ((ts - pending_started) / 3600.0) if pending_started > 0 else 0.0
    pending_stale = bool(pending and pending_started > 0 and pending_age_hours > policy.pending_ttl_hours)
    protect_pending = bool(pending and not (pending_stale and policy.clear_stale_pending))

    protected_snapshots: Set[str] = set()
    protected_doc_revisions: Set[str] = set()
    protected_graph_collections: Set[str] = set()
    protected_artifact_paths: Set[str] = set()

    protected_entries: list[dict[str, Any]] = []
    if active:
        protected_entries.append(active)
    if previous and policy.keep_previous:
        protected_entries.append(previous)
    if protect_pending:
        protected_entries.append(pending)

    for entry in protected_entries:
        rev = str(entry.get("revision") or "").strip()
        if rev:
            protected_snapshots.add(rev)
        for doc in (entry.get("docs") or {}).values():
            doc_rev = str((doc or {}).get("revision") or "").strip()
            if doc_rev:
                protected_doc_revisions.add(doc_rev)
        artifacts = entry.get("artifacts") or {}
        for art_path in artifacts.values():
            if art_path:
                try:
                    protected_artifact_paths.add(str(Path(str(art_path)).resolve()))
                except OSError:
                    protected_artifact_paths.add(str(art_path))
        protected_graph_collections.update(_graph_collections_from_artifact(artifacts.get("graph_vectors")))
        # pending 尚未写 artifacts 字段，从默认快照路径补读 graph.vectors.json
        if entry is pending and rev:
            pending_gv = store.path.parent / (store.path.stem + "_snapshots") / rev / "graph.vectors.json"
            protected_graph_collections.update(_graph_collections_from_artifact(pending_gv))

    return {
        "active_revision": active.get("revision") or "",
        "active_collection": active.get("collection") or "",
        "previous_revision": previous.get("revision") or "",
        "pending_revision": pending.get("revision") or "",
        "pending_stale": pending_stale,
        "pending_age_hours": round(pending_age_hours, 2),
        "protected_snapshots": sorted(protected_snapshots),
        "protected_doc_revisions": sorted(protected_doc_revisions),
        "protected_graph_collections": sorted(protected_graph_collections),
        "protected_artifact_paths": sorted(protected_artifact_paths),
    }


def cleanup_snapshots(
    store: RevisionStore,
    *,
    policy: RetentionPolicy | None = None,
    dry_run: bool = True,
    now: float | None = None,
) -> Dict[str, Any]:
    """清理历史版本快照目录、超期 ``*.tmp`` 临时文件，并按需清理超时废弃 ``pending`` 指针。"""
    policy = policy or RetentionPolicy()
    ts = time.time() if now is None else float(now)

    def _run() -> Dict[str, Any]:
        protected_info = collect_protected_revisions(store, policy=policy, now=ts)
        protected_set = set(protected_info["protected_snapshots"])
        snapshots_root = store.path.parent / (store.path.stem + "_snapshots")

        removed_snapshots: list[dict[str, Any]] = []
        kept_snapshots: list[str] = []
        removed_tmp_files: list[str] = []
        reclaimed_bytes = 0
        pending_cleared = False

        if snapshots_root.is_dir():
            candidates: list[tuple[float, Path]] = []
            for entry in snapshots_root.iterdir():
                if entry.is_symlink() or not _is_within(entry, snapshots_root):
                    continue
                if entry.is_dir():
                    if entry.name in protected_set:
                        kept_snapshots.append(entry.name)
                    else:
                        try:
                            mtime = entry.stat().st_mtime
                        except OSError:
                            mtime = 0.0
                        candidates.append((mtime, entry))
            # 按最近修改时间降序，保留至多 keep_snapshots 份（已受保护快照计入配额，但绝不删受保护快照）
            candidates.sort(key=lambda item: (-item[0], item[1].name))
            extra_slots = max(0, int(policy.keep_snapshots) - len(kept_snapshots))
            for idx, (_mtime, snap_dir) in enumerate(candidates):
                if idx < extra_slots:
                    kept_snapshots.append(snap_dir.name)
                    continue
                size = _dir_size(snap_dir)
                removed_snapshots.append({"revision": snap_dir.name, "path": str(snap_dir), "bytes": size})
                reclaimed_bytes += size
                if not dry_run:
                    shutil.rmtree(snap_dir, ignore_errors=False)

        # 清理超时孤儿 .tmp 临时文件（仅限 state 同级与 snapshots 目录内，避免误触活跃原子写）
        tmp_cutoff = ts - policy.tmp_ttl_hours * 3600.0
        scan_dirs = [d for d in (store.path.parent, snapshots_root) if d.is_dir()]
        seen_tmp: Set[Path] = set()
        for base_dir in scan_dirs:
            iterator = base_dir.rglob("*.tmp") if base_dir == snapshots_root else base_dir.glob("*.tmp")
            for tmp_file in iterator:
                if tmp_file in seen_tmp or not tmp_file.is_file() or tmp_file.is_symlink():
                    continue
                if not _is_within(tmp_file, base_dir):
                    continue
                seen_tmp.add(tmp_file)
                try:
                    st = tmp_file.stat()
                except OSError:
                    continue
                if st.st_mtime <= tmp_cutoff:
                    reclaimed_bytes += st.st_size
                    removed_tmp_files.append(str(tmp_file))
                    if not dry_run:
                        tmp_file.unlink(missing_ok=True)

        if policy.clear_stale_pending and protected_info["pending_stale"]:
            pending_cleared = True
            if not dry_run:
                state = store.read()
                state["pending"] = {}
                store.write(state)

        return {
            "dry_run": dry_run,
            "snapshots_root": str(snapshots_root),
            "kept": sorted(kept_snapshots),
            "candidates": len(removed_snapshots) + len(removed_tmp_files),
            "deleted": 0 if dry_run else (len(removed_snapshots) + len(removed_tmp_files)),
            "snapshots": removed_snapshots,
            "tmp_files": removed_tmp_files,
            "stale_pending_cleared": pending_cleared,
            "reclaimed_bytes": reclaimed_bytes,
        }

    if dry_run:
        return _run()
    with store.writer_lock():
        return _run()


def cleanup_migrations(
    store: RevisionStore,
    *,
    policy: RetentionPolicy | None = None,
    dry_run: bool = True,
    now: float | None = None,
) -> Dict[str, Any]:
    """回收 ``<state_dir>/migrations/`` 下不再被 ``active``/``previous`` 引用的过期迁移目录。"""
    policy = policy or RetentionPolicy()
    ts = time.time() if now is None else float(now)
    migrations_root = store.path.parent / "migrations"
    if not migrations_root.is_dir():
        return {
            "dry_run": dry_run,
            "migrations_root": str(migrations_root),
            "candidates": 0,
            "deleted": 0,
            "directories": [],
            "protected": [],
            "reclaimed_bytes": 0,
        }

    protected_info = collect_protected_revisions(store, policy=policy, now=ts)
    protected_paths = [Path(p) for p in protected_info["protected_artifact_paths"]]
    cutoff = ts - policy.migration_retention_days * 86400.0

    removed: list[dict[str, Any]] = []
    protected_dirs: list[str] = []
    reclaimed_bytes = 0

    for entry in sorted(migrations_root.iterdir()):
        if not entry.is_dir() or entry.is_symlink() or not _is_within(entry, migrations_root):
            continue
        if any(_is_within(art, entry) for art in protected_paths):
            protected_dirs.append(entry.name)
            continue
        try:
            mtime = entry.stat().st_mtime
        except OSError:
            continue
        if policy.migration_retention_days > 0 and mtime > cutoff:
            protected_dirs.append(entry.name)
            continue
        size = _dir_size(entry)
        removed.append({"name": entry.name, "path": str(entry), "bytes": size})
        reclaimed_bytes += size
        if not dry_run:
            shutil.rmtree(entry, ignore_errors=False)

    return {
        "dry_run": dry_run,
        "migrations_root": str(migrations_root),
        "candidates": len(removed),
        "deleted": 0 if dry_run else len(removed),
        "directories": removed,
        "protected": sorted(protected_dirs),
        "reclaimed_bytes": reclaimed_bytes,
    }


def _scan_stale_milvus_ids(
    client: Any,
    collection: str,
    protected_revisions: Set[str],
    *,
    batch_size: int = 512,
    max_scan: int = 200_000,
) -> tuple[list[str], dict[str, int]]:
    """扫描 Milvus 集合中非空 ``revision`` 且不在受保护集合中的死行 ID。"""
    stale_ids: list[str] = []
    stale_by_rev: dict[str, int] = {}

    iterator_fn = getattr(client, "query_iterator", None)
    if callable(iterator_fn):
        try:
            it = iterator_fn(
                collection_name=collection,
                batch_size=batch_size,
                filter='revision != ""',
                output_fields=["id", "revision"],
            )
            scanned = 0
            try:
                while scanned < max_scan:
                    rows = it.next()
                    if not rows:
                        break
                    for row in rows:
                        scanned += 1
                        rev = str(row.get("revision") or "").strip()
                        if rev and rev not in protected_revisions:
                            rid = str(row.get("id") or "")
                            if rid:
                                stale_ids.append(rid)
                                stale_by_rev[rev] = stale_by_rev.get(rev, 0) + 1
            finally:
                close_fn = getattr(it, "close", None)
                if callable(close_fn):
                    close_fn()
            return stale_ids, stale_by_rev
        except Exception:
            stale_ids.clear()
            stale_by_rev.clear()

    # 通用回退：分页 query
    offset = 0
    while offset < max_scan:
        try:
            rows = client.query(
                collection_name=collection,
                filter='revision != ""',
                output_fields=["id", "revision"],
                limit=batch_size,
                offset=offset,
            )
        except TypeError:
            if offset > 0:
                break
            rows = client.query(
                collection_name=collection,
                filter='revision != ""',
                output_fields=["id", "revision"],
                limit=batch_size,
            )
        if not rows:
            break
        for row in rows:
            rev = str(row.get("revision") or "").strip()
            if rev and rev not in protected_revisions:
                rid = str(row.get("id") or "")
                if rid:
                    stale_ids.append(rid)
                    stale_by_rev[rev] = stale_by_rev.get(rev, 0) + 1
        if len(rows) < batch_size:
            break
        offset += len(rows)

    return stale_ids, stale_by_rev


def cleanup_milvus_vectors(
    client: Any,
    collection: str,
    protected_doc_revisions: Iterable[str],
    *,
    dry_run: bool = True,
    batch_size: int = 256,
) -> Dict[str, Any]:
    """物理回收 Milvus 集合中已失效 ``revision`` 的死向量行（保护当前发布版、回滚版与未迁移旧行）。"""
    protected = {str(r).strip() for r in protected_doc_revisions if str(r).strip()}
    if client is None or not collection:
        return {"dry_run": dry_run, "collection": collection, "candidates": 0, "deleted": 0, "skipped": "no_client"}
    if not protected:
        return {
            "dry_run": dry_run,
            "collection": collection,
            "candidates": 0,
            "deleted": 0,
            "skipped": "no_protected_revisions",
        }
    if not client.has_collection(collection_name=collection):
        return {
            "dry_run": dry_run,
            "collection": collection,
            "candidates": 0,
            "deleted": 0,
            "skipped": "collection_not_found",
        }

    stale_ids, stale_by_rev = _scan_stale_milvus_ids(client, collection, protected, batch_size=max(64, batch_size))
    deleted = 0
    if not dry_run and stale_ids:
        for start in range(0, len(stale_ids), batch_size):
            batch = stale_ids[start : start + batch_size]
            client.delete(collection_name=collection, ids=batch)
            deleted += len(batch)

    return {
        "dry_run": dry_run,
        "collection": collection,
        "candidates": len(stale_ids),
        "deleted": deleted,
        "stale_revisions": stale_by_rev,
        "reclaimed_bytes": 0,
    }


def cleanup_milvus_graph_collections(
    client: Any,
    collection_prefix: str,
    protected_collections: Iterable[str],
    *,
    dry_run: bool = True,
) -> Dict[str, Any]:
    """清理不再被任何受保护版本引用的旧图谱语义向量集合（``{prefix}_(entities|relations|communities)_<12hex>``）。"""
    if client is None or not collection_prefix:
        return {"dry_run": dry_run, "candidates": 0, "deleted": 0, "collections": [], "skipped": "no_client"}
    protected = {str(c).strip() for c in protected_collections if str(c).strip()}
    pattern = re.compile(
        rf"^{re.escape(collection_prefix[:180])}_(?:entities|relations|communities)_[0-9a-f]{{12}}$"
    )
    all_cols = list(client.list_collections() or [])
    orphans = sorted(col for col in all_cols if pattern.match(str(col)) and str(col) not in protected)
    deleted = 0
    if not dry_run:
        for col in orphans:
            client.drop_collection(collection_name=col)
            deleted += 1
    return {
        "dry_run": dry_run,
        "prefix": collection_prefix,
        "protected": sorted(protected),
        "candidates": len(orphans),
        "deleted": deleted,
        "collections": orphans,
        "reclaimed_bytes": 0,
    }


def cleanup_milvus_multivector(
    client: Any,
    mv_collection: str,
    protected_doc_revisions: Iterable[str],
    *,
    dry_run: bool = True,
    batch_size: int = 256,
) -> Dict[str, Any]:
    """清理 Milvus 2.6 多向量视觉集合中的过期版本行。"""
    return cleanup_milvus_vectors(
        client,
        mv_collection,
        protected_doc_revisions,
        dry_run=dry_run,
        batch_size=batch_size,
    )


def _line_timestamp(raw_line: str) -> Optional[float]:
    try:
        row = json.loads(raw_line)
    except Exception:
        return None
    if not isinstance(row, dict):
        return None
    for key in ("ts", "timestamp", "started_at"):
        val = row.get(key)
        if isinstance(val, (int, float)) and val > 0:
            return float(val)
    return None


def cleanup_jsonl_log(
    path: str | Path,
    *,
    max_bytes: int = 50 * 1024 * 1024,
    max_age_days: float = 14.0,
    dry_run: bool = True,
    now: float | None = None,
) -> Dict[str, Any]:
    """按保留天数与最大体积上限原子裁剪 JSONL 日志（保留最新记录）。"""
    target = Path(path)
    if not target.is_file():
        return {
            "dry_run": dry_run,
            "path": str(target),
            "exists": False,
            "candidates": 0,
            "deleted": 0,
            "reclaimed_bytes": 0,
        }

    ts = time.time() if now is None else float(now)
    cutoff = (ts - max_age_days * 86400.0) if max_age_days > 0 else 0.0
    size_before = target.stat().st_size

    raw_lines = target.read_text(encoding="utf-8", errors="ignore").splitlines()
    lines_before = len(raw_lines)

    # 1) 按时间窗口过滤
    kept: list[str] = []
    for line in raw_lines:
        if not line.strip():
            continue
        if cutoff > 0:
            line_ts = _line_timestamp(line)
            if line_ts is not None and line_ts < cutoff:
                continue
        kept.append(line)

    # 2) 按体积上限从尾部保留最新行
    byte_limit = max(0, int(max_bytes))
    if byte_limit > 0:
        bounded: list[str] = []
        used = 0
        for line in reversed(kept):
            cost = len(line.encode("utf-8")) + 1
            if bounded and used + cost > byte_limit:
                break
            if not bounded and cost > byte_limit:
                # 至少保留一条最新记录（若单条已超上限则直接丢弃）
                break
            bounded.append(line)
            used += cost
        kept = list(reversed(bounded))

    removed = max(0, lines_before - len(kept))
    new_content = ("\n".join(kept) + "\n") if kept else ""
    size_after = len(new_content.encode("utf-8"))
    reclaimed = max(0, size_before - size_after)

    if not dry_run and (removed > 0 or size_after < size_before):
        fd, tmp_name = tempfile.mkstemp(dir=target.parent, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                stream.write(new_content)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(tmp_name, target)
        finally:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)

    return {
        "dry_run": dry_run,
        "path": str(target),
        "exists": True,
        "lines_before": lines_before,
        "lines_after": len(kept),
        "candidates": removed,
        "deleted": 0 if dry_run else removed,
        "size_before": size_before,
        "size_after": size_after,
        "reclaimed_bytes": reclaimed,
    }


def cleanup_caches(*, active_revision: Optional[str] = None, dry_run: bool = True, now: float | None = None) -> Dict[str, Any]:
    """清理所有全局语义缓存中的过期项与旧版本项。"""
    from pcb_rag.cache import purge_all_caches

    res = purge_all_caches(active_revision=active_revision, dry_run=dry_run, now=now)
    return {
        "dry_run": dry_run,
        "candidates": res["total"],
        "deleted": 0 if dry_run else res["total"],
        "expired": res["expired"],
        "stale_revision": res["stale_revision"],
        "by_cache": res["by_cache"],
        "reclaimed_bytes": 0,
    }


def cleanup_sessions(session_manager: Any, *, vacuum: bool = True, dry_run: bool = True) -> Dict[str, Any]:
    """清理过期会话、SQLite 孤儿消息，并可选执行 VACUUM。"""
    if session_manager is None:
        return {"dry_run": dry_run, "candidates": 0, "deleted": 0, "reclaimed_bytes": 0, "skipped": "no_session_manager"}
    res = session_manager.maintenance(all_owners=True, compact=vacuum, dry_run=dry_run)
    total = int(res.get("expired_sessions", 0)) + int(res.get("orphan_messages", 0))
    return {
        "dry_run": dry_run,
        "candidates": total,
        "deleted": 0 if dry_run else total,
        **res,
    }


def cleanup_rerank_db(
    db_path: str | Path | None = None,
    *,
    active_scope: Optional[str] = None,
    retention_days: float = 30.0,
    vacuum: bool = True,
    dry_run: bool = True,
    now: float | None = None,
) -> Dict[str, Any]:
    """清理超期的 Rerank SQLite 历史请求与已归档 scope（保护当前活跃 scope 预算）。"""
    from pcb_rag.rerank_control import RerankControl, utc_now

    resolved_path = Path(
        db_path or os.getenv("RERANK_CONTROL_DB", str(Path.home() / ".local/share/pcb-rag/rerank/control.sqlite3"))
    ).expanduser()
    if not resolved_path.is_file():
        return {
            "dry_run": dry_run,
            "path": str(resolved_path),
            "exists": False,
            "candidates": 0,
            "deleted": 0,
            "reclaimed_bytes": 0,
        }
    scope = active_scope or os.getenv("RERANK_BUDGET_SCOPE", "production:" + utc_now()[:10])
    # 读取现有 scope 预算上限以安全打开 RerankControl（不触发预算不一致异常）
    import sqlite3

    token_budget = int(os.getenv("RERANK_TOKEN_BUDGET", "0"))
    request_budget = int(os.getenv("RERANK_REQUEST_BUDGET", "0"))
    conn = sqlite3.connect(resolved_path, timeout=15)
    try:
        row = conn.execute("SELECT token_limit, request_limit FROM budgets WHERE scope=?", (scope,)).fetchone()
        if row is not None:
            token_budget, request_budget = int(row[0]), int(row[1])
    except sqlite3.OperationalError:
        return {
            "dry_run": dry_run,
            "path": str(resolved_path),
            "exists": True,
            "candidates": 0,
            "deleted": 0,
            "reclaimed_bytes": 0,
            "skipped": "uninitialized_schema",
        }
    finally:
        conn.close()

    ctrl = RerankControl(resolved_path, scope, token_budget, request_budget)
    res = ctrl.prune_history(
        retention_days=retention_days,
        keep_active_scope=True,
        vacuum=vacuum,
        dry_run=dry_run,
        current_time=now,
    )
    total = int(res["pruned_requests"]) + int(res["pruned_scopes"]) + int(res["pruned_rate_limits"])
    return {
        "dry_run": dry_run,
        "path": str(resolved_path),
        "exists": True,
        "candidates": total,
        "deleted": 0 if dry_run else total,
        **res,
    }


def _open_milvus_client_if_needed(targets: Set[str]) -> Optional[Any]:
    if not (targets & {"vectors", "graph_collections", "multivector"}):
        return None
    uri = os.getenv("MILVUS_URI", "http://127.0.0.1:19530").strip()
    if not uri:
        return None
    try:
        from pymilvus import MilvusClient

        return MilvusClient(uri=uri)
    except Exception:
        return None


def run_cleanup(
    *,
    store: Optional[RevisionStore] = None,
    milvus_client: Any = None,
    collection: Optional[str] = None,
    multivector_collection: Optional[str] = None,
    session_manager: Any = None,
    policy: Optional[RetentionPolicy] = None,
    targets: Optional[Sequence[str]] = None,
    dry_run: bool = True,
    trace_log_path: Optional[str | Path] = None,
    usage_ledger_path: Optional[str | Path] = None,
    rerank_db_path: Optional[str | Path] = None,
    now: float | None = None,
) -> Dict[str, Any]:
    """统一编排执行各层存储清理并返回结构化报告（默认 ``dry_run=True``）。"""
    started = time.monotonic()
    ts = time.time() if now is None else float(now)
    policy = policy or RetentionPolicy.from_env()
    selected = [t.strip().lower() for t in (targets or ALL_TARGETS) if t.strip().lower() in ALL_TARGETS]
    if not selected:
        selected = list(ALL_TARGETS)
    target_set = set(selected)

    resolved_collection = (collection or os.getenv("COLLECTION", "pcb_kb")).strip() or "pcb_kb"
    resolved_store = store or RevisionStore(state_path(resolved_collection))
    protected = collect_protected_revisions(resolved_store, policy=policy, now=ts)
    active_col = protected["active_collection"] or resolved_collection
    mv_col = (
        multivector_collection
        or os.getenv("MULTIVECTOR_COLLECTION", "").strip()
        or f"{active_col}_mv"
    )

    client = milvus_client
    if client is None and (target_set & {"vectors", "graph_collections", "multivector"}):
        client = _open_milvus_client_if_needed(target_set)

    categories: Dict[str, Any] = {}
    errors: Dict[str, str] = {}

    def _run_cat(name: str, fn):
        try:
            categories[name] = fn()
        except Exception as exc:
            errors[name] = f"{type(exc).__name__}: {exc}"
            categories[name] = {"dry_run": dry_run, "candidates": 0, "deleted": 0, "reclaimed_bytes": 0, "error": errors[name]}

    if "snapshots" in target_set:
        _run_cat("snapshots", lambda: cleanup_snapshots(resolved_store, policy=policy, dry_run=dry_run, now=ts))

    if "migrations" in target_set:
        _run_cat("migrations", lambda: cleanup_migrations(resolved_store, policy=policy, dry_run=dry_run, now=ts))

    if "vectors" in target_set:
        _run_cat(
            "vectors",
            lambda: cleanup_milvus_vectors(
                client, active_col, protected["protected_doc_revisions"], dry_run=dry_run
            ),
        )

    if "graph_collections" in target_set:
        _run_cat(
            "graph_collections",
            lambda: cleanup_milvus_graph_collections(
                client, active_col, protected["protected_graph_collections"], dry_run=dry_run
            ),
        )

    if "multivector" in target_set:
        _run_cat(
            "multivector",
            lambda: cleanup_milvus_multivector(
                client, mv_col, protected["protected_doc_revisions"], dry_run=dry_run
            ),
        )

    if "caches" in target_set:
        _run_cat(
            "caches",
            lambda: cleanup_caches(active_revision=protected["active_revision"] or None, dry_run=dry_run, now=ts),
        )

    if "sessions" in target_set:
        _run_cat(
            "sessions",
            lambda: cleanup_sessions(session_manager, vacuum=policy.vacuum_sqlite, dry_run=dry_run),
        )

    if "logs" in target_set:
        def _logs():
            from pcb_rag import observability, usage

            trace_path = str(trace_log_path or observability.TRACE_LOG_PATH)
            trace_res = observability.rotate_trace_log(
                path=trace_path,
                max_bytes=int(policy.trace_max_mb * 1024 * 1024),
                max_age_days=policy.trace_retention_days,
                dry_run=dry_run,
                now=ts,
            )
            ledger_target = str(usage_ledger_path or os.getenv("RAG_USAGE_LEDGER", "")).strip()
            if ledger_target:
                with usage._write_lock:
                    ledger_res = cleanup_jsonl_log(
                        ledger_target,
                        max_bytes=int(policy.ledger_max_mb * 1024 * 1024),
                        max_age_days=policy.ledger_retention_days,
                        dry_run=dry_run,
                        now=ts,
                    )
            else:
                ledger_res = {"dry_run": dry_run, "exists": False, "candidates": 0, "deleted": 0, "reclaimed_bytes": 0}
            return {
                "dry_run": dry_run,
                "candidates": int(trace_res.get("candidates", 0)) + int(ledger_res.get("candidates", 0)),
                "deleted": int(trace_res.get("deleted", 0)) + int(ledger_res.get("deleted", 0)),
                "reclaimed_bytes": int(trace_res.get("reclaimed_bytes", 0)) + int(ledger_res.get("reclaimed_bytes", 0)),
                "traces": trace_res,
                "usage_ledger": ledger_res,
            }

        _run_cat("logs", _logs)

    if "rerank_db" in target_set:
        _run_cat(
            "rerank_db",
            lambda: cleanup_rerank_db(
                rerank_db_path,
                retention_days=policy.rerank_retention_days,
                vacuum=policy.vacuum_sqlite,
                dry_run=dry_run,
                now=ts,
            ),
        )

    total_candidates = sum(int(cat.get("candidates", 0) or 0) for cat in categories.values())
    total_deleted = sum(int(cat.get("deleted", 0) or 0) for cat in categories.values())
    total_reclaimed = sum(int(cat.get("reclaimed_bytes", 0) or 0) for cat in categories.values())

    try:
        from pcb_rag.observability import counter

        counter("cleanup.runs")
        if not dry_run and total_reclaimed > 0:
            counter("cleanup.reclaimed_bytes", total_reclaimed)
    except Exception:
        pass

    return {
        "dry_run": dry_run,
        "targets": selected,
        "policy": asdict(policy),
        "protected": protected,
        "categories": categories,
        "errors": errors,
        "totals": {
            "candidates": total_candidates,
            "deleted": total_deleted,
            "reclaimed_bytes": total_reclaimed,
            "error_count": len(errors),
        },
        "elapsed_ms": round((time.monotonic() - started) * 1000.0, 2),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI 入口：默认 ``--dry-run`` 预览，显式传入 ``--execute`` 才执行删除。"""
    from pcb_rag.env_loader import load_project_env

    load_project_env()
    parser = argparse.ArgumentParser(description="PCB-RAG 存储清理与版本回收工具（默认 dry-run 只预览）")
    parser.add_argument("--execute", action="store_true", help="真正执行删除与压缩（未指定时仅预览）")
    parser.add_argument(
        "--targets",
        default=",".join(ALL_TARGETS),
        help="逗号分隔的清理项：" + ",".join(ALL_TARGETS),
    )
    parser.add_argument("--state", type=Path, default=None, help="KB_STATE_PATH 状态文件路径")
    parser.add_argument("--collection", default=None, help="目标 Milvus 集合名")
    parser.add_argument("--keep-snapshots", type=int, default=None, help="保留的快照份数上限（不含必须保护项外）")
    parser.add_argument("--no-keep-previous", action="store_true", help="允许回收上一版本（previous）回滚快照与行")
    parser.add_argument("--clear-stale-pending", action="store_true", help="清理超过 TTL 的废弃 pending 状态指针")
    parser.add_argument("--no-vacuum", action="store_true", help="跳过 SQLite VACUUM 磁盘整理")
    args = parser.parse_args(argv)

    target_list = [part.strip() for part in str(args.targets or "").split(",") if part.strip()]
    policy = RetentionPolicy.from_env(
        keep_snapshots=args.keep_snapshots,
        keep_previous=False if args.no_keep_previous else None,
        clear_stale_pending=True if args.clear_stale_pending else None,
        vacuum_sqlite=False if args.no_vacuum else None,
    )
    col = args.collection or os.getenv("COLLECTION", "pcb_kb")
    store = RevisionStore(args.state) if args.state else RevisionStore(state_path(col))
    report = run_cleanup(
        store=store,
        collection=col,
        policy=policy,
        targets=target_list,
        dry_run=not args.execute,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 1 if report["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
