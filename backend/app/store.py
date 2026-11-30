"""模块记录的持久化仓库与短事务边界。

重构前，``edit`` 在整个动作处理期间持有 ``BEGIN IMMEDIATE`` 全局写锁：底栖
一笔写入在读取记录后即占用整个库的写资格，处理停住时其他模块的评估复核只能
跟着等待，而且事务内读到的是尚未落库的快照。

现在的边界：

1. 读取、校验、领域计算阶段不再持有数据库写事务，``rows``/``find`` 永远读取
   已经真实落库的数据（读已提交）。
2. 写锁分段到「模块 + 记录」：同一模块的不同记录、不同模块之间互不阻塞；
   只有同一条记录上的写入需要按确认动作的先后排队。
3. 真正落库时才开启一个尽量短的 SQLite 写事务，并以每条记录的版本号做乐观
   并发控制。旧快照尝试覆写已确认结果时抛出 :class:`EntryConflict`，由服务
   层基于最新数据重新核对，绝不把旧值写回。
4. 每个确认动作在同一个写事务内追加一条 ``action_events`` 流水，回查看到的
   动作顺序就是真实有效的落库顺序。
"""
from __future__ import annotations

from contextlib import closing, contextmanager
import json
import os
from pathlib import Path
import sqlite3
from typing import Any

from app.concurrency import KeyedLocks
from app.seed import SEED_ROWS


class EntryConflict(Exception):
    """记录在读取后已被其他确认动作推进，当前快照不允许直接落库。"""


class EntryTransaction:
    """单条记录的工作单元：模块与记录 id 在发起时即固定。

    事务对象在记录锁内创建，但只在 :meth:`commit` 时打开数据库写事务，因此
    处理/计算阶段可以安全暂停，不会占住数据库写锁，也不会影响其他模块。
    """

    def __init__(self, store: "Store", module: str, entry_id: int):
        self.store = store
        self.module = module
        self.entry_id = entry_id
        self.action: str | None = None
        self.version: int | None = None
        self.entry: dict[str, Any] | None = None
        self._closed = False

    def load(self) -> dict[str, Any] | None:
        """读取发起时指定模块、指定 id 的当前已落库记录。"""
        if self._closed:
            raise RuntimeError("工作单元已经结束")
        self.entry = self.store.find(self.module, self.entry_id)
        if self.entry is None:
            self.version = None
            return None
        self.version = self.store.version_of(self.module, self.entry_id)
        return self.entry

    def commit(self) -> None:
        """短事务落库：状态更新、版本推进和动作流水原子完成。"""
        if self._closed:
            raise RuntimeError("工作单元已经结束")
        if self.entry is None or self.version is None:
            raise RuntimeError("记录不存在，无法落库")
        self.store.commit_entry(
            self.module,
            self.entry_id,
            self.entry,
            expected_version=self.version,
            action=self.action or "",
        )
        self._closed = True

    def rollback(self) -> None:
        self._closed = True

    def __enter__(self) -> "EntryTransaction":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if not self._closed:
            self.rollback()


class Store:
    def __init__(self):
        self.path = Path(os.environ.get("WORKBENCH_DB", "runtime/workbench.sqlite3"))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # 记录级、登记级分段锁；默认互不竞争，只有同一条记录的写入才排队。
        self._entry_locks = KeyedLocks()
        self._module_locks = KeyedLocks()
        with closing(self.connect()) as db, db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute(
                "CREATE TABLE IF NOT EXISTS modules (name TEXT PRIMARY KEY, records TEXT NOT NULL)"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS record_versions ("
                "module TEXT NOT NULL, entry_id INTEGER NOT NULL, version INTEGER NOT NULL, "
                "PRIMARY KEY (module, entry_id))"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS action_events ("
                "seq INTEGER PRIMARY KEY AUTOINCREMENT, "
                "module TEXT NOT NULL, entry_id INTEGER NOT NULL, action TEXT NOT NULL, "
                "status TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')))"
            )
            db.executemany(
                "INSERT OR IGNORE INTO modules VALUES (?,?)",
                [
                    (name, json.dumps(rows, ensure_ascii=False))
                    for name, rows in SEED_ROWS.items()
                ],
            )

    def connect(self):
        # busy_timeout 让短写事务在极端的文件级串行下等待而非立即失败。
        db = sqlite3.connect(self.path, timeout=10)
        db.execute("PRAGMA busy_timeout=10000")
        return db

    # ---- 读路径：只读已真实落库的数据，绝不参与任何写事务 ----

    @staticmethod
    def read(db, module):
        row = db.execute(
            "SELECT records FROM modules WHERE name=?", (module,)
        ).fetchone()
        return json.loads(row[0]) if row else []

    def module_names(self):
        return sorted(SEED_ROWS)

    def rows(self, module):
        with closing(self.connect()) as db:
            return self.read(db, module)

    def find(self, module, entry_id):
        return next((row for row in self.rows(module) if row["id"] == entry_id), None)

    def version_of(self, module: str, entry_id: int) -> int:
        with closing(self.connect()) as db:
            row = db.execute(
                "SELECT version FROM record_versions WHERE module=? AND entry_id=?",
                (module, entry_id),
            ).fetchone()
        return int(row[0]) if row else 0

    def events(self, module: str, entry_id: int) -> list[dict[str, Any]]:
        """按真实落库顺序返回某条记录上已确认的动作流水。"""
        with closing(self.connect()) as db:
            fetched = db.execute(
                "SELECT seq, action, status, created_at FROM action_events "
                "WHERE module=? AND entry_id=? ORDER BY seq",
                (module, entry_id),
            ).fetchall()
        return [
            {"seq": seq, "action": action, "status": status, "created_at": created_at}
            for seq, action, status, created_at in fetched
        ]

    # ---- 写路径：记录级分段锁 + 短事务 + 乐观版本控制 ----

    @contextmanager
    def edit_entry(self, module: str, entry_id: int):
        """围绕单条记录的工作单元。

        持有的是该记录自己的分段锁：同模块其他记录、其他模块的写入完全不
        排队。数据库写事务推迟到 ``EntryTransaction.commit`` 内部开启。
        """
        lock = self._entry_locks.lock_for((module, entry_id))
        lock.acquire()
        transaction = EntryTransaction(self, module, entry_id)
        try:
            yield transaction
        finally:
            transaction.rollback()
            lock.release()

    @contextmanager
    def edit_module(self, module: str):
        """登记新记录使用的模块级工作单元（同模块登记串行，跨模块并行）。"""
        lock = self._module_locks.lock_for(module)
        lock.acquire()
        try:
            yield
        finally:
            lock.release()

    def append_entry(self, module: str, entry: dict[str, Any]) -> None:
        """在一个短写事务内追加新记录并登记初始版本（版本 1，无动作流水）。"""
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            records = self.read(db, module)
            records.append(entry)
            db.execute(
                "UPDATE modules SET records=? WHERE name=?",
                (json.dumps(records, ensure_ascii=False), module),
            )
            db.execute(
                "INSERT INTO record_versions(module, entry_id, version) VALUES (?, ?, 1)",
                (module, entry["id"]),
            )

    def commit_entry(
        self,
        module: str,
        entry_id: int,
        entry: dict[str, Any],
        *,
        expected_version: int,
        action: str,
    ) -> None:
        """短事务落库一条已确认动作，版本不符则拒绝覆写。"""
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            version_row = db.execute(
                "SELECT version FROM record_versions WHERE module=? AND entry_id=?",
                (module, entry_id),
            ).fetchone()
            current_version = int(version_row[0]) if version_row else 0
            if current_version != expected_version:
                # 与读阶段之间已有别的确认动作落库：保留已确认结果，交由上层
                # 基于最新数据重新核对，而不是把旧快照整体覆写回去。
                raise EntryConflict(
                    f"{module}/{entry_id} 已被其他确认动作推进（版本 {expected_version} -> {current_version}）"
                )
            records = self.read(db, module)
            for index, row in enumerate(records):
                if row.get("id") == entry_id:
                    records[index] = entry
                    break
            else:
                raise EntryConflict(f"{module}/{entry_id} 在落库前已不存在")
            db.execute(
                "UPDATE modules SET records=? WHERE name=?",
                (json.dumps(records, ensure_ascii=False), module),
            )
            next_version = current_version + 1
            db.execute(
                "INSERT INTO record_versions(module, entry_id, version) VALUES (?, ?, ?) "
                "ON CONFLICT(module, entry_id) DO UPDATE SET version=excluded.version",
                (module, entry_id, next_version),
            )
            db.execute(
                "INSERT INTO action_events(module, entry_id, action, status) VALUES (?, ?, ?, ?)",
                (module, entry_id, action, entry["status"]),
            )

    def overview(self):
        with closing(self.connect()) as db:
            modules = []
            for key, encoded in db.execute(
                "SELECT name, records FROM modules ORDER BY name"
            ):
                rows = json.loads(encoded)
                modules.append(
                    dict(
                        name=key,
                        created=len(rows),
                        pending=sum(bool(r.get("pending")) for r in rows),
                        abnormal=sum(bool(r.get("abnormal")) for r in rows),
                    )
                )
        cards = [{"label": "业务模块", "value": len(modules)}]
        for field, label in [
            ("created", "记录总数"),
            ("pending", "待处理"),
            ("abnormal", "异常量"),
        ]:
            cards.append({"label": label, "value": sum(row[field] for row in modules)})
        return {"cards": cards, "modules": modules}


store = Store()
