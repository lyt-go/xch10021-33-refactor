"""模块服务基类：共享查询、登记、动作和统计骨架，业务差异留在各模块文件。

事务边界（与 ``app.store`` 配合）：

- 查询路径只读已落库数据，不申请任何写资格。
- 动作按「模块 + 记录」分段加锁：同一条记录的动作按确认顺序排队，不同记录、
  不同模块的动作完全独立，一个模块的处理停住不会拖住另一个模块的提交。
- 落库采用短事务加记录版本号；断线重试等旧快照在提交时若发现记录已被确认
  动作推进，会基于最新数据重新核对一次，避免把旧值覆写到已确认结果上。
"""
from __future__ import annotations

from typing import Any

from app.concurrency import action_hooks
from app.store import EntryConflict, store


class BaseModuleService:
    MODULE = ""
    ENTITY = ""
    LIST_FIELDS: list[str] = []
    REQUIRED_FIELDS: list[str] = []
    STATUS_ORDER: list[str] = []
    ACTION_RULES: dict[str, str] = {}
    NEGATIVE_ACTIONS: list[str] = []
    ACTION_HOLD = None

    def list_entries(
        self,
        *,
        filters: dict[str, str] | None = None,
        keyword: str | None = None,
        status: str | None = None,
        page: int = 1,
        size: int = 20,
    ) -> tuple[list[dict[str, Any]], int]:
        rows = list(store.rows(self.MODULE))
        for field, expected in (filters or {}).items():
            if field in self.LIST_FIELDS:
                rows = [
                    row for row in rows
                    if expected.casefold() in str(row.get(field, "")).casefold()
                ]
        if keyword and self.LIST_FIELDS:
            field = self.LIST_FIELDS[0]
            rows = [row for row in rows if keyword.casefold() in str(row.get(field, "")).casefold()]
        if status:
            rows = [row for row in rows if row.get("status") == status]
        total = len(rows)
        start = (page - 1) * size
        return rows[start:start + size], total

    def get_entry(self, entry_id: int) -> dict[str, Any] | None:
        return store.find(self.MODULE, entry_id)

    def create_entry(self, values: dict[str, Any]) -> tuple[dict[str, Any] | None, list[str]]:
        # 必填校验是纯计算，先在锁外完成，不占写资格。
        missing = [
            field for field in self.REQUIRED_FIELDS
            if not str(values.get(field) or "").strip()
        ]
        if missing:
            return None, missing
        with store.edit_module(self.MODULE):
            rows = store.rows(self.MODULE)
            entry = {"id": max((int(row.get("id", 0)) for row in rows), default=0) + 1}
            entry.update({field: values.get(field) for field in self.LIST_FIELDS})
            entry["status"] = self.STATUS_ORDER[0]
            entry["pending"] = True
            entry["abnormal"] = False
            store.append_entry(self.MODULE, entry)
        return entry, []

    def run_action(self, entry_id: int, action: str) -> tuple[dict[str, Any] | None, str]:
        # 只锁发起时指定的那一条记录；其他记录、其他模块的写入不在这里排队。
        with store.edit_entry(self.MODULE, entry_id) as transaction:
            entry = transaction.load()
            if entry is None:
                return None, f"{self.ENTITY} {entry_id} 不存在或已归档"
            if action not in self.ACTION_RULES:
                return None, f"动作「{action}」不属于{self.MODULE}可执行范围"

            # 计算/校验阶段：可通过钩子暂停，此时只持有本记录的分段锁。
            action_hooks.emit({
                "point": "before_process",
                "module": self.MODULE,
                "entry_id": entry_id,
                "action": action,
                "status": entry.get("status"),
            })
            skip_write, message = self._evaluate(entry, action)
            if skip_write:
                # 校验失败、回退保护或幂等回执：本笔不产生写入。
                return entry, message

            # 保存阶段：同样可暂停；真正的数据库写事务只在 commit 内短暂开启。
            action_hooks.emit({
                "point": "before_commit",
                "module": self.MODULE,
                "entry_id": entry_id,
                "action": action,
                "status": entry.get("status"),
            })
            transaction.action = action
            try:
                transaction.commit()
            except EntryConflict:
                # 读取后记录已被其他确认动作推进。基于最新数据重新核对，绝不
                # 把手里的旧快照覆写回去；合法的前向动作在新事务里重新落库。
                return self._retry_after_conflict(entry_id, action)
        action_hooks.emit({
            "point": "after_commit",
            "module": self.MODULE,
            "entry_id": entry_id,
            "action": action,
            "status": entry.get("status"),
        })
        return entry, message

    def _retry_after_conflict(
        self, entry_id: int, action: str
    ) -> tuple[dict[str, Any] | None, str]:
        """版本冲突后的失败恢复：在同一记录锁内基于最新已确认数据重新核对。"""
        with store.edit_entry(self.MODULE, entry_id) as retry_txn:
            latest = retry_txn.load()
            if latest is None:
                return None, f"{self.ENTITY} {entry_id} 不存在或已归档"
            skip_write, retry_message = self._evaluate(latest, action)
            if skip_write:
                return latest, retry_message
            retry_txn.action = action
            retry_txn.commit()
        action_hooks.emit({
            "point": "after_commit",
            "module": self.MODULE,
            "entry_id": entry_id,
            "action": action,
            "status": latest.get("status"),
        })
        return latest, retry_message

    def _evaluate(
        self, entry: dict[str, Any], action: str
    ) -> tuple[bool, str]:
        """在给定记录快照上完成一次动作核对。

        返回 ``(skip_write, message)``：``skip_write`` 为真时表示无需落库
        （校验失败、回退保护或幂等回执）；为假时 ``entry`` 已就地更新，
        等待调用方提交。
        """
        target = self.ACTION_RULES[action]

        # 已处于该动作确认后的状态：视为同一动作的断线重试，给同样的回执，
        # 不重复写流水、不改状态。
        if entry.get("status") == target:
            return True, f"{self.ENTITY}已{action}"

        # 回退保护：记录已确认到更靠后的状态时，旧动作不能把它压回去，
        # 已确认的动作顺序必须被尊重。
        current_rank = self._status_rank(entry.get("status"))
        target_rank = self._status_rank(target)
        if current_rank is not None and target_rank is not None and target_rank < current_rank:
            return True, (
                f"{self.ENTITY}状态已为「{entry.get('status')}」，"
                f"动作「{action}」不能覆盖已确认结果，请刷新后重试"
            )

        hold = self.ACTION_HOLD
        if hold and action == hold['action']:
            field = hold['match_field']
            if not entry.get(field):
                return True, f"缺少{field}，无法核验"
            if any(row.get(field) == entry[field] and row['status'] == hold['source_status']
                   for row in store.rows(hold['source'])):
                return True, hold['message']
        entry["status"] = target
        entry["pending"] = target not in ("已确认", self.STATUS_ORDER[-1])
        entry["abnormal"] = action in self.NEGATIVE_ACTIONS
        return False, f"{self.ENTITY}已{action}"

    def _status_rank(self, status: Any) -> int | None:
        try:
            return self.STATUS_ORDER.index(status)
        except ValueError:
            return None

    def domain_snapshot(self) -> dict[str, Any]:
        """返回本模块的状态统计与业务对象，供其他模块读取。"""
        rows = store.rows(self.MODULE)
        by_status = {
            status: sum(1 for row in rows if row.get("status") == status)
            for status in self.STATUS_ORDER
        }
        return {
            "module": self.MODULE,
            "entity": self.ENTITY,
            "artifact": f"{self.ENTITY}状态记录",
            "count": len(rows),
            "by_status": by_status,
            "abnormal": sum(1 for row in rows if row.get("abnormal")),
        }
