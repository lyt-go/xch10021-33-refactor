"""事务边界重构所需的并发原语。

- ``KeyedLocks``：把写锁分段到「模块 + 记录」维度。底栖某条记录暂停计算或
  保存时，只会占住该记录自己的锁，其他模块（例如生物多样性评估的复核）以及
  同模块的其他记录仍可独立提交。
- ``ActionHooks``：动作生命周期钩子。生产环境默认没有任何监听者，``emit`` 为
  空操作；演练或测试可以注册监听者，在 ``before_process``（处理/校验）或
  ``before_commit``（落库前）阻塞，以模拟处理停住、回执前断线等场景。
"""
from __future__ import annotations

from threading import RLock
from typing import Any, Callable

# 动作处理的三个可观察点位。
ACTION_POINTS = ("before_process", "before_commit", "after_commit")


class KeyedLocks:
    """按 key 惰性创建的互斥锁集合，每个 key 一把独立的锁。

    使用可重入锁：同一笔动作在冲突恢复时需要在同线程内重新进入同一记录的
    工作单元；不同线程之间仍然互斥，同一条记录的确认顺序不会被并发打乱。
    """

    def __init__(self) -> None:
        self._guard = RLock()
        self._locks: dict[Any, RLock] = {}

    def lock_for(self, key: Any) -> RLock:
        with self._guard:
            lock = self._locks.get(key)
            if lock is None:
                lock = RLock()
                self._locks[key] = lock
            return lock


class ActionHooks:
    """动作钩子注册表。

    监听回调收到的事件字典包含 ``point``、``module``、``entry_id``、``action``
    以及当时的 ``status``。回调在对应动作的记录锁内执行，因此可以用来让某一笔
    确定的写入停在计算阶段或保存阶段；监听者之间通过各自的线程事件协作，不在
    回调里发起其他写入，避免嵌套加锁。
    """

    def __init__(self) -> None:
        self._listeners: list[Callable[[dict[str, Any]], None]] = []

    def add_listener(self, listener: Callable[[dict[str, Any]], None]) -> None:
        self._listeners.append(listener)

    def clear(self) -> None:
        self._listeners.clear()

    def emit(self, event: dict[str, Any]) -> None:
        for listener in list(self._listeners):
            listener(event)


# 服务层共享的钩子单例；默认没有监听者，不改变任何线上行为。
action_hooks = ActionHooks()
