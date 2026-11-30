"""事务边界重构的并发与行为回归测试。

只用标准库（unittest + 线程），通过动作钩子把某一笔确定的写入停在计算阶段
（before_process）或保存阶段（before_commit），复现题目中的 B5/I2 场景：

- 底栖一笔写入停住时，其他模块（评估复核）与同模块其他记录仍可独立提交并
  立即从真实落库数据回查；
- 同一条底栖记录上的写入按确认动作排队，断线重试不产生重复流水、不回退状态；
- 旧快照落库会触发版本冲突并基于最新数据重新核对，不覆写已确认结果；
- 鉴定分析、提交报告、复核通过的参数、状态目标与回执文案保持不变。
"""
from __future__ import annotations

import os
import tempfile
import threading
import time
import unittest

_TMP = tempfile.mkdtemp(prefix="workbench-test-")
os.environ["WORKBENCH_DB"] = os.path.join(_TMP, "test.sqlite3")

from app.concurrency import action_hooks  # noqa: E402
from app.routers import resource  # noqa: E402
from app.schemas import ActionPayload, EntryPayload  # noqa: E402
from app.seed import SEED_ROWS  # noqa: E402
from app.services import service_for  # noqa: E402
from app.store import EntryConflict, store  # noqa: E402

BENTHOS = "benthos_survey"
BIO = "biodiversity_index"


class DisconnectError(RuntimeError):
    """模拟动作在回执前断线（处理线程异常终止、未提交）。"""


class TransactionBoundaryTests(unittest.TestCase):
    def setUp(self) -> None:
        action_hooks.clear()
        import json
        with store.connect() as db:
            # 三张表一起回到种子状态，避免自增 id 与遗留版本/流水冲突。
            db.execute("DELETE FROM action_events")
            db.execute("DELETE FROM record_versions")
            db.execute("DELETE FROM modules")
            db.execute("DELETE FROM sqlite_sequence WHERE name='action_events'")
            db.executemany(
                "INSERT INTO modules VALUES (?,?)",
                [(name, json.dumps(rows, ensure_ascii=False))
                 for name, rows in SEED_ROWS.items()],
            )
        self.ben = service_for(BENTHOS)
        self.bio = service_for(BIO)

    def tearDown(self) -> None:
        action_hooks.clear()

    # ---- 夹具：构造处于指定状态的记录 ----

    def new_benthos_at_identified(self) -> int:
        """新建底栖记录并推进到「已鉴定」，返回记录 id（即场景里的 B5）。"""
        entry, missing = self.ben.create_entry(
            {"调查站点": "B5 站位", "底质类型": "泥质", "采样工具": "箱式采泥器"}
        )
        self.assertEqual(missing, [])
        entry_id = entry["id"]
        self.ben.run_action(entry_id, "开始调查")
        self.ben.run_action(entry_id, "提交报告")
        self.assertEqual(self.ben.get_entry(entry_id)["status"], "已鉴定")
        return entry_id

    def new_bio_at_evaluated(self) -> int:
        """新建评估记录并推进到「已评估」，返回记录 id（即场景里的 I2）。"""
        entry, missing = self.bio.create_entry(
            {"评估区域": "I2 海域", "Shannon指数": "2.1", "Simpson指数": "0.8"}
        )
        self.assertEqual(missing, [])
        entry_id = entry["id"]
        self.bio.run_action(entry_id, "提交评估")
        self.assertEqual(self.bio.get_entry(entry_id)["status"], "已评估")
        return entry_id

    def statuses_of(self, module: str, entry_id: int) -> list[str]:
        return [event["status"] for event in store.events(module, entry_id)]

    # ---- 1. 计算阶段停住：其他模块与同模块其他记录不卡死、可立即回查 ----

    def test_pause_at_processing_does_not_block_other_modules(self) -> None:
        b5 = self.new_benthos_at_identified()
        i2 = self.new_bio_at_evaluated()
        b6_entry, _ = self.ben.create_entry(
            {"调查站点": "B6 站位", "底质类型": "沙质", "采样工具": "抓斗"}
        )
        b6 = b6_entry["id"]
        self.ben.run_action(b6, "开始调查")  # B6 处于已调查

        reached = threading.Event()
        gate = threading.Event()

        def listener(event):
            if (event["point"] == "before_process" and event["module"] == BENTHOS
                    and event["entry_id"] == b5 and event["action"] == "鉴定分析"):
                reached.set()
                gate.wait(timeout=10)

        action_hooks.add_listener(listener)

        result: dict = {}

        def worker():
            entry, message = self.ben.run_action(b5, "鉴定分析")
            result["entry"] = entry
            result["message"] = message

        t1 = threading.Thread(target=worker)
        t1.start()
        self.assertTrue(reached.wait(timeout=5), "B5 鉴定分析未能停在计算阶段")

        # B5 尚未落库：数据库里仍是原状态。
        self.assertEqual(self.ben.get_entry(b5)["status"], "已鉴定")

        # 另一模块（评估复核）独立提交，且立刻可从真实落库数据回查。
        started = time.monotonic()
        entry, message = self.bio.run_action(i2, "复核通过")
        elapsed = time.monotonic() - started
        self.assertLess(elapsed, 2.0, "评估复核不应等待底栖释放写资格")
        self.assertEqual(message, "评估记录已复核通过")
        self.assertEqual(self.bio.get_entry(i2)["status"], "已复核")
        self.assertEqual(self.statuses_of(BIO, i2), ["已评估", "已复核"])

        # 同模块另一条记录的写入同样不排队。
        entry, message = self.ben.run_action(b6, "提交报告")
        self.assertEqual(message, "底栖生物记录已提交报告")
        self.assertEqual(self.ben.get_entry(b6)["status"], "已鉴定")

        # 恢复 B5 的计算并落库。
        gate.set()
        t1.join(timeout=5)
        self.assertFalse(t1.is_alive())
        self.assertEqual(result["message"], "底栖生物记录已鉴定分析")
        self.assertEqual(self.ben.get_entry(b5)["status"], "已分析")
        self.assertEqual(self.statuses_of(BENTHOS, b5),
                         ["已调查", "已鉴定", "已分析"])

    # ---- 2. 保存阶段停住 + 同记录第二笔写入等待 + 断线重试 ----

    def test_same_record_queue_disconnect_retry_and_immediate_bio_readback(self) -> None:
        b5 = self.new_benthos_at_identified()
        i2 = self.new_bio_at_evaluated()

        reached = threading.Event()
        gate = threading.Event()
        drop = {"on": False}

        def listener(event):
            if (event["point"] == "before_commit" and event["module"] == BENTHOS
                    and event["entry_id"] == b5 and event["action"] == "鉴定分析"):
                reached.set()
                gate.wait(timeout=10)
                if drop["on"]:
                    raise DisconnectError("回执前断线")

        action_hooks.add_listener(listener)

        first_error: dict = {}

        def first_write():
            try:
                self.ben.run_action(b5, "鉴定分析")
            except DisconnectError as exc:
                first_error["error"] = exc

        t1 = threading.Thread(target=first_write)
        t1.start()
        self.assertTrue(reached.wait(timeout=5), "第一笔 B5 未能停在保存阶段")

        # 另一个人对同一条 B5 提交调查报告：同记录锁，应当处于等待。
        second_result: dict = {}

        def second_write():
            second_result["entry"], second_result["message"] = (
                self.ben.run_action(b5, "提交报告")
            )

        t2 = threading.Thread(target=second_write)
        t2.start()
        time.sleep(0.3)
        self.assertTrue(t2.is_alive(), "同一条 B5 的第二笔写入应等待第一笔释放")
        self.assertEqual(self.ben.get_entry(b5)["status"], "已鉴定",
                         "等待期间不应有任何落库")
        events_before = store.events(BENTHOS, b5)
        version_before = store.version_of(BENTHOS, b5)

        # 评估记录 I2 的复核在另一模块并行写入，成功后立即可以回查。
        entry, message = self.bio.run_action(i2, "复核通过")
        self.assertEqual(message, "评估记录已复核通过")
        self.assertEqual(self.bio.get_entry(i2)["status"], "已复核")
        bio_events = store.events(BIO, i2)
        self.assertEqual([e["status"] for e in bio_events], ["已评估", "已复核"])

        # 第一笔 B5 在回执前断线：异常退出、释放锁、没有落库。
        drop["on"] = True
        gate.set()
        t1.join(timeout=5)
        self.assertIsInstance(first_error.get("error"), DisconnectError)
        action_hooks.clear()
        self.assertEqual(self.ben.get_entry(b5)["status"], "已鉴定")
        self.assertEqual(store.version_of(BENTHOS, b5), version_before,
                         "断线的一笔不得推进版本号")
        self.assertEqual(store.events(BENTHOS, b5), events_before,
                         "断线的一笔不得写入动作流水")

        # 第二笔 B5（提交报告）获得锁后基于最新数据核对：B5 已是已鉴定，
        # 按幂等成功回执处理，不重复写流水。
        t2.join(timeout=5)
        self.assertFalse(t2.is_alive())
        self.assertEqual(second_result["message"], "底栖生物记录已提交报告")
        self.assertEqual(second_result["entry"]["status"], "已鉴定")
        self.assertEqual(store.events(BENTHOS, b5), events_before)

        # 第一笔断线后重试鉴定分析：基于最新已确认数据核对成功并落库。
        entry, message = self.ben.run_action(b5, "鉴定分析")
        self.assertEqual(message, "底栖生物记录已鉴定分析")
        self.assertEqual(entry["status"], "已分析")

        # B5 的已鉴定、已分析按真实有效的动作顺序出现；I2 已复核在 B5 停住
        # 期间就已落库，其流水序号早于 B5 的鉴定分析。
        b5_events = store.events(BENTHOS, b5)
        self.assertEqual([e["action"] for e in b5_events],
                         ["开始调查", "提交报告", "鉴定分析"])
        self.assertEqual([e["status"] for e in b5_events],
                         ["已调查", "已鉴定", "已分析"])
        ranks = [self.ben.STATUS_ORDER.index(s) for s in self.statuses_of(BENTHOS, b5)]
        self.assertEqual(ranks, sorted(ranks), "动作流水必须是严格有效的前向顺序")
        analysis_seq = next(e["seq"] for e in b5_events if e["action"] == "鉴定分析")
        review_seq = next(e["seq"] for e in bio_events if e["action"] == "复核通过")
        self.assertLess(review_seq, analysis_seq,
                        "I2 复核在 B5 停住期间已落库，应早于 B5 鉴定分析可回查")

    # ---- 3. 乐观版本控制：旧快照不能覆写已确认结果 ----

    def test_stale_snapshot_cannot_overwrite_confirmed_result(self) -> None:
        b5 = self.new_benthos_at_identified()
        version = store.version_of(BENTHOS, b5)

        # 外层事务持有旧快照（模拟读到原状态后迟迟未落库的一笔）。
        with store.edit_entry(BENTHOS, b5) as outer:
            stale = outer.load()
            self.assertEqual(outer.version, version)
            stale["status"] = "已分析"

            # 另一进程/请求已把一个确认动作落库（版本向前推进）。
            with store.edit_entry(BENTHOS, b5) as inner:
                latest = inner.load()
                latest["备注说明"] = "已被其他确认动作更新"
                inner.action = "鉴定分析"
                inner.commit()
            self.assertEqual(store.version_of(BENTHOS, b5), version + 1)

            with self.assertRaises(EntryConflict):
                outer.commit()

        # 已确认结果保留，旧快照没有覆写回去。
        confirmed = self.ben.get_entry(b5)
        self.assertEqual(confirmed["备注说明"], "已被其他确认动作更新")
        self.assertEqual(store.version_of(BENTHOS, b5), version + 1)

    def test_service_retries_with_latest_data_after_conflict(self) -> None:
        b5 = self.new_benthos_at_identified()
        calls = {"n": 0}
        original_commit = store.commit_entry

        def flaky_commit(*args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                raise EntryConflict("模拟跨进程冲突")
            return original_commit(*args, **kwargs)

        store.commit_entry = flaky_commit
        try:
            entry, message = self.ben.run_action(b5, "鉴定分析")
        finally:
            store.commit_entry = original_commit

        self.assertEqual(message, "底栖生物记录已鉴定分析")
        self.assertEqual(entry["status"], "已分析")
        self.assertEqual(self.ben.get_entry(b5)["status"], "已分析")
        self.assertEqual([e["action"] for e in store.events(BENTHOS, b5)],
                         ["开始调查", "提交报告", "鉴定分析"])

    # ---- 4. 同动作并发：只确认一次，回执一致、无重复流水 ----

    def test_concurrent_same_action_confirms_once(self) -> None:
        b5 = self.new_benthos_at_identified()
        results: list[tuple] = []
        barrier = threading.Barrier(2)

        def worker():
            barrier.wait()
            results.append(self.ben.run_action(b5, "鉴定分析"))

        threads = [threading.Thread(target=worker) for _ in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5)
            self.assertFalse(t.is_alive())

        self.assertEqual(len(results), 2)
        self.assertTrue(all(entry["status"] == "已分析" for entry, _ in results))
        self.assertTrue(all(msg == "底栖生物记录已鉴定分析" for _, msg in results))
        self.assertEqual(
            [e["action"] for e in store.events(BENTHOS, b5)].count("鉴定分析"), 1
        )
        self.assertEqual(self.ben.get_entry(b5)["status"], "已分析")

    # ---- 5. 原有参数、状态与回执文案保持不变 ----

    def test_legacy_messages_and_payloads_preserved(self) -> None:
        b5 = self.new_benthos_at_identified()
        i2 = self.new_bio_at_evaluated()

        result = resource.run_action(
            BENTHOS, b5, ActionPayload(action="鉴定分析")
        )
        self.assertTrue(result.ok)
        self.assertEqual(result.message, "底栖生物记录已鉴定分析")
        self.assertEqual(result.entry["status"], "已分析")
        self.assertFalse(result.entry["pending"], "终态不再待处理")
        self.assertFalse(result.entry["abnormal"])

        result = resource.run_action(
            BIO, i2, ActionPayload(action="复核通过")
        )
        self.assertTrue(result.ok)
        self.assertEqual(result.message, "评估记录已复核通过")
        self.assertEqual(result.entry["status"], "已复核")
        # 与重构前一致：评估模块终态是「需重算」，「已复核」仍计为待处理。
        self.assertTrue(result.entry["pending"])
        self.assertFalse(result.entry["abnormal"])

        # 未知动作、不存在记录的回执文案与原行为一致。
        result = resource.run_action(BENTHOS, b5, ActionPayload(action="不存在的动作"))
        self.assertFalse(result.ok)
        self.assertEqual(result.message, "动作「不存在的动作」不属于benthos_survey可执行范围")
        result = resource.run_action(BENTHOS, 99999, ActionPayload(action="开始调查"))
        self.assertFalse(result.ok)
        self.assertEqual(result.message, "底栖生物记录 99999 不存在或已归档")

        # 登记接口的成功/缺字段回执不变。
        ok = resource.create_entry(
            BENTHOS,
            EntryPayload(values={"调查站点": "新站", "底质类型": "泥", "采样工具": "斗"}),
        )
        self.assertTrue(ok.ok)
        self.assertEqual(ok.message, "底栖生物记录已登记")
        bad = resource.create_entry(BENTHOS, EntryPayload(values={"调查站点": ""}))
        self.assertFalse(bad.ok)
        self.assertEqual(bad.message, "缺少必填字段：调查站点、底质类型、采样工具")

        # 动作流水只读接口按真实落库顺序返回。
        payload = resource.list_action_events(BIO, i2)
        self.assertEqual(payload["module"], BIO)
        self.assertEqual(payload["entry_id"], i2)
        self.assertEqual([e["action"] for e in payload["events"]],
                         ["提交评估", "复核通过"])

    def test_reads_always_come_from_committed_data(self) -> None:
        b5 = self.new_benthos_at_identified()
        reached = threading.Event()
        gate = threading.Event()

        def listener(event):
            if (event["point"] == "before_commit" and event["module"] == BENTHOS
                    and event["entry_id"] == b5):
                reached.set()
                gate.wait(timeout=10)

        action_hooks.add_listener(listener)
        t = threading.Thread(target=self.ben.run_action, args=(b5, "鉴定分析"))
        t.start()
        self.assertTrue(reached.wait(timeout=5))

        # 写线程尚未提交：任何工作台读取都只能看到已落库的旧状态。
        self.assertEqual(self.ben.get_entry(b5)["status"], "已鉴定")
        items, total = self.ben.list_entries(status="已分析")
        self.assertNotIn(b5, [row["id"] for row in items])

        gate.set()
        t.join(timeout=5)
        self.assertEqual(self.ben.get_entry(b5)["status"], "已分析")
        items, _ = self.ben.list_entries(status="已分析")
        self.assertIn(b5, [row["id"] for row in items])


if __name__ == "__main__":
    unittest.main(verbosity=2)
