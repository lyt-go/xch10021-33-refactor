"""通过真实 ASGI/HTTP 路径验证接口契约与跨模块并发提交。

仅依赖标准库 + 项目已装的 fastapi/starlette，不引入 pytest/httpx。
"""
from __future__ import annotations

import json
import os
import tempfile
import threading
import time
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

_TMP = tempfile.mkdtemp(prefix="workbench-http-")
os.environ["WORKBENCH_DB"] = os.path.join(_TMP, "http.sqlite3")

import uvicorn  # noqa: E402

from app.concurrency import action_hooks  # noqa: E402
from app.main import app  # noqa: E402


def http(method: str, path: str, payload: dict | None = None) -> tuple[int, dict]:
    data = json.dumps(payload).encode() if payload is not None else None
    req = Request(f"http://127.0.0.1:8011{path}", data=data, method=method,
                  headers={"Content-Type": "application/json"})
    try:
        with urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode())
    except HTTPError as exc:
        return exc.code, json.loads(exc.read().decode())


class HttpApiTests(unittest.TestCase):
    server: uvicorn.Server
    thread: threading.Thread

    @classmethod
    def setUpClass(cls) -> None:
        config = uvicorn.Config(app, host="127.0.0.1", port=8011, log_level="error")
        cls.server = uvicorn.Server(config)
        cls.thread = threading.Thread(target=cls.server.run, daemon=True)
        cls.thread.start()
        for _ in range(100):
            try:
                http("GET", "/api/health")
                break
            except OSError:
                time.sleep(0.1)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.should_exit = True
        cls.thread.join(timeout=5)

    def setUp(self) -> None:
        action_hooks.clear()

    def tearDown(self) -> None:
        action_hooks.clear()

    def test_health_overview_and_paging_contract(self) -> None:
        status, body = http("GET", "/api/health")
        self.assertEqual(status, 200)
        self.assertTrue(body["ok"])
        status, body = http("GET", "/api/benthos_survey?page=1&size=2")
        self.assertEqual(status, 200)
        self.assertEqual(set(body), {"items", "total", "page", "size"})
        self.assertEqual(len(body["items"]), 2)
        status, body = http("GET", "/api/overview")
        self.assertEqual(status, 200)
        self.assertEqual(body["cards"][0]["label"], "业务模块")

    def test_create_action_and_events_endpoint(self) -> None:
        status, created = http("POST", "/api/benthos_survey", {
            "values": {"调查站点": "HTTP 站位", "底质类型": "泥", "采样工具": "斗"}
        })
        self.assertTrue(created["ok"], created)
        self.assertEqual(created["message"], "底栖生物记录已登记")
        eid = created["entry"]["id"]

        for action, target in (("开始调查", "已调查"), ("提交报告", "已鉴定"),
                               ("鉴定分析", "已分析")):
            status, body = http(
                "POST", f"/api/benthos_survey/{eid}/actions", {"action": action}
            )
            self.assertEqual(status, 200)
            self.assertEqual(body["message"], f"底栖生物记录已{action}")
            self.assertEqual(body["entry"]["status"], target)

        status, body = http("GET", f"/api/benthos_survey/{eid}/events")
        self.assertEqual(status, 200)
        self.assertEqual([e["action"] for e in body["events"]],
                         ["开始调查", "提交报告", "鉴定分析"])
        self.assertEqual([e["status"] for e in body["events"]],
                         ["已调查", "已鉴定", "已分析"])
        seqs = [e["seq"] for e in body["events"]]
        self.assertEqual(seqs, sorted(seqs))

        # 工作台列表回读的是同一份真实落库数据。
        status, listing = http("GET", f"/api/benthos_survey/{eid}")
        self.assertEqual(listing["status"], "已分析")

        status, missing = http("POST", "/api/benthos_survey", {"values": {}})
        self.assertFalse(missing["ok"])
        self.assertIn("缺少必填字段", missing["message"])

        status, err = http("GET", "/api/unknown_module/1")
        self.assertEqual(status, 404)

    def test_benthos_pause_never_blocks_biodiversity_commit(self) -> None:
        _, created = http("POST", "/api/benthos_survey", {
            "values": {"调查站点": "B5X", "底质类型": "泥", "采样工具": "斗"}
        })
        b5 = created["entry"]["id"]
        http("POST", f"/api/benthos_survey/{b5}/actions", {"action": "开始调查"})
        http("POST", f"/api/benthos_survey/{b5}/actions", {"action": "提交报告"})

        _, bio_created = http("POST", "/api/biodiversity_index", {
            "values": {"评估区域": "I2X", "Shannon指数": "2.0", "Simpson指数": "0.7"}
        })
        i2 = bio_created["entry"]["id"]
        http("POST", f"/api/biodiversity_index/{i2}/actions", {"action": "提交评估"})

        reached = threading.Event()
        gate = threading.Event()

        def listener(event):
            if (event["point"] == "before_process"
                    and event["module"] == "benthos_survey"
                    and event["entry_id"] == b5):
                reached.set()
                gate.wait(timeout=10)

        action_hooks.add_listener(listener)

        def stalled_benthos():
            http("POST", f"/api/benthos_survey/{b5}/actions",
                 {"action": "鉴定分析"})

        t = threading.Thread(target=stalled_benthos)
        t.start()
        self.assertTrue(reached.wait(timeout=5))

        # 底栖写入停住期间，评估复核必须独立落库并立即回查成功。
        started = time.monotonic()
        status, review = http(
            "POST", f"/api/biodiversity_index/{i2}/actions", {"action": "复核通过"}
        )
        self.assertLess(time.monotonic() - started, 2.0)
        self.assertEqual(review["entry"]["status"], "已复核")
        status, readback = http("GET", f"/api/biodiversity_index/{i2}")
        self.assertEqual(readback["status"], "已复核")
        status, events = http("GET", f"/api/biodiversity_index/{i2}/events")
        self.assertEqual([e["action"] for e in events["events"]],
                         ["提交评估", "复核通过"])

        # 底栖记录此刻仍是旧状态，恢复后才推进。
        status, before = http("GET", f"/api/benthos_survey/{b5}")
        self.assertEqual(before["status"], "已鉴定")
        gate.set()
        t.join(timeout=10)
        status, after = http("GET", f"/api/benthos_survey/{b5}")
        self.assertEqual(after["status"], "已分析")


if __name__ == "__main__":
    unittest.main(verbosity=2)
