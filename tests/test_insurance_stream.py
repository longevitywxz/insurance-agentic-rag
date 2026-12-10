"""SSE exercises durable chat claims with a fake, bounded consulting worker."""

import asyncio
import copy
import hashlib
import json
import time
import unittest
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
from threading import Event
from unittest.mock import patch

from fastapi import HTTPException
from sqlalchemy import select, update

from test_business import BusinessTests
from app.business import insurance, insurance_stream
from app.business.database import Session, insurance_threads, insurance_runs
from app.services.providers import ModelClient
import httpx


def events(text):
    output = []
    for block in text.split("\n\n"):
        fields = dict(line.split(": ", 1) for line in block.splitlines() if ": " in line)
        if "data" in fields:
            output.append((fields["event"], json.loads(fields["data"])))
    return output


class StreamTests(BusinessTests):
    def new_request(self):
        thread = self.client.post("/api/insurance/threads", headers=self.header, json={}).json()
        path = "/api/insurance/threads/" + thread["id"]
        body = {"revision": thread["revision"], "requestId": "unique-1", "context": {"question": "需要什么材料？"}}
        return thread, path, body

    def fake_consult(self, body, user, *, event_callback=None, agent_context=None):
        self.context_received = agent_context
        if event_callback:
            event_callback("tool_start", {"tool": "retrieve_insurance_clause", "status": "started",
                                          "rawAnswer": "unvalidated-secret", "arguments": "hidden"})
        return {"runId": "fake-run", "revision": 1,
                "context": body.model_dump(), "answer": "已校验的教学答复",
                "evidence": [], "state": "WAITING_CLARIFICATION", "clarifications": []}

    def test_public_catalog_contains_only_synthetic_products_without_prices(self):
        with patch.object(ModelClient, "_post", side_effect=AssertionError("catalog must not call cloud")):
            response = self.client.get("/api/insurance/public-products")
            self.assertEqual(response.status_code, 200, response.text)
            products = response.json()["products"]
            self.assertEqual(len(products), 2)
            self.assertTrue(all(row["sourceKind"] == "teaching" for row in products))
            self.assertTrue(all(row["min_premium"] is None for row in products))

    def test_stream_progress_validated_result_and_cached_request(self):
        thread, path, body = self.new_request()
        with patch.object(insurance, "consult", side_effect=self.fake_consult) as invoke:
            first = self.client.post(path + "/messages/stream", headers=self.header, json=body)
            self.assertEqual(first.status_code, 200, first.text)
            self.assertIn("text/event-stream", first.headers["content-type"])
            self.assertEqual(first.headers["x-accel-buffering"], "no")
            messages = events(first.text)
            names = [kind for kind, _ in messages]
            self.assertLess(names.index("tool"), names.index("result"))
            self.assertEqual(names[-1], "done")
            result = next(data for kind, data in messages if kind == "result")
            self.assertFalse(result["busy"])
            self.assertEqual(result["messages"][-1]["content"], "已校验的教学答复")
            self.assertNotIn("unvalidated-secret", first.text)
            self.assertNotIn("arguments", first.text)
            self.assertEqual(self.context_received["thread_id"], thread["id"])
            self.assertEqual(self.context_received["request_id"], body["requestId"])
            second = self.client.post(path + "/messages/stream", headers=self.header, json=body)
            self.assertEqual(next(data for kind, data in events(second.text) if kind == "result"), result)
            self.assertEqual(invoke.call_count, 1)
            self.assertEqual(self.client.post(path + "/messages/stream", headers=self.header,
                json={**body, "context": {"question": "另一个问题"}}).status_code, 409)
        self.assertEqual(self.client.post(path + "/messages/stream", json=body).status_code, 401)
        self.assertEqual(self.client.post(path + "/messages/stream", headers=self.header,
            json={**body, "requestId": "stale"}).status_code, 409)

    def test_failure_clears_busy_and_never_replays_same_request(self):
        _, path, body = self.new_request()
        with patch.object(insurance, "consult", side_effect=RuntimeError("provider-secret")) as invoke:
            response = self.client.post(path + "/messages/stream", headers=self.header, json=body)
            self.assertEqual(response.status_code, 200)
            self.assertEqual([x[0] for x in events(response.text)][-2:], ["error", "done"])
            self.assertNotIn("provider-secret", response.text)
            self.assertEqual(self.client.post(path + "/messages/stream", headers=self.header, json=body).status_code, 409)
            self.assertEqual(invoke.call_count, 1)
        saved = self.client.get(path, headers=self.header).json()
        self.assertFalse(saved["busy"])
        self.assertEqual(saved["messages"], [])

    def test_overload_preflight_does_not_claim(self):
        _, path, body = self.new_request()
        with patch.object(insurance_stream, "reserve_worker", side_effect=HTTPException(503, "full")):
            self.assertEqual(self.client.post(path + "/messages/stream", headers=self.header, json=body).status_code, 503)
        saved = self.client.get(path, headers=self.header).json()
        self.assertEqual(saved["revision"], body["revision"])
        self.assertFalse(saved["busy"])

    def test_explicit_resume_requires_bound_original_context_and_safe_checkpoint(self):
        thread, path, body = self.new_request()
        original = insurance.Ask.model_validate(body["context"])
        with Session.begin() as db:
            row = db.execute(select(insurance_threads).where(insurance_threads.c.id == thread["id"])).mappings().one()
            payload = json.loads(row["payload_json"])
            payload.update(claimBoot="dead-process", claimAt=time.time())
            payload["requests"][body["requestId"]] = {"state": "running", "context": original.model_dump(),
                "hash": hashlib.sha256(original.model_dump_json().encode()).hexdigest(), "baseRun": None}
            db.execute(update(insurance_threads).where(insurance_threads.c.id == thread["id"]).values(
                busy=True, payload_json=json.dumps(payload)))
        interrupted = self.client.get(path, headers=self.header).json()
        self.assertTrue(interrupted["blocked"])
        self.assertEqual(interrupted["interruptedRequestId"], body["requestId"])
        resume_path = path + "/messages/" + body["requestId"] + "/resume"
        resume = {"revision": interrupted["revision"], "confirm": True}
        self.assertEqual(self.client.post(resume_path, headers=self.header, json={**resume, "confirm": False}).status_code, 422)
        self.assertEqual(self.client.post(resume_path, headers=self.header, json={**resume, "context": {}}).status_code, 422)
        with patch.object(insurance, "agent_resume_status", return_value={"resumable": False, "reason": "uncertain_model_outcome"}, create=True):
            rejected = self.client.post(resume_path, headers=self.header, json=resume)
            self.assertEqual(rejected.status_code, 409)
            self.assertIn("uncertain_model_outcome", rejected.text)
        with patch.object(insurance, "agent_resume_status", return_value={"resumable": True}, create=True), \
             patch.object(insurance, "consult", side_effect=self.fake_consult) as invoke:
            recovered = self.client.post(resume_path, headers=self.header, json=resume)
            self.assertEqual(recovered.status_code, 200, recovered.text)
            result = next(data for kind, data in events(recovered.text) if kind == "result")
            self.assertFalse(result["blocked"])
            self.assertEqual(invoke.call_count, 1)
            self.assertEqual(self.context_received["request_id"], body["requestId"])
            self.assertEqual(invoke.call_args.args[0].question, original.question)
        self.assertEqual(self.client.post(resume_path, headers=self.header, json=resume).status_code, 409)

    def test_actual_graph_parent_retrieval_reranker_and_validation_over_sse(self):
        """Use the real graph/tool/SQL-parent/validator path with local model adapters."""
        from app.business import routes
        from app.business.insurance_model_view import model_tool_view
        from app.services.answer_contract import render_evidence_catalog
        calls = {"model": 0, "rerank": 0, "embed": 0}
        server_retrievals = []

        def capture_server_output(name, output, **kwargs):
            if name == "retrieve_insurance_clause" and "error" not in output:
                server_retrievals.append((copy.deepcopy(output), kwargs.get("question")))
            return model_tool_view(name, output, **kwargs)
        # BusinessTests normally runs offline, where a configured Milvus client
        # is unused. This scripted live-protocol test explicitly stays JSON-only.
        routes.rag.settings.vector_backend = "json"
        routes.rag.index_store.milvus = None
        routes.rag.settings.mode = "live"
        routes.rag.settings.insurance_rerank_enabled = True

        def embed(_self, texts):
            calls["embed"] += 1
            return [[1.0, 0.0] for _ in texts]

        def rerank(_self, question, documents):
            calls["rerank"] += 1
            return sorted([(i, float(text.count("材料"))) for i, text in enumerate(documents)], key=lambda item: item[1], reverse=True)

        def chat(_self, messages, **kwargs):
            calls["model"] += 1
            tool_messages = [message for message in messages if message["role"] == "tool"]
            if not tool_messages:
                return {"role": "assistant", "content": None, "tool_calls": [{"id": "actual-tool-1", "type": "function",
                    "function": {"name": "retrieve_insurance_clause", "arguments": json.dumps({"query": "申请材料清单",
                        "productId": "TEACH-MED-01", "productVersion": "v1"})}}]}
            visible = json.loads(tool_messages[-1]["content"])
            self.assertEqual(set(visible), {"allowedSourceId", "productVersion", "answerInstructions"})
            output, question = server_retrievals[-1]
            self.assertTrue(question)
            self.assertEqual(visible["allowedSourceId"], output["allowedSourceId"])
            self.assertEqual(visible["productVersion"], "v1")
            self.assertEqual(visible["answerInstructions"], render_evidence_catalog(output["evidence"], question=question))
            self.assertTrue(all(row["sourceId"] == output["allowedSourceId"] and row["version"] == "v1"
                                for row in output["evidence"]))
            return {"role": "assistant", "content": json.dumps({"decision": "answer", "reason": "evidence", "relation": "rule",
                "evidence": [{"source": i, "quote": row["quote"]} for i, row in enumerate(output["evidence"], 1)]}, ensure_ascii=False)}

        with patch.object(ModelClient, "embed", embed), patch.object(ModelClient, "rerank", rerank), \
             patch.object(ModelClient, "chat_tools", chat), \
             patch("app.business.insurance_agent.model_tool_view", side_effect=capture_server_output), \
             patch("app.core.config.get_settings", return_value=routes.rag.settings), \
             patch.dict("os.environ", {"INSURANCE_CHECKPOINT_SCHEMA": self.schema or "insurance_agent"}):
            installed = self.client.post("/api/insurance/knowledge/import", headers=self.header)
            self.assertEqual(installed.status_code, 200, installed.text)
            thread, path, body = self.new_request()
            body["context"].update(productId="TEACH-MED-01", productVersion="v1", claimType="inpatient", live=True)
            response = self.client.post(path + "/messages/stream", headers=self.header, json=body)
            self.assertEqual(response.status_code, 200, response.text)
            parsed = events(response.text)
            result = next((data for name, data in parsed if name == "result"), None)
            self.assertIsNotNone(result, response.text)
            self.assertTrue(result["messages"][-1]["evidence"])
            self.assertIn("教学条款解释", result["messages"][-1]["content"])
            self.assertTrue(all(e["version"] == "v1" for e in result["messages"][-1]["evidence"]))
            self.assertEqual(calls["model"], 2)
            self.assertEqual(calls["rerank"], 1)
            self.assertGreater(calls["embed"], 0)
            self.assertTrue(any(name == "tool" and data.get("tool") == "retrieve_insurance_clause" for name, data in parsed))
            self.assertTrue(any(data.get("status") == "model_done" for _, data in parsed))
            self.assertTrue(any(data.get("status") == "validation_start" for _, data in parsed))
            before = dict(calls)
            duplicate = self.client.post(path + "/messages/stream", headers=self.header, json=body)
            self.assertEqual(duplicate.status_code, 200)
            self.assertEqual(calls, before)

    def test_chat_commit_crash_reuses_saved_consult_and_turn_without_graph_or_model(self):
        from app.business.insurance_chat import agent_context, compact_run
        user = self.client.get("/api/insurance/current-user", headers=self.header).json()
        for is_turn in (False, True):
            with self.subTest(turn=is_turn):
                thread, path, body = self.new_request()
                body["requestId"] = "saved-turn" if is_turn else "saved-consult"
                original = insurance.Ask.model_validate(body["context"])
                base_run = None
                if is_turn:
                    base_run = insurance.consult(insurance.Ask(question="先补产品信息"), user)
                ctx = agent_context(thread["id"], body["requestId"], user, base_run)
                if is_turn:
                    saved = insurance.turn(base_run["runId"], original.model_copy(update={"revision": base_run["revision"]}), user,
                                           agent_context=ctx)
                else:
                    saved = insurance.consult(original, user, agent_context=ctx)
                with Session.begin() as db:
                    row = db.execute(select(insurance_threads).where(insurance_threads.c.id == thread["id"])).mappings().one()
                    payload = json.loads(row["payload_json"])
                    payload.update(claimBoot="dead-process", claimAt=time.time(), run=compact_run(base_run) if base_run else None)
                    payload["requests"][body["requestId"]] = {"state": "running", "context": original.model_dump(),
                        "hash": hashlib.sha256(original.model_dump_json().encode()).hexdigest(),
                        "baseRun": compact_run(base_run) if base_run else None}
                    db.execute(update(insurance_threads).where(insurance_threads.c.id == thread["id"]).values(
                        busy=True, payload_json=json.dumps(payload)))
                    before = list(db.execute(select(insurance_runs.c.id, insurance_runs.c.revision)))
                interrupted = self.client.get(path, headers=self.header).json()
                with patch.object(insurance, "execute", side_effect=AssertionError("must not replay business execution")), \
                     patch("app.business.insurance_agent_bridge.insurance_checkpointer", side_effect=AssertionError("must not open graph")):
                    response = self.client.post(path + "/messages/" + body["requestId"] + "/resume", headers=self.header,
                        json={"revision": interrupted["revision"], "confirm": True})
                self.assertEqual(response.status_code, 200, response.text)
                result = next(data for name, data in events(response.text) if name == "result")
                self.assertEqual(result["run"]["runId"], saved["runId"])
                self.assertEqual(result["run"]["revision"], saved["revision"])
                self.assertEqual(len(result["messages"]), 2)
                with Session() as db:
                    self.assertEqual(list(db.execute(select(insurance_runs.c.id, insurance_runs.c.revision))), before)


class ChannelTests(unittest.TestCase):
    def test_backpressure_coalesces_metadata_and_preserves_terminal(self):
        channel = insurance_stream.EventChannel(capacity=2)
        for count in range(100):
            channel.emit("tool", {"tool": "retrieve_insurance_clause", "count": count, "rawAnswer": "secret"})
        self.assertEqual(channel.events.qsize(), 2)
        channel.terminal = ("result", {"answer": "validated"})
        channel.finished.set()
        async def collect():
            return "".join([chunk async for chunk in channel.stream()])
        output = asyncio.run(collect())
        self.assertIn('"answer":"validated"', output)
        self.assertNotIn("secret", output)
        self.assertEqual([name for name, _ in events(output)][-2:], ["result", "done"])

    def test_disconnect_does_not_cancel_worker_or_hold_slot(self):
        started, finish, completed = Event(), Event(), Event()
        def work(emit):
            started.set()
            emit("tool_start", {"tool": "retrieve_insurance_clause", "status": "started"})
            self.assertTrue(finish.wait(3))
            completed.set()
            return {"persisted": True}
        insurance_stream.reserve_worker()
        response = insurance_stream.response(work)
        self.assertTrue(started.wait(3))
        async def disconnect():
            iterator = response.body_iterator
            first = await anext(iterator)
            self.assertIn("accepted", first)
            self.assertFalse(completed.is_set())
            await iterator.aclose()
        asyncio.run(disconnect())
        finish.set()
        self.assertTrue(completed.wait(3))
        # The worker's finally releases the reserved capacity after persistence.
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            if insurance_stream._slots._value == insurance_stream.MAX_WORKERS:
                break
            time.sleep(0.01)
        self.assertEqual(insurance_stream._slots._value, insurance_stream.MAX_WORKERS)


class HttpTransportTests(unittest.TestCase):
    def test_socket_stream_flushes_before_completion_and_disconnect_persists_once(self):
        """Real Uvicorn TCP stream, JWT/CAS/history; provider is a gated local fixture."""
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            env = {**os.environ, "DATABASE_URL": "sqlite:///" + (folder / "business.db").as_posix(),
                   "RAG_MODE": "offline", "RAG_VECTOR_BACKEND": "json", "RAG_API_KEY": "", "DASHSCOPE_API_KEY": "",
                   "RAG_STORAGE_DIR": str(folder / "index"), "SSE_TRANSPORT_FIXTURE": "yes",
                   "SSE_TEST_GATE_DIR": str(folder), "APP_JWT_SECRET": "transport-fixture-secret-test-only"}
            root = Path(__file__).resolve().parents[1]
            with (folder / "server.log").open("w", encoding="utf-8") as log:
                process = subprocess.Popen([sys.executable, str(root / "tests/sse_transport_fixture.py"), str(port)],
                    cwd=root, env=env, stdout=log, stderr=log,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                try:
                    with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=10, trust_env=False) as client:
                        ready = False
                        deadline = time.monotonic() + 15
                        while time.monotonic() < deadline:
                            if process.poll() is not None:
                                self.fail("Fixture exited: " + (folder / "server.log").read_text(encoding="utf-8"))
                            try:
                                if client.get("/api/insurance/public-products").status_code == 200:
                                    ready = True
                                    break
                            except httpx.ConnectError:
                                pass
                            time.sleep(0.05)
                        self.assertTrue(ready, "fixture did not start")
                        auth = client.post("/api/auth/register", json={"username": "transport", "email": "transport@test.local", "password": "fixture-secret"})
                        self.assertEqual(auth.status_code, 200, auth.text)
                        headers = {"Authorization": "Bearer " + auth.json()["token"]}
                        thread = client.post("/api/insurance/threads", headers=headers, json={}).json()
                        path = "/api/insurance/threads/" + thread["id"]
                        body = {"revision": thread["revision"], "requestId": "socket-1", "context": {"question": "材料清单"}}
                        with client.stream("POST", path + "/messages/stream", headers=headers, json=body) as response:
                            self.assertEqual(response.status_code, 200)
                            self.assertEqual(response.headers["x-accel-buffering"], "no")
                            for line in response.iter_lines():
                                if line == "event: tool":
                                    break
                            # The worker waits on the release file. Receiving a
                            # tool event now proves actual flushing, not buffering
                            # a finished body then returning simulated events.
                            midflight = client.get(path, headers=headers).json()
                            self.assertTrue(midflight["busy"])
                            self.assertEqual(midflight["messages"], [])
                            self.assertEqual(client.post(path + "/messages", headers=headers,
                                json={**body, "requestId": "must-not-overlap"}).status_code, 409)
                            self.assertEqual(client.delete(path, headers=headers).status_code, 409)
                            other = client.post("/api/auth/register", json={"username": "foreign", "email": "foreign@test.local", "password": "fixture-secret"})
                            self.assertEqual(other.status_code, 200, other.text)
                            owner_id = client.get("/api/insurance/current-user", headers=headers).json()["id"]
                            foreign = {"Authorization": "Bearer " + other.json()["token"], "x-user-id": str(owner_id)}
                            self.assertEqual(client.post(path + "/messages/stream", headers=foreign, json=body).status_code, 404)
                            self.assertEqual(client.post(path + "/messages/socket-1/resume", headers=foreign,
                                json={"revision": thread["revision"], "confirm": True}).status_code, 404)
                        # Connection closed here; release the independent worker.
                        (folder / "release").write_text("continue", encoding="utf-8")
                        deadline = time.monotonic() + 5
                        while time.monotonic() < deadline:
                            saved = client.get(path, headers=headers).json()
                            if not saved["busy"]:
                                break
                            time.sleep(0.025)
                        self.assertFalse(saved["busy"])
                        self.assertEqual(saved["messages"][-1]["content"], "fixture-completed-1")
                        duplicate = client.post(path + "/messages/stream", headers=headers, json=body)
                        result = next(data for name, data in events(duplicate.text) if name == "result")
                        self.assertEqual(result["messages"][-1]["content"], "fixture-completed-1")
                        self.assertNotIn("event: tool", duplicate.text)
                finally:
                    (folder / "release").write_text("continue", encoding="utf-8")
                    try:
                        httpx.post(f"http://127.0.0.1:{port}/__fixture_shutdown", timeout=2, trust_env=False)
                    except httpx.HTTPError:
                        pass
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        if os.name == "nt":
                            # Windows venv launchers spawn a base-interpreter
                            # child; kill only this still-owned process tree.
                            subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                        else:
                            process.kill()
                        process.wait(timeout=5)


def load_tests(loader, tests, pattern):
    suite = unittest.TestSuite()
    for name in ("test_stream_progress_validated_result_and_cached_request",
                 "test_public_catalog_uses_sql_and_labels_historical_prices",
                 "test_failure_clears_busy_and_never_replays_same_request", "test_overload_preflight_does_not_claim",
                 "test_explicit_resume_requires_bound_original_context_and_safe_checkpoint",
                 "test_actual_graph_parent_retrieval_reranker_and_validation_over_sse",
                 "test_chat_commit_crash_reuses_saved_consult_and_turn_without_graph_or_model"):
        suite.addTest(StreamTests(name))
    suite.addTests(loader.loadTestsFromTestCase(ChannelTests))
    suite.addTests(loader.loadTestsFromTestCase(HttpTransportTests))
    return suite
