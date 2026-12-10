"""Tool choice, scope, bounded cost and process-crash recovery (zero cloud)."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
import uuid

from app.business.insurance_agent import (
    AgentLimitExceeded, AgentModelUnavailable, AgentProtocolError, AgentRecoveryRequired,
    TOOL_SCHEMAS, agent_checkpoint_key, inspect_agent_checkpoint, run_insurance_agent,
)
from app.business.insurance_checkpoint import open_checkpointer
from app.services.providers import ProviderError


DIGEST = hashlib.sha256(b"same trusted body").hexdigest()
IDENTITY = dict(owner_id=1, thread_id="thread-1", request_id="request-1",
                input_digest=DIGEST, product_id="TEACH-MED-01", product_version="v2")
FINAL = '{"decision":"answer","reason":"evidence","relation":"rule","evidence":[{"source":1,"quote":"规则原文"}]}'


def call(name="retrieve_insurance_clause", **arguments):
    if not arguments and name == "retrieve_insurance_clause":
        arguments = {"query": "材料", "productId": "TEACH-MED-01", "productVersion": "v2"}
    return {"role": "assistant", "content": None, "tool_calls": [
        {"id": "call-" + name, "type": "function", "function": {
            "name": name, "arguments": json.dumps(arguments, ensure_ascii=False)}}]}


class ScriptedClient:
    def __init__(self, replies):
        self.replies = list(replies)
        self.messages = []

    def chat_tools(self, messages, *, tools, tool_choice):
        self.messages.append(messages)
        assert tool_choice == "auto"
        assert {row["function"]["name"] for row in tools} == {
            "query_candidate_products", "retrieve_insurance_clause"}
        response = self.replies.pop(0)
        if isinstance(response, BaseException):
            raise response
        return response


def invoke(client, saver, tools, **kwargs):
    return run_insurance_agent(client, checkpointer=saver, tools=tools,
                               system_prompt="只根据工具证据返回JSON", user_prompt="材料",
                               **{**IDENTITY, **kwargs})


class InsuranceAgentTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.directory = Path(self.temp.name)
        self.manager = open_checkpointer("sqlite:///test.db", self.directory)
        self.saver = self.manager.__enter__()

    def tearDown(self):
        self.manager.__exit__(None, None, None)
        self.temp.cleanup()

    def test_model_chooses_candidate_then_retrieval_and_completed_replay_is_free(self):
        client = ScriptedClient([call("query_candidate_products", category="medical"),
                                 call(), {"role": "assistant", "content": FINAL}])
        actual = []
        tools = {
            "query_candidate_products": lambda args: actual.append(("candidate", args)) or {"products": ["TEACH-MED-01"]},
            "retrieve_insurance_clause": lambda args: actual.append(("retrieve", args)) or {"evidence": ["规则原文"]},
        }
        events = []
        result = invoke(client, self.saver, tools, emit=lambda kind, data: events.append((kind, data)))
        self.assertEqual(result["raw"], FINAL)
        self.assertEqual([row[0] for row in actual], ["candidate", "retrieve"])
        self.assertEqual(result["modelCalls"], 3)
        self.assertEqual(result["toolCalls"], 2)
        self.assertEqual(result["lastRetrieval"], {"evidence": ["规则原文"]})
        self.assertTrue(any(kind == "tool_start" for kind, data in events))
        self.assertTrue(all("raw" not in data for kind, data in events))
        self.assertIn("tool", [m["role"] for m in client.messages[-1]])
        result2 = invoke(client, self.saver, tools)
        self.assertTrue(result2["resumed"])
        self.assertEqual(len(client.messages), 3)
        self.assertEqual(len(actual), 2)

    def test_out_of_scope_and_unknown_arguments_never_execute_callback(self):
        for index, reply in enumerate([
            call(query="材料", productId="OTHER", productVersion="v2"),
            call(query="材料", productId="TEACH-MED-01", productVersion="v1"),
            call("erase_all"),
            call("query_candidate_products", owner_id=2),
        ]):
            client = ScriptedClient([reply, {"content": FINAL}])
            actual = []
            with self.assertRaises(AgentProtocolError):
                invoke(client, self.saver, {"retrieve_insurance_clause": lambda a: actual.append(a)},
                       request_id="invalid-" + str(index))
            self.assertEqual(actual, [])
            error = json.loads(client.messages[-1][-1]["content"])
            self.assertEqual(error["error"], "invalid_or_out_of_scope_arguments")

    def test_bound_final_without_retrieval_blocked_including_refusal(self):
        raw = '{"decision":"refuse","reason":"insufficient","evidence":[]}'
        with self.assertRaises(AgentProtocolError) as raised:
            invoke(ScriptedClient([{"content": raw}]), self.saver, {})
        self.assertEqual(raised.exception.raw, raw)
        self.assertIn("retrieval_required", str(raised.exception))

    def test_unbound_candidate_query_is_supported(self):
        client = ScriptedClient([call("query_candidate_products"), {"content": "请选择产品和版本。"}])
        result = invoke(client, self.saver, {"query_candidate_products": lambda _: {"products": []}},
                        product_id=None, product_version=None)
        self.assertEqual(result["toolCalls"], 1)

    def test_model_catalog_schema_has_one_canonical_filter_form_with_nullable_budget(self):
        parameters = TOOL_SCHEMAS[0]["function"]["parameters"]
        self.assertEqual(set(parameters["properties"]), {"categories", "premium_min", "limit_per_category"})
        self.assertEqual(parameters["properties"]["premium_min"]["type"], ["number", "null"])
        self.assertEqual(parameters["required"], ["categories"])
        # Old persisted callers remain accepted server-side; aliases are simply
        # absent from new model schemas to avoid contradictory auto-filled args.
        client = ScriptedClient([call("query_candidate_products", category="medical", limit=2), {"content": "目录"}])
        actual = []
        invoke(client, self.saver, {"query_candidate_products": lambda args: actual.append(args) or {"products": []}},
               product_id=None, product_version=None)
        self.assertEqual(actual, [{"category": "medical", "limit": 2}])

    def test_latest_retrieval_owns_numbered_directory(self):
        client = ScriptedClient([call(), call(), {"content": FINAL}])
        results = [{"evidence": ["old"]}, {"evidence": ["new"]}]
        result = invoke(client, self.saver, {"retrieve_insurance_clause": lambda _: results.pop(0)})
        self.assertEqual(result["lastRetrieval"], {"evidence": ["new"]})

    def test_model_and_tool_caps_survive_resume(self):
        client = ScriptedClient([call(), call(), call()])
        tools = {"retrieve_insurance_clause": lambda _: {"evidence": ["原文"]}}
        with self.assertRaises(AgentLimitExceeded):
            invoke(client, self.saver, tools, max_model_calls=2)
        self.assertEqual(len(client.messages), 2)
        with self.assertRaises(AgentLimitExceeded):
            invoke(client, self.saver, tools, max_model_calls=2)
        self.assertEqual(len(client.messages), 2)

    def test_provider_error_checkpoint_is_uncertain_and_not_automatically_reissued(self):
        client = ScriptedClient([TimeoutError("fixture timeout")])
        with self.assertRaises(TimeoutError):
            invoke(client, self.saver, {})
        status = inspect_agent_checkpoint(self.saver, **IDENTITY)
        self.assertFalse(status["resumable"])
        self.assertEqual(status["reason"], "uncertain_model_outcome")
        with self.assertRaises(AgentRecoveryRequired):
            invoke(client, self.saver, {})
        self.assertEqual(len(client.messages), 1)

    def test_model_provider_error_is_distinct_from_retrieval_error(self):
        client = ScriptedClient([ProviderError("fixture timeout")])
        with self.assertRaises(AgentModelUnavailable):
            invoke(client, self.saver, {})
        self.assertEqual(inspect_agent_checkpoint(self.saver, **IDENTITY)["reason"], "uncertain_model_outcome")

    def test_owner_input_and_version_each_have_distinct_checkpoint(self):
        original = agent_checkpoint_key(**IDENTITY)
        variants = [dict(owner_id=2), dict(thread_id="another"), dict(request_id="another"),
                    dict(input_digest=hashlib.sha256(b"corrected").hexdigest()), dict(product_version="v1")]
        self.assertEqual(len({original, *(agent_checkpoint_key(**{**IDENTITY, **v}) for v in variants)}), 6)
        self.assertFalse(inspect_agent_checkpoint(self.saver, **{**IDENTITY, "owner_id": 2})["exists"])

    def test_free_catalog_tool_failure_resumes_without_repeating_completed_model(self):
        client = ScriptedClient([call("query_candidate_products"), {"content": "请选择产品。"}])
        unbound = {"product_id": None, "product_version": None}
        with self.assertRaises(ConnectionError):
            invoke(client, self.saver, {"query_candidate_products": lambda _: (_ for _ in ()).throw(ConnectionError())}, **unbound)
        self.assertTrue(inspect_agent_checkpoint(self.saver, **{**IDENTITY, **unbound})["resumable"])
        result = invoke(client, self.saver, {"query_candidate_products": lambda _: {"products": []}}, **unbound)
        self.assertEqual(len(client.messages), 2)
        self.assertEqual(result["modelCalls"], 2)
        self.assertEqual(result["toolCalls"], 1)

    def test_failed_paid_retrieval_is_uncertain_and_cannot_resume_automatically(self):
        client = ScriptedClient([call()])
        with self.assertRaises(ConnectionError):
            invoke(client, self.saver, {"retrieve_insurance_clause": lambda _: (_ for _ in ()).throw(ConnectionError())})
        status = inspect_agent_checkpoint(self.saver, **IDENTITY)
        self.assertFalse(status["resumable"])
        self.assertEqual(status["reason"], "uncertain_retrieval_outcome")
        with self.assertRaises(AgentRecoveryRequired):
            invoke(client, self.saver, {})
        self.assertEqual(len(client.messages), 1)


CHILD = r'''
import json, os, sys, time
from pathlib import Path
from app.business.insurance_agent import run_insurance_agent
from app.business.insurance_checkpoint import open_checkpointer
directory = Path(sys.argv[1])
kind = sys.argv[2]
class Client:
    def chat_tools(self, messages, **kwargs):
        path = directory / "model-calls.txt"
        count = len(path.read_text().splitlines()) + 1 if path.exists() else 1
        with path.open("a") as out: out.write(str(count) + "\n")
        if kind == "model":
            (directory / "ready").write_text("ready")
            time.sleep(60)
        if count == 1:
            return {"role":"assistant","content":None,"tool_calls":[{"id":"one","type":"function","function":{"name":"retrieve_insurance_clause","arguments":json.dumps({"query":"materials","productId":"TEACH-MED-01","productVersion":"v2"})}}]}
        return {"role":"assistant","content":'{"decision":"refuse","reason":"insufficient","evidence":[]}'}
def retrieve(args):
    if kind == "retrieval":
        (directory / "ready").write_text("ready")
        time.sleep(60)
    return {"evidence":["saved clause"]}
def emit(kind_name, data):
    if kind_name == "tool_checkpointed" and kind == "committed":
        (directory / "ready").write_text("ready")
        time.sleep(60)
with open_checkpointer(os.getenv("AGENT_TEST_DB_URL", "sqlite:///test.db"), directory, schema=os.getenv("AGENT_TEST_SCHEMA", "insurance_agent")) as saver:
    run_insurance_agent(Client(), owner_id=1,thread_id="thread-1",request_id="request-1",input_digest="DIGEST",product_id="TEACH-MED-01",product_version="v2",system_prompt="fixture",user_prompt="fixture",tools={"retrieve_insurance_clause":retrieve},checkpointer=saver,emit=emit)
'''.replace("DIGEST", DIGEST)


class InsuranceAgentProcessRecoveryTests(unittest.TestCase):
    database_url = "sqlite:///test.db"
    schema = "insurance_agent"

    def saver_for(self, directory):
        return open_checkpointer(self.database_url, directory, schema=self.schema)

    def crash_child(self, directory, kind):
        script = directory / "crash_fixture.py"
        script.write_text(CHILD, encoding="utf-8")
        env = dict(os.environ)
        env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
        env["AGENT_TEST_DB_URL"] = self.database_url
        env["AGENT_TEST_SCHEMA"] = self.schema
        process = subprocess.Popen([sys.executable, str(script), str(directory), kind], env=env,
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            deadline = time.monotonic() + 15
            while not (directory / "ready").exists() and time.monotonic() < deadline:
                if process.poll() is not None:
                    self.fail(process.communicate()[1].decode(errors="replace"))
                time.sleep(0.03)
            self.assertTrue((directory / "ready").exists(), "Child failed to reach crash boundary")
        finally:
            process.kill()
            process.communicate(timeout=5)

    def test_killed_process_resumes_committed_tool_result_without_repeated_paid_nodes(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            self.crash_child(directory, "committed")
            client = ScriptedClient([{"content": FINAL}])
            with self.saver_for(directory) as saver:
                status = inspect_agent_checkpoint(saver, **IDENTITY)
                self.assertEqual(status["next"], ["after_tool"])
                self.assertTrue(status["resumable"])
                def forbidden_retrieval(_):
                    self.fail("Completed paid retrieval must not repeat")
                result = invoke(client, saver, {"retrieve_insurance_clause": forbidden_retrieval})
                self.assertTrue(result["resumed"])
                self.assertEqual(result["modelCalls"], 2)
                self.assertEqual(len(client.messages), 1)
                self.assertEqual((directory / "model-calls.txt").read_text().splitlines(), ["1"])

    def test_killed_during_paid_retrieval_is_detected_and_does_not_reissue(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            self.crash_child(directory, "retrieval")
            client = ScriptedClient([])
            with self.saver_for(directory) as saver:
                self.assertEqual(inspect_agent_checkpoint(saver, **IDENTITY)["reason"], "uncertain_retrieval_outcome")
                with self.assertRaises(AgentRecoveryRequired):
                    invoke(client, saver, {})
                self.assertEqual(client.messages, [])

    def test_killed_during_paid_call_is_detected_and_does_not_reissue(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            self.crash_child(directory, "model")
            client = ScriptedClient([])
            with self.saver_for(directory) as saver:
                self.assertEqual(inspect_agent_checkpoint(saver, **IDENTITY)["reason"], "uncertain_model_outcome")
                with self.assertRaises(AgentRecoveryRequired):
                    invoke(client, saver, {})
                self.assertEqual(client.messages, [])


@unittest.skipUnless(os.getenv("TEST_DATABASE_URL", "").startswith("postgresql"), "Optional isolated PostgreSQL test database")
class InsuranceAgentPostgresProcessRecoveryTests(InsuranceAgentProcessRecoveryTests):
    def setUp(self):
        from sqlalchemy.engine import make_url

        self.database_url = os.environ["TEST_DATABASE_URL"]
        parsed = make_url(self.database_url)
        if not (parsed.database or "").endswith("_test"):
            self.fail("TEST_DATABASE_URL must name a database ending in _test")
        self.schema = "agent_test_" + uuid.uuid4().hex

    def tearDown(self):
        import psycopg
        from psycopg import sql

        # Only this test's generated schema is removed, never public tables.
        if not self.schema.startswith("agent_test_") or len(self.schema) != 43:
            self.fail("Unsafe cleanup schema")
        with psycopg.connect(self.database_url.replace("postgresql+psycopg://", "postgresql://", 1), autocommit=True) as db:
            db.execute(sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(self.schema)))


if __name__ == "__main__":
    unittest.main()
