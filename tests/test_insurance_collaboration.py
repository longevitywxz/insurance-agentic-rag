"""Independent clause review and durable cross-role costs, with local scripted models."""

import io
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from urllib.error import HTTPError

from sqlalchemy import create_engine, select, update
from test_business import BusinessTests
from test_insurance_agent import IDENTITY, call
from test_insurance_stream import events

from app.business.insurance_agent import (
    AgentLimitExceeded,
    AgentModelUnavailable,
    AgentProtocolError,
    AgentRecoveryRequired,
    agent_checkpoint_key,
    inspect_agent_checkpoint,
    run_insurance_agent,
)
from app.business.insurance_agent_usage import UsageLedger, UsageLimit, usage_table
from app.business.insurance_checkpoint import open_checkpointer
from app.business.insurance_collaboration_graph import assess_candidate
from app.services.providers import ModelClient, ProviderError

QUOTE = "完整教学规则原文。"
FINAL = json.dumps(
    {
        "decision": "answer",
        "reason": "evidence",
        "relation": "rule",
        "evidence": [{"source": 1, "quote": QUOTE}],
    },
    ensure_ascii=False,
)
BOUND = {**IDENTITY, "coordination": "collaborative", "allowed_source_id": "doc-v2"}


def evidence(quote=QUOTE):
    return {
        "allowedSourceId": "doc-v2",
        "productVersion": "v2",
        "evidence": [
            {"sourceId": "doc-v2", "version": "v2", "quote": quote, "chunkId": "c1"}
        ],
    }


def review(verdict="ACCEPT", issues=None, questions=None):
    return {
        "role": "assistant",
        "content": json.dumps(
            {
                "verdict": verdict,
                "reason": "独立核验意见。",
                "issues": issues or [],
                "questions": questions or [],
            },
            ensure_ascii=False,
        ),
    }


class Script:
    def __init__(self, *values):
        self.values, self.messages, self.tools = list(values), [], []

    def chat_tools(self, messages, *, tools, tool_choice):
        self.messages.append(deepcopy(messages))
        self.tools.append(deepcopy(tools))
        value = self.values.pop(0)
        if isinstance(value, Exception):
            raise value
        return deepcopy(value)


class InsuranceCollaborationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.engine = create_engine("sqlite:///" + str(self.folder / "usage.sqlite"))
        self.addCleanup(self.engine.dispose)
        self.cm = open_checkpointer("sqlite:///isolated.db", self.folder)
        self.saver = self.cm.__enter__()
        self.addCleanup(self.cm.__exit__, None, None, None)

    def invoke(self, advisor, verifier, callback=None, *, usage=None, **kwargs):
        review_question = kwargs.pop("review_question", "请解释本版本规则")
        review_statements = kwargs.pop(
            "review_statements", {"institution": "用户未核实声明"}
        )
        args = {**BOUND, **kwargs}
        usage = usage or UsageLedger(
            self.engine, agent_checkpoint_key(**{k: args[k] for k in BOUND})
        )
        return run_insurance_agent(
            advisor,
            review_client=verifier,
            usage=usage,
            tools={"retrieve_insurance_clause": callback or (lambda args: evidence())},
            checkpointer=self.saver,
            system_prompt="原始证据合同",
            user_prompt="原始用户输入",
            review_question=review_question,
            review_statements=review_statements,
            max_model_calls=8,
            max_tool_calls=8,
            **args,
        )

    def test_independent_review_and_completed_resume_make_no_extra_calls(self):
        advisor, verifier = Script(call(), {"content": FINAL}), Script(review())
        result = self.invoke(advisor, verifier)
        self.assertEqual(result["raw"], FINAL)
        self.assertEqual((result["modelCalls"], result["toolCalls"]), (3, 1))
        metadata = result["collaboration"]
        self.assertEqual(metadata["review"]["verdict"], "ACCEPT")
        self.assertEqual(
            metadata["budget"]["providerRequests"], 0
        )  # Explicit local scripts.
        self.assertEqual(
            [(r["modelCalls"], r["toolCalls"]) for r in metadata["roles"]],
            [(2, 1), (1, 0)],
        )
        first = verifier.messages[0]
        self.assertEqual([m["role"] for m in first], ["system", "user"])
        package = json.loads(first[1]["content"])
        self.assertEqual(package["question"], "请解释本版本规则")
        self.assertEqual(package["rawCandidate"], FINAL)
        self.assertNotIn("messages", package)
        self.assertEqual(
            {t["function"]["name"] for t in verifier.tools[0]},
            {"retrieve_insurance_clause", "finish_clause_review"},
        )
        again = self.invoke(advisor, verifier)
        self.assertTrue(again["resumed"])
        self.assertEqual(again["collaboration"], metadata)
        self.assertEqual((len(advisor.messages), len(verifier.messages)), (2, 1))

    def test_verifier_can_supplement_without_replacing_advisor_source_numbers(self):
        outputs = [evidence(), evidence("只属于核验补检的另一段原文。")]
        advisor, verifier = (
            Script(call(), {"content": FINAL}),
            Script(
                call(query="核实例外", productId="TEACH-MED-01", productVersion="v2"),
                review(),
            ),
        )
        result = self.invoke(advisor, verifier, lambda args: outputs.pop(0))
        self.assertEqual(result["lastRetrieval"], evidence())
        self.assertEqual(result["raw"], FINAL)
        self.assertEqual(result["modelCalls"], 4)
        self.assertIn("只属于核验补检", verifier.messages[-1][-1]["content"])
        self.assertNotIn("只属于核验补检", str(advisor.messages))

    def test_actionable_revision_requires_new_advisor_retrieval_and_second_review(self):
        advisor = Script(call(), {"content": FINAL}, call(), {"content": FINAL})
        verifier = Script(review("REVISE", ["请补检当前问题的限定条款。"]), review())
        result = self.invoke(advisor, verifier)
        self.assertEqual(result["collaboration"]["returnCount"], 1)
        self.assertEqual(result["collaboration"]["review"]["rounds"], 2)
        self.assertEqual((result["modelCalls"], result["toolCalls"]), (6, 2))
        self.assertTrue(
            any(
                m["role"] == "system" and "协调者转交" in m["content"]
                for m in advisor.messages[2]
            )
        )
        self.assertEqual(len(result["collaboration"]["candidateHistory"]), 2)
        self.assertEqual(
            [h["from"] for h in result["collaboration"]["handoffs"]],
            ["advisor", "verifier", "advisor"],
        )

    def test_after_revision_cannot_reuse_old_retrieval(self):
        advisor = Script(call(), {"content": FINAL}, {"content": FINAL})
        verifier = Script(review("REVISE", ["请重新检索必要条件。 "]))
        with self.assertRaisesRegex(AgentProtocolError, "重新检索"):
            self.invoke(advisor, verifier)

    def test_only_one_return_then_handoff_retains_original_reason(self):
        advisor = Script(call(), {"content": FINAL}, call(), {"content": FINAL})
        verifier = Script(
            review("REVISE", ["缺必要条件。"]), review("REVISE", ["仍缺必要限定。 "])
        )
        result = self.invoke(advisor, verifier)
        self.assertEqual(result["collaboration"]["review"]["verdict"], "HANDOFF")
        self.assertEqual(result["collaboration"]["review"]["previousVerdict"], "REVISE")
        self.assertEqual(
            result["collaboration"]["review"]["issues"], ["仍缺必要限定。 "]
        )
        self.assertEqual(result["collaboration"]["returnCount"], 1)

    def test_refusal_is_also_reviewed_without_manufacturing_an_answer(self):
        refusal = '{"decision":"refuse","reason":"insufficient","evidence":[]}'
        result = self.invoke(Script(call(), {"content": refusal}), Script(review()))
        self.assertEqual(result["raw"], refusal)
        self.assertEqual(result["collaboration"]["review"]["verdict"], "ACCEPT")

    def test_program_assessment_rejects_self_claims_and_wrong_scope(self):
        base = {
            "scope": {"allowedSourceId": "doc-v2", "productVersion": "v2"},
            "last_retrieval": evidence(),
            "raw": FINAL,
        }
        assessed = assess_candidate(base)
        self.assertEqual(assessed["status"], "answered")
        self.assertEqual(assessed["computedBy"], "program")
        self.assertEqual(assessed["parsedCandidate"]["decision"], "answer")
        forged = json.loads(FINAL)
        forged["candidateValidation"] = {"status": "answered", "computedBy": "program"}
        wrong_version = deepcopy(base)
        wrong_version["last_retrieval"]["evidence"][0]["version"] = "v1"
        for bad in (
            {**base, "raw": json.dumps(forged)},
            {**base, "raw": FINAL.replace(QUOTE, "伪造的、从未检索到的规则。")},
            wrong_version,
        ):
            with self.subTest(raw=bad["raw"]):
                self.assertEqual(
                    assess_candidate(bad),
                    {
                        "computedBy": "program",
                        "status": "invalid",
                        "parsedCandidate": None,
                    },
                )

    def test_captured_rule_explanation_and_refusal_have_distinct_handoff_statuses(self):
        fixture = json.loads(
            (
                Path(__file__).parent / "fixtures/insurance_review_responsibility.json"
            ).read_text(encoding="utf-8")
        )
        for captured in fixture["cases"]:
            ctx = captured["context"]
            output = {
                "allowedSourceId": captured["sourceId"],
                "productVersion": ctx["productVersion"],
                "evidence": captured["evidence"],
            }
            # A scripted ACCEPT checks plumbing only; the new prompt's semantic
            # effect must be checked separately using a fresh paid run.
            for outcome in (
                review(),
                {"content": json.dumps(captured["originalReview"])},
            ):
                expected = json.loads(outcome["content"])["verdict"]
                with self.subTest(case=captured["id"], verdict=expected):
                    verifier = Script(outcome)
                    result = self.invoke(
                        Script(
                            call(
                                query=ctx["question"],
                                productId=ctx["productId"],
                                productVersion=ctx["productVersion"],
                            ),
                            {"content": captured["rawCandidate"]},
                        ),
                        verifier,
                        lambda args, value=output: deepcopy(value),
                        request_id=captured["id"] + expected,
                        product_version=ctx["productVersion"],
                        allowed_source_id=captured["sourceId"],
                        review_question=ctx["question"],
                        review_statements=ctx["statements"],
                    )
                    package = json.loads(verifier.messages[0][1]["content"])
                    validation = package["candidateValidation"]
                    self.assertEqual(package["question"], ctx["question"])
                    self.assertEqual(package["statements"], ctx["statements"])
                    self.assertEqual(validation["computedBy"], "program")
                    self.assertEqual(
                        validation["status"],
                        "answered" if captured["id"] == "E32" else "model_refusal",
                    )
                    self.assertEqual(
                        validation["parsedCandidate"]["decision"],
                        "answer" if captured["id"] == "E32" else "refuse",
                    )
                    self.assertFalse(
                        package["clarificationScope"]["privateDocumentUploadSupported"]
                    )
                    self.assertFalse(
                        package["clarificationScope"]["claimApprovalSupported"]
                    )
                    self.assertNotIn(
                        "password", package["clarificationScope"]["availableFields"]
                    )
                    self.assertEqual(result["raw"], captured["rawCandidate"])
                    # Old ASK/HANDOFF stays visible: no programmatic false pass.
                    self.assertEqual(
                        result["collaboration"]["review"]["verdict"], expected
                    )

    def test_bad_quote_cannot_be_accepted_by_a_second_model(self):
        forged = FINAL.replace(QUOTE, "完全不在原文中的伪造条款。")
        with self.assertRaisesRegex(AgentProtocolError, "不能绕过"):
            self.invoke(Script(call(), {"content": forged}), Script(review()))

    def test_review_scope_rejects_other_version_and_write_without_callback(self):
        for name, arguments in (
            (
                "retrieve_insurance_clause",
                {"query": "材料", "productId": "TEACH-MED-01", "productVersion": "v1"},
            ),
            ("save_answer", {}),
            ("query_candidate_products", {}),
        ):
            with self.subTest(name=name):
                actual = []
                verifier = Script(call(name, **arguments), review("HANDOFF"))
                result = self.invoke(
                    Script(call(), {"content": FINAL}),
                    verifier,
                    lambda a, actual=actual: actual.append(a) or evidence(),
                    request_id=name,
                )
                self.assertEqual(len(actual), 1)
                self.assertIn(
                    "invalid_or_out_of_scope_arguments",
                    verifier.messages[-1][-1]["content"],
                )
                self.assertEqual(
                    result["collaboration"]["review"]["verdict"], "HANDOFF"
                )

    def test_cross_source_result_is_rejected_before_review(self):
        output = evidence()
        output["evidence"][0]["sourceId"] = "other-account-document"
        verifier = Script(review())
        with self.assertRaisesRegex(AgentProtocolError, "来源或版本"):
            self.invoke(Script(call()), verifier, lambda a: output)
        self.assertEqual(verifier.messages, [])

    def test_global_chat_limit_survives_return_and_reopen(self):
        usage = UsageLedger(self.engine, agent_checkpoint_key(**BOUND), max_chat=3)
        advisor, verifier = (
            Script(call(), {"content": FINAL}),
            Script(review("REVISE", ["请修正。 "])),
        )
        for _ in range(2):
            with self.assertRaises(AgentLimitExceeded):
                self.invoke(advisor, verifier, usage=usage)
        self.assertEqual(usage.snapshot()["counts"]["chatCalls"], 3)
        self.assertEqual((len(advisor.messages), len(verifier.messages)), (2, 1))

    def test_uncertain_review_model_and_retrieval_never_replay(self):
        advisor, verifier = (
            Script(call(), {"content": FINAL}),
            Script(ProviderError("fixture")),
        )
        with self.assertRaises(AgentModelUnavailable):
            self.invoke(advisor, verifier)
        self.assertEqual(
            inspect_agent_checkpoint(self.saver, **BOUND)["reason"],
            "uncertain_model_outcome",
        )
        with self.assertRaises(AgentRecoveryRequired):
            self.invoke(advisor, verifier)
        self.assertEqual(len(verifier.messages), 1)
        calls = []

        def failed_second(args):
            calls.append(args)
            if len(calls) > 1:
                raise ConnectionError("fixture paid retrieval uncertainty")
            return evidence()

        identity = {**BOUND, "request_id": "review-retrieval"}
        advisor, verifier = Script(call(), {"content": FINAL}), Script(call())
        with self.assertRaises(ConnectionError):
            self.invoke(
                advisor, verifier, failed_second, request_id=identity["request_id"]
            )
        self.assertEqual(
            inspect_agent_checkpoint(self.saver, **identity)["reason"],
            "uncertain_retrieval_outcome",
        )
        with self.assertRaises(AgentRecoveryRequired):
            self.invoke(
                advisor, verifier, failed_second, request_id=identity["request_id"]
            )
        self.assertEqual(len(calls), 2)

    def test_single_and_other_owner_version_source_have_distinct_checkpoints(self):
        keys = {agent_checkpoint_key(**BOUND), agent_checkpoint_key(**IDENTITY)}
        keys.update(
            agent_checkpoint_key(**{**BOUND, **v})
            for v in (
                {"owner_id": 2},
                {"product_version": "v1"},
                {"allowed_source_id": "other-doc"},
            )
        )
        self.assertEqual(len(keys), 5)

    def model_client(self):
        return ModelClient(
            SimpleNamespace(
                api_key="explicit-fake-key",
                max_attempts=3,
                timeout=60,
                model_proxy="",
                storage_dir=self.folder,
                mode="live",
                embedding_model="fake-embedding",
                base_url="https://example.invalid/v1",
                llm_model="fake-qwen",
                rerank_model="fake-rerank",
                rerank_url="https://example.invalid/text-rerank",
            )
        )

    def test_nested_embedding_batches_and_rerank_are_counted_before_local_transport(
        self,
    ):
        client = self.model_client()
        requests = []

        class Response(io.BytesIO):
            status = 200

        def transport(request, **kwargs):
            payload = json.loads(request.data)
            requests.append(request.full_url)
            if request.full_url.endswith("completions"):
                verifier = any(
                    t["function"]["name"] == "finish_clause_review"
                    for t in payload["tools"]
                )
                message = (
                    review()
                    if verifier
                    else (
                        {"content": FINAL, "role": "assistant"}
                        if any(m["role"] == "tool" for m in payload["messages"])
                        else call()
                    )
                )
                result = {"choices": [{"message": message}]}
            elif request.full_url.endswith("embeddings"):
                result = {
                    "data": [
                        {"index": i, "embedding": [1, 0]}
                        for i, _ in enumerate(payload["input"])
                    ]
                }
            else:
                result = {"output": {"results": [{"index": 0, "relevance_score": 1}]}}
            return Response(json.dumps(result).encode())

        def retrieve(args):
            client.embed(["原文"] * 11)  # Actual adapter splits into two HTTP requests.
            client.rerank("材料", [QUOTE])
            return evidence()

        with patch("app.services.providers.urlopen", side_effect=transport):
            result = self.invoke(client, client, retrieve)
        counts = result["collaboration"]["budget"]
        self.assertEqual(
            (
                counts["chatCalls"],
                counts["chatRequests"],
                counts["embeddingRequests"],
                counts["rerankRequests"],
                counts["providerRequests"],
            ),
            (3, 3, 2, 1, 6),
        )
        self.assertEqual(len(requests), 6)

    def test_failed_embedding_counts_once_and_is_not_retried(self):
        client = self.model_client()

        def retrieve(args):
            client.embed(["原文"])
            return evidence()

        failure = HTTPError(
            "https://example.invalid/embeddings", 503, "fixture", {}, None
        )
        with (
            patch("app.services.providers.urlopen", side_effect=failure) as transport,
            self.assertRaises(ProviderError),
        ):
            self.invoke(Script(call()), Script(), retrieve)
        self.assertEqual(transport.call_count, 1)
        saved = UsageLedger(self.engine, agent_checkpoint_key(**BOUND)).snapshot()
        self.assertEqual(saved["counts"]["embeddingRequests"], 1)
        self.assertEqual(saved["counts"]["providerRequests"], 1)

    def test_embedding_cap_blocks_the_next_batch_before_transport(self):
        client = self.model_client()
        usage = UsageLedger(self.engine, agent_checkpoint_key(**BOUND), max_embedding=1)

        class Response(io.BytesIO):
            status = 200

        payload = json.dumps(
            {"data": [{"index": i, "embedding": [1, 0]} for i in range(10)]}
        ).encode()
        with (
            patch(
                "app.services.providers.urlopen", return_value=Response(payload)
            ) as transport,
            self.assertRaises(AgentLimitExceeded),
        ):
            self.invoke(
                Script(call()),
                Script(),
                lambda args: client.embed(["原文"] * 11),
                usage=usage,
            )
        self.assertEqual(transport.call_count, 1)
        self.assertEqual(usage.snapshot()["counts"]["embeddingRequests"], 1)

    def test_usage_is_durable_and_limits_cannot_be_reset(self):
        key = "unique-budget-fixture"
        first = UsageLedger(self.engine, key, max_chat=1)
        first.reserve("chatCalls", "advisor")
        reopened = UsageLedger(self.engine, key, max_chat=1)
        with self.assertRaises(UsageLimit):
            reopened.reserve("chatCalls", "verifier")
        with self.assertRaises(UsageLimit):
            UsageLedger(self.engine, key, max_chat=2)

    def test_tool_limit_is_shared_with_verifier_before_callback(self):
        usage = UsageLedger(self.engine, agent_checkpoint_key(**BOUND), max_tools=1)
        executed = []
        # With no search budget left, the request now forces finish. A provider
        # that ignores it is rejected before even reserving another tool call.
        with self.assertRaisesRegex(AgentProtocolError, "最后一轮"):
            self.invoke(
                Script(call(), {"content": FINAL}),
                Script(call()),
                lambda args: executed.append(args) or evidence(),
                usage=usage,
            )
        self.assertEqual(len(executed), 1)
        self.assertEqual(usage.snapshot()["counts"]["toolCalls"], 1)

    def test_late_verifier_response_is_not_accepted(self):
        engine = self.engine

        class ExpiringVerifier(Script):
            def chat_tools(self, *args, **kwargs):
                output = super().chat_tools(*args, **kwargs)
                with engine.begin() as connection:
                    row = connection.execute(select(usage_table)).mappings().one()
                    payload = json.loads(row["payload_json"])
                    payload["expiresAt"] = 0
                    connection.execute(
                        update(usage_table).values(payload_json=json.dumps(payload))
                    )
                return output

        with self.assertRaises(AgentLimitExceeded):
            self.invoke(Script(call(), {"content": FINAL}), ExpiringVerifier(review()))

    def test_invalid_review_schema_is_bounded(self):
        verifier = Script(review("ACCEPT", ["不能带未解决问题。"]))
        with self.assertRaises(AgentProtocolError):
            self.invoke(Script(call(), {"content": FINAL}), verifier)
        self.assertEqual(len(verifier.messages), 1)

    def test_invalid_tool_id_and_message_body_have_explicit_protocol_errors(self):
        for index in range(2):
            malformed = call()
            if index == 0:
                malformed["tool_calls"][0]["id"] = []
            else:
                malformed["content"] = ["unrequested multipart body"]
            with self.subTest(case=index), self.assertRaises(AgentProtocolError):
                self.invoke(
                    Script(malformed), Script(), request_id="malformed-" + str(index)
                )

    def test_concurrent_reservations_never_exceed_shared_cap(self):
        ledger = UsageLedger(self.engine, "concurrent-reservation", max_embedding=4)

        def attempt(_):
            try:
                ledger.reserve("embeddingRequests", "advisor")
                return True
            except UsageLimit:
                return False

        with ThreadPoolExecutor(max_workers=4) as pool:
            accepted = list(pool.map(attempt, range(12)))
        self.assertEqual(sum(accepted), 4)
        self.assertEqual(ledger.snapshot()["counts"]["embeddingRequests"], 4)


class InsuranceCollaborationAPITests(BusinessTests):
    @contextmanager
    def models(self, decisions=None, bad_quote=False):
        from app.business import routes
        from app.business.insurance_model_view import model_tool_view
        from app.services.answer_contract import render_evidence_catalog

        rag = routes.rag
        rag.settings.mode = "live"
        rag.settings.vector_backend = "json"
        rag.settings.insurance_coordination_mode = "collaborative"
        rag.index_store.milvus = None
        responses = list(decisions or [review()])
        calls = {"advisor": 0, "verifier": 0, "embed": 0, "rerank": 0}
        server_retrievals = []

        def capture_server_output(name, output, **kwargs):
            # Fixtures select from the actual server receipt, never metadata
            # which deliberately is not part of the model message anymore.
            if name == "retrieve_insurance_clause" and "error" not in output:
                server_retrievals.append((deepcopy(output), kwargs.get("question")))
            return model_tool_view(name, output, **kwargs)

        def embed(_self, texts):
            calls["embed"] += 1
            return [[1.0, 0.0] for _ in texts]

        def rerank(_self, question, documents):
            calls["rerank"] += 1
            return [(i, float(len(documents) - i)) for i in range(len(documents))]

        def chat(_self, messages, **kwargs):
            is_review = any(
                t["function"]["name"] == "finish_clause_review" for t in kwargs["tools"]
            )
            calls["verifier" if is_review else "advisor"] += 1
            if is_review:
                self.assertEqual([m["role"] for m in messages], ["system", "user"])
                package = json.loads(messages[1]["content"])
                self.assertNotIn("evidence", package)
                self.assertIsInstance(package["advisorEvidenceCatalog"], str)
                self.assertTrue(package["advisorEvidenceCatalog"])
                self.assertEqual(package["candidateValidation"]["computedBy"], "program")
                self.assertNotIn("selectedUnits", package["candidateValidation"]["parsedCandidate"] or {})
                return responses.pop(0)
            outputs = [m for m in messages if m["role"] == "tool"]
            if not outputs or messages[-1]["role"] == "system":
                return call(
                    query="申请材料", productId="TEACH-MED-01", productVersion="v1"
                )
            visible = json.loads(outputs[-1]["content"])
            self.assertEqual(set(visible), {"allowedSourceId", "productVersion", "answerInstructions"})
            output, question = server_retrievals[-1]
            self.assertTrue(question)
            self.assertEqual(visible["allowedSourceId"], output["allowedSourceId"])
            self.assertEqual(visible["productVersion"], output["productVersion"])
            self.assertEqual(visible["answerInstructions"], render_evidence_catalog(output["evidence"], question=question))
            self.assertTrue(all(e["sourceId"] == output["allowedSourceId"] and e["version"] == output["productVersion"]
                                for e in output["evidence"]))
            value = {
                "decision": "answer",
                "reason": "evidence",
                "relation": "rule",
                "evidence": [
                    {
                        "source": i,
                        "quote": (
                            "伪造不在原文中的保险责任。" if bad_quote else e["quote"]
                        ),
                    }
                    for i, e in enumerate(output["evidence"], 1)
                ],
            }
            return {
                "role": "assistant",
                "content": json.dumps(value, ensure_ascii=False),
            }

        with (
            patch.object(ModelClient, "embed", embed),
            patch.object(ModelClient, "rerank", rerank),
            patch.object(ModelClient, "chat_tools", chat),
            patch("app.business.insurance_collaboration_graph.model_tool_view", side_effect=capture_server_output),
            patch("app.core.config.get_settings", return_value=rag.settings),
        ):
            imported = self.client.post(
                "/api/insurance/knowledge/import", headers=self.header
            )
            self.assertEqual(imported.status_code, 200, imported.text)
            yield calls

    def request(self, request_id="collaborative"):
        thread = self.client.post(
            "/api/insurance/threads", headers=self.header, json={}
        ).json()
        path = "/api/insurance/threads/" + thread["id"]
        body = {
            "requestId": request_id,
            "revision": thread["revision"],
            "context": {
                "productId": "TEACH-MED-01",
                "productVersion": "v1",
                "claimType": "inpatient",
                "question": "本版本申请材料如何说明？",
                "live": True,
                "statements": {
                    "institution": "教学机构",
                    "effectiveOn": "2026-11-01",
                    "eventOn": "2026-11-27",
                },
            },
        }
        return path, body

    def test_sse_collaboration_persists_whitelisted_roles_and_replay_is_free(self):
        with self.models() as calls:
            path, body = self.request()
            response = self.client.post(
                path + "/messages/stream", headers=self.header, json=body
            )
            result = next(
                (data for name, data in events(response.text) if name == "result"), None
            )
            self.assertIsNotNone(result, response.text)
            agent = result["run"]["agent"]
            self.assertEqual(agent["collaboration"]["review"]["verdict"], "ACCEPT")
            self.assertEqual(agent["modelCalls"], 3)
            self.assertNotIn("candidateHistory", agent["collaboration"])
            self.assertNotIn("rawCandidate", json.dumps(agent))
            self.assertEqual(result["messages"][-1]["agent"], agent)
            self.assertTrue(
                any(
                    data.get("stage") == "clause_review"
                    for name, data in events(response.text)
                    if name == "progress"
                )
            )
            before = dict(calls)
            replay = self.client.post(
                path + "/messages/stream", headers=self.header, json=body
            )
            self.assertEqual(
                next(data for name, data in events(replay.text) if name == "result"),
                result,
            )
            self.assertEqual(calls, before)
            self.assertEqual(
                self.client.get(path, headers=self.header).json()["run"]["agent"], agent
            )

    def test_review_ask_and_handoff_override_customer_display_after_contract_check(
        self,
    ):
        for verdict in ("ASK", "HANDOFF"):
            questions = ["您具体想核对哪一项材料？"] if verdict == "ASK" else []
            with (
                self.subTest(verdict=verdict),
                self.models([review(verdict, questions=questions)]),
            ):
                path, body = self.request(verdict)
                response = self.client.post(
                    path + "/messages/stream", headers=self.header, json=body
                )
                result = next(
                    (data for name, data in events(response.text) if name == "result"),
                    None,
                )
                self.assertIsNotNone(result, response.text)
                self.assertEqual(
                    result["run"]["state"],
                    "WAITING_CLARIFICATION" if verdict == "ASK" else "WAITING_HUMAN",
                )
                self.assertNotIn("教学条款解释", result["messages"][-1]["content"])
                saved = self.client.get(
                    "/api/insurance/runs/" + result["run"]["runId"], headers=self.header
                ).json()
                self.assertFalse(saved["modelResult"]["accepted"])
                self.assertTrue(
                    saved["rawAnswer"]
                )  # Original candidate is retained for audit.

    def test_bad_quote_review_cannot_create_saved_success(self):
        with self.models(bad_quote=True):
            path, body = self.request("bad-quote")
            response = self.client.post(
                path + "/messages/stream", headers=self.header, json=body
            )
            self.assertIn("event: error", response.text)
            saved = self.client.get(path, headers=self.header).json()
            self.assertIsNone(saved["run"])
            self.assertEqual(saved["messages"], [])

    def test_actual_api_revision_retrieves_again_and_saves_final_review(self):
        with self.models(
            [review("REVISE", ["请重新核对材料的限定。"]), review()]
        ) as calls:
            path, body = self.request("revise")
            response = self.client.post(
                path + "/messages/stream", headers=self.header, json=body
            )
            result = next(
                (data for name, data in events(response.text) if name == "result"), None
            )
            self.assertIsNotNone(result, response.text)
            collaboration = result["run"]["agent"]["collaboration"]
            self.assertEqual(collaboration["returnCount"], 1)
            self.assertEqual(collaboration["review"]["rounds"], 2)
            self.assertEqual((calls["advisor"], calls["verifier"]), (4, 2))
            self.assertEqual(collaboration["budget"]["chatCalls"], 6)

    def test_missing_binding_does_not_start_either_agent(self):
        from app.business import routes

        routes.rag.settings.insurance_coordination_mode = "collaborative"
        with patch.object(
            ModelClient,
            "chat_tools",
            side_effect=AssertionError("No candidate, no Agent"),
        ):
            response = self.client.post(
                "/api/insurance/consult",
                headers=self.header,
                json={"question": "申请材料有哪些", "live": False},
            )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["state"], "WAITING_CLARIFICATION")
        self.assertNotIn("agent", response.json())

    def test_next_non_agent_turn_does_not_claim_previous_review(self):
        with self.models():
            path, body = self.request("first-reviewed")
            first = self.client.post(
                path + "/messages/stream", headers=self.header, json=body
            )
            result = next(data for name, data in events(first.text) if name == "result")
            followup = {
                "requestId": "next-no-agent",
                "revision": result["revision"],
                "context": {"question": "先补充产品信息", "live": False},
            }
            second = self.client.post(
                path + "/messages/stream", headers=self.header, json=followup
            )
            result2 = next(
                data for name, data in events(second.text) if name == "result"
            )
            self.assertNotIn("agent", result2["run"])
            self.assertNotIn("agent", result2["messages"][-1])
            self.assertIn("agent", result2["messages"][1])

    def test_empty_retrieval_and_review_handoff_are_saved_without_fake_evidence(self):
        refusal = '{"decision":"refuse","reason":"insufficient","evidence":[]}'

        def no_evidence_chat(_self, messages, **kwargs):
            if any(
                t["function"]["name"] == "finish_clause_review" for t in kwargs["tools"]
            ):
                return review("HANDOFF")
            if not any(m["role"] == "tool" for m in messages):
                return call(
                    query="缺失资料", productId="TEACH-MED-01", productVersion="v1"
                )
            return {"role": "assistant", "content": refusal}

        with (
            self.models(),
            patch.object(ModelClient, "chat_tools", no_evidence_chat),
            patch(
                "app.business.insurance_retrieval.retrieve_insurance",
                return_value={"selected": []},
            ),
        ):
            path, body = self.request("empty-evidence")
            response = self.client.post(
                path + "/messages/stream", headers=self.header, json=body
            )
            result = next(
                (data for name, data in events(response.text) if name == "result"), None
            )
            self.assertIsNotNone(result, response.text)
            self.assertEqual(result["run"]["state"], "WAITING_HUMAN")
            self.assertEqual(result["messages"][-1]["evidence"], [])
            saved = self.client.get(
                "/api/insurance/runs/" + result["run"]["runId"], headers=self.header
            ).json()
            self.assertEqual(saved["rawAnswer"], refusal)
            self.assertFalse(saved["modelResult"]["accepted"])


COLLAB_CHILD = (
    r"""
import json,sys,time
from pathlib import Path
from sqlalchemy import create_engine
from app.business.insurance_agent import run_insurance_agent,agent_checkpoint_key
from app.business.insurance_agent_usage import UsageLedger
from app.business.insurance_checkpoint import open_checkpointer
folder,kind=Path(sys.argv[1]),sys.argv[2]
identity=IDENTITY_VALUE
engine=create_engine('sqlite:///'+str(folder/'budget.sqlite'))
usage=UsageLedger(engine,agent_checkpoint_key(**identity))
class Client:
    def chat_tools(self,messages,**kwargs):
        reviewer=any(t['function']['name']=='finish_clause_review' for t in kwargs['tools'])
        with (folder/'calls.txt').open('a') as output:output.write(('verifier' if reviewer else 'advisor')+'\n')
        if reviewer and kind=='model':
            (folder/'ready').write_text('ready');time.sleep(60)
        output=[m for m in messages if m['role']=='tool']
        if not output:
            return {'role':'assistant','tool_calls':[{'id':'one','function':{'name':'retrieve_insurance_clause','arguments':json.dumps({'query':'verify' if reviewer else 'advisor','productId':'TEACH-MED-01','productVersion':'v2'})}}]}
        return REVIEW_VALUE if reviewer else {'role':'assistant','content':FINAL_VALUE}
def retrieve(args):
    with (folder/'tools.txt').open('a') as output:output.write(args['query']+'\n')
    if args['query']=='verify' and kind=='retrieval':
        (folder/'ready').write_text('ready');time.sleep(60)
    return EVIDENCE_VALUE
def emit(name,data):
    with (folder/'events.jsonl').open('a') as output:output.write(json.dumps({'name':name,'data':data})+'\n')
    if name=='tool_checkpointed' and data.get('agent')=='verifier' and kind=='committed':
        (folder/'ready').write_text('ready');time.sleep(60)
with open_checkpointer('sqlite:///isolated',folder) as saver:
    run_insurance_agent(Client(),tools={'retrieve_insurance_clause':retrieve},checkpointer=saver,usage=usage,
        system_prompt='fixture',user_prompt='question',review_question='question',emit=emit,
        max_model_calls=8,max_tool_calls=8,**identity)
""".replace("IDENTITY_VALUE", repr(BOUND))
    .replace("REVIEW_VALUE", repr(review()))
    .replace("FINAL_VALUE", repr(FINAL))
    .replace("EVIDENCE_VALUE", repr(evidence()))
)


class InsuranceCollaborationProcessTests(unittest.TestCase):
    def child(self, folder, kind):
        script = folder / "collaboration_crash.py"
        script.write_text(COLLAB_CHILD, encoding="utf-8")
        environment = dict(
            os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1])
        )
        process = subprocess.Popen(
            [sys.executable, str(script), str(folder), kind],
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        deadline = time.monotonic() + 15
        while (
            not (folder / "ready").exists()
            and time.monotonic() < deadline
            and process.poll() is None
        ):
            time.sleep(0.05)
        if not (folder / "ready").exists():
            process.kill()
            _output, error = process.communicate(timeout=5)
            self.fail(
                "Child did not reach checkpoint gate: "
                + error.decode(errors="replace")[-1500:]
                + (
                    (folder / "events.jsonl").read_text()[-2000:]
                    if (folder / "events.jsonl").exists()
                    else ""
                )
            )
        process.kill()
        process.communicate(timeout=5)

    def test_killed_verifier_model_keeps_usage_and_blocks_paid_replay(self):
        self.assert_uncertain("model", "uncertain_model_outcome")

    def test_killed_verifier_retrieval_keeps_usage_and_blocks_paid_replay(self):
        self.assert_uncertain("retrieval", "uncertain_retrieval_outcome")

    def assert_uncertain(self, kind, reason):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            self.child(folder, kind)
            engine = create_engine("sqlite:///" + str(folder / "budget.sqlite"))
            try:
                usage = UsageLedger(engine, agent_checkpoint_key(**BOUND))
                before = usage.snapshot()
                self.assertEqual(before["counts"]["chatCalls"], 3)
                with open_checkpointer("sqlite:///isolated", folder) as saver:
                    self.assertEqual(
                        inspect_agent_checkpoint(saver, **BOUND)["reason"], reason
                    )
                    with self.assertRaises(AgentRecoveryRequired):
                        run_insurance_agent(
                            Script(),
                            tools={},
                            checkpointer=saver,
                            usage=usage,
                            system_prompt="fixture",
                            user_prompt="question",
                            max_model_calls=8,
                            max_tool_calls=8,
                            **BOUND,
                        )
                self.assertEqual(usage.snapshot(), before)
            finally:
                engine.dispose()

    def test_killed_after_saved_verifier_tool_resumes_without_repeating_retrieval(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            self.child(folder, "committed")
            engine = create_engine("sqlite:///" + str(folder / "budget.sqlite"))
            try:
                usage = UsageLedger(engine, agent_checkpoint_key(**BOUND))
                verifier = Script(review())
                with open_checkpointer("sqlite:///isolated", folder) as saver:
                    self.assertTrue(
                        inspect_agent_checkpoint(saver, **BOUND)["resumable"]
                    )
                    result = run_insurance_agent(
                        Script(),
                        review_client=verifier,
                        tools={},
                        checkpointer=saver,
                        usage=usage,
                        system_prompt="fixture",
                        user_prompt="question",
                        max_model_calls=8,
                        max_tool_calls=8,
                        **BOUND,
                    )
                self.assertTrue(result["resumed"])
                self.assertEqual(result["collaboration"]["review"]["verdict"], "ACCEPT")
                self.assertEqual(result["collaboration"]["budget"]["chatCalls"], 4)
                self.assertEqual(
                    (folder / "tools.txt").read_text().splitlines(),
                    ["advisor", "verify"],
                )
                self.assertEqual(len(verifier.messages), 1)
            finally:
                engine.dispose()


def load_tests(loader, tests, pattern):
    # Include only this module's API cases, not all inherited BusinessTests again.
    suite = unittest.TestSuite()
    suite.addTests(loader.loadTestsFromTestCase(InsuranceCollaborationTests))
    suite.addTests(loader.loadTestsFromTestCase(InsuranceCollaborationProcessTests))
    suite.addTests(
        InsuranceCollaborationAPITests(name)
        for name in (
            "test_sse_collaboration_persists_whitelisted_roles_and_replay_is_free",
            "test_review_ask_and_handoff_override_customer_display_after_contract_check",
            "test_bad_quote_review_cannot_create_saved_success",
            "test_actual_api_revision_retrieves_again_and_saves_final_review",
            "test_missing_binding_does_not_start_either_agent",
            "test_next_non_agent_turn_does_not_claim_previous_review",
            "test_empty_retrieval_and_review_handoff_are_saved_without_fake_evidence",
        )
    )
    return suite


if __name__ == "__main__":
    unittest.main()
