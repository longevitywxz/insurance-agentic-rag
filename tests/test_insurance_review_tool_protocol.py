"""Reviewer transport, final-turn budget and displayed-evidence guards; zero cloud.

Scripted verdicts verify execution boundaries, never model answer quality.
"""

import copy
import json
from pathlib import Path
import tempfile
import unittest

from sqlalchemy import create_engine

from app.business.insurance_agent import (
    AgentProtocolError, agent_checkpoint_key, run_insurance_agent,
)
from app.business.insurance_agent_usage import UsageLedger
from app.business.insurance_checkpoint import open_checkpointer
from app.business.insurance_review import parse_decision
from test_insurance_agent import call
from test_insurance_collaboration import BOUND, FINAL, Script, evidence, review


FINISH = {"type": "function", "function": {"name": "finish_clause_review"}}


def finish(verdict="ACCEPT", issues=None):
    return call("finish_clause_review", verdict=verdict, reason="按已有证据核验。",
                issues=issues or [], questions=[])


class RecordingScript(Script):
    def __init__(self, *values):
        super().__init__(*values)
        self.choices = []

    def chat_tools(self, messages, *, tools, tool_choice):
        self.choices.append(copy.deepcopy(tool_choice))
        return super().chat_tools(messages, tools=tools, tool_choice=tool_choice)


class ReviewToolProtocolTests(unittest.TestCase):
    def invoke(self, verifier, *, max_models=8, max_tools=8, ledger_options=None,
               retrieval=None):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            engine = create_engine("sqlite:///" + str(folder / "usage.sqlite"))
            try:
                usage = UsageLedger(engine, agent_checkpoint_key(**BOUND),
                                    **(ledger_options or {}))
                with open_checkpointer("sqlite:///isolated", folder) as saver:
                    return run_insurance_agent(
                        Script(call(), {"content": FINAL}), review_client=verifier,
                        usage=usage,
                        tools={"retrieve_insurance_clause": retrieval or (lambda args: evidence())},
                        checkpointer=saver, system_prompt="证据合同", user_prompt="解释规则",
                        review_question="第一项及例外是否都覆盖？",
                        max_model_calls=max_models, max_tool_calls=max_tools, **BOUND,
                    )
            finally:
                engine.dispose()

    def test_reviewer_must_choose_a_tool_and_finishes_without_an_extra_call(self):
        verifier = RecordingScript(finish())
        result = self.invoke(verifier)
        self.assertEqual(verifier.choices, ["required"])
        self.assertEqual((result["modelCalls"], result["toolCalls"]), (3, 1))
        self.assertEqual(result["collaboration"]["budget"]["providerRequests"], 0)

    def test_last_local_turn_is_reserved_for_finish_not_another_retrieval(self):
        verifier = RecordingScript(call(), call(), finish())
        result = self.invoke(verifier)
        self.assertEqual(verifier.choices, ["required", "required", FINISH])
        self.assertEqual((result["modelCalls"], result["toolCalls"]), (5, 3))

    def test_tighter_shared_or_graph_budget_forces_verdict_without_approval(self):
        cases = [
            {"max_models": 3},
            {"ledger_options": {"max_chat": 3}},
            {"max_tools": 1},
            {"ledger_options": {"max_tools": 1}},
            {"ledger_options": {"max_provider": 1}},
        ]
        for options in cases:
            with self.subTest(options=options):
                verifier = RecordingScript(finish("HANDOFF", ["现有原文仍有矛盾。 "]))
                result = self.invoke(verifier, **options)
                self.assertEqual(verifier.choices, [FINISH])
                self.assertEqual(result["collaboration"]["review"]["verdict"], "HANDOFF")
                self.assertEqual((result["modelCalls"], result["toolCalls"]), (3, 1))

    def test_ignored_last_turn_choice_fails_before_executing_another_search(self):
        searches = []

        def retrieval(args):
            searches.append(args)
            return evidence()

        verifier = RecordingScript(call())
        with self.assertRaisesRegex(AgentProtocolError, "最后一轮"):
            self.invoke(verifier, max_models=3, retrieval=retrieval)
        self.assertEqual(verifier.choices, [FINISH])
        self.assertEqual(len(searches), 1)

    def test_parallel_finish_and_search_are_rejected_in_either_order(self):
        for reverse in (False, True):
            with self.subTest(reverse=reverse):
                calls = [*finish()["tool_calls"], *call()["tool_calls"]]
                if reverse:
                    calls.reverse()
                verifier = RecordingScript({"role": "assistant", "tool_calls": calls})
                with self.assertRaisesRegex(AgentProtocolError, "不能并行"):
                    self.invoke(verifier)

    def test_free_text_accept_is_not_guessed_or_automatically_retried(self):
        verifier = RecordingScript({"role": "assistant", "content": "原文无误。最终结论：ACCEPT"})
        with self.assertRaisesRegex(AgentProtocolError, "核验协议无效"):
            self.invoke(verifier)
        self.assertEqual(len(verifier.messages), 1)

    def test_legacy_strict_json_remains_compatible_and_invalid_shapes_fail(self):
        self.assertEqual(parse_decision(review())["verdict"], "ACCEPT")
        invalid = [
            {"verdict": "ACCEPT", "reason": "通过", "issues": ["仍缺例外"]},
            {"verdict": "REVISE", "reason": "补充", "issues": []},
            {"verdict": "ASK", "reason": "澄清", "issues": [], "questions": []},
            {"verdict": "ACCEPT", "reason": "通过", "issues": [], "approved": True},
        ]
        for value in invalid:
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_decision({"content": json.dumps(value)})

    def test_handoff_distinguishes_displayed_rules_from_available_catalog(self):
        verifier = RecordingScript(finish())
        self.invoke(verifier)
        package = json.loads(verifier.messages[0][1]["content"])
        parsed = package["candidateValidation"]["parsedCandidate"]
        self.assertEqual(package["displayedCandidateRules"], parsed["renderedUnits"])
        self.assertTrue(package["advisorEvidenceCatalog"])
        self.assertIn("目录里找到某条规则不等于顾问已经选中它", verifier.messages[0][0]["content"])


if __name__ == "__main__":
    unittest.main()
