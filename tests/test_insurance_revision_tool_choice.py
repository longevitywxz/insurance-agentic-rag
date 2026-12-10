"""A reviewer return must request fresh evidence, retaining the stale-data guard."""
import copy
from pathlib import Path
import tempfile
import unittest

from sqlalchemy import create_engine
from test_insurance_collaboration import BOUND, FINAL, Script, evidence, review
from test_insurance_agent import call
from app.business.insurance_agent import AgentProtocolError, agent_checkpoint_key, run_insurance_agent
from app.business.insurance_agent_usage import UsageLedger
from app.business.insurance_checkpoint import open_checkpointer


class CapturingScript(Script):
    def __init__(self, *values):
        super().__init__(*values)
        self.choices = []

    def chat_tools(self, messages, *, tools, tool_choice):
        self.choices.append(copy.deepcopy(tool_choice))
        return super().chat_tools(messages, tools=tools, tool_choice=tool_choice)


class RevisionToolChoiceTests(unittest.TestCase):
    def invoke(self, advisor, verifier):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            engine = create_engine("sqlite:///" + str(folder / "usage.sqlite"))
            try:
                ledger = UsageLedger(engine, agent_checkpoint_key(**BOUND))
                with open_checkpointer("sqlite:///isolated", folder) as saver:
                    return run_insurance_agent(
                        advisor, review_client=verifier, usage=ledger,
                        tools={"retrieve_insurance_clause": lambda args: evidence()},
                        checkpointer=saver, system_prompt="证据合同", user_prompt="解释规则",
                        review_question="解释规则", max_model_calls=8, max_tool_calls=8, **BOUND,
                    )
            finally:
                engine.dispose()

    def test_return_requests_retrieval_and_releases_choice_after_new_evidence(self):
        advisor = CapturingScript(call(), {"content": FINAL}, call(), {"content": FINAL})
        verifier = CapturingScript(review("REVISE", ["核对例外后重新检索"]), review())
        result = self.invoke(advisor, verifier)
        forced = {"type": "function", "function": {"name": "retrieve_insurance_clause"}}
        self.assertEqual(advisor.choices, ["auto", "auto", forced, "auto"])
        self.assertEqual(verifier.choices, ["required", "required"])
        self.assertEqual(result["collaboration"]["review"]["verdict"], "ACCEPT")
        self.assertEqual((result["modelCalls"], result["toolCalls"]), (6, 2))

    def test_ignoring_forced_choice_still_cannot_reuse_previous_evidence(self):
        advisor = CapturingScript(call(), {"content": FINAL}, {"content": FINAL})
        with self.assertRaisesRegex(AgentProtocolError, "重新检索"):
            self.invoke(advisor, CapturingScript(review("REVISE", ["重新查证"])))
        self.assertEqual(advisor.choices[-1]["function"]["name"], "retrieve_insurance_clause")

    def test_no_return_keeps_normal_autonomous_tool_choice(self):
        advisor = CapturingScript(call(), {"content": FINAL})
        result = self.invoke(advisor, CapturingScript(review()))
        self.assertEqual(advisor.choices, ["auto", "auto"])
        self.assertEqual(result["collaboration"]["returnCount"], 0)


if __name__ == "__main__":
    unittest.main()
