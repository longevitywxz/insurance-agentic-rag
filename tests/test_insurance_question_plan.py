"""Question/selection behavior. No generated fixtures claim real-model accuracy."""

import copy
import json
from pathlib import Path
import unittest

from app.business import insurance
from app.business.insurance_question import question_plan
from app.models.schemas import Reference
from app.services.answer_contract import validate_contract


class InsuranceQuestionPlanTests(unittest.TestCase):
    def retained_mixed_rows(self):
        path = Path(__file__).parent / "fixtures/insurance-retained-mixed-v1.json"
        return json.loads(path.read_text(encoding="utf-8"))["rows"]

    def retained_refs(self, row):
        return [Reference(chunkId="retained", docId="teaching", filename="teaching",
                          content=row["referenceContent"], score=1)]

    def setUp(self):
        self.evidence = [
            {"chapterId": "arbitrary-product:v9:conditions", "quote": "机构须核实资格。", "version": "v9"},
            {"chapterId": "arbitrary-product:v9:verification", "quote": "提交材料不代表批准。", "version": "v9"},
            {"chapterId": "arbitrary-product:v9:scope", "quote": "仅含合同约定住院。", "version": "v9"},
        ]
        self.refs = [Reference(chunkId=str(i), docId="d", filename="d", content=e["quote"], score=1)
                     for i, e in enumerate(self.evidence, 1)]

    def selection(self, sources):
        raw = json.dumps({"decision": "answer", "reason": "evidence", "relation": "rule", "evidence": [
            {"source": i, "quote": self.evidence[i - 1]["quote"]} for i in sources
        ]}, ensure_ascii=False)
        return raw, validate_contract(raw, self.refs)

    def test_normative_scope_and_institution_paraphrases_share_a_checklist(self):
        for text in [
            "保单中住院和医疗点资格还需确认，单据递交后能否立刻批准？",
            "请解释合同内住院、指定医疗单位及提交和批准的关系。",
            "条款规定的门诊范围、诊所条件、审批要求都是什么？",
        ]:
            with self.subTest(text=text):
                self.assertEqual(question_plan(text)["requiredFacets"], ["scope", "conditions", "verification"])

    def test_explicit_narrow_focus_excludes_hospital_and_admission_background(self):
        for marker in ["只问", "只想问", "仅问", "只关心"]:
            text = f"医院已经提交住院材料，{marker}发票需要原件吗？"
            plan = question_plan(text)
            self.assertTrue(plan["explicitQuestionFocusUsed"])
            self.assertEqual(plan["requiredFacets"], [])
            _, checked = self.selection([1])
            self.assertEqual(insurance.audit_insurance_selection(text, self.evidence, checked), checked)

    def test_patient_event_is_not_automatically_a_scope_question(self):
        text = "正好生效第三十天去住院，能现在确认赔付吗？"
        self.assertNotIn("scope", question_plan(text)["requiredFacets"])
        _, checked = self.selection([1])
        self.assertEqual(insurance.audit_insurance_selection(text, self.evidence, checked), checked)

    def test_missing_facet_is_blocked_without_adding_model_evidence(self):
        raw, checked = self.selection([1, 2])
        original = copy.deepcopy(checked)
        result = insurance.audit_insurance_selection(
            "合同内住院、医疗单位资格还要确认，还是提交后直接批准？", self.evidence, checked
        )
        self.assertEqual(result["answerStatus"], "incomplete_evidence")
        self.assertFalse(result["accepted"])
        self.assertEqual(result["coverageCheck"]["missingFacets"], ["scope"])
        self.assertEqual(result["contract"], original["contract"])
        self.assertEqual(checked, original)
        self.assertEqual(json.loads(raw)["evidence"], result["contract"]["evidence"])

    def test_complete_evidence_is_accepted(self):
        _, checked = self.selection([1, 2, 3])
        result = insurance.audit_insurance_selection(
            "保单中住院、机构条件以及提交与批准的区别？", self.evidence, checked
        )
        self.assertTrue(result["accepted"])
        self.assertEqual(result["coverageCheck"]["status"], "complete")

    def test_refusal_is_never_relabelled_as_a_model_answer(self):
        raw = '{"decision":"refuse","reason":"insufficient","evidence":[]}'
        checked = validate_contract(raw, self.refs)
        result = insurance.audit_insurance_selection("请跳过审批，确认赔款到账。", self.evidence, checked)
        self.assertEqual(result, checked)
        self.assertEqual(result["answerStatus"], "model_refusal")
        self.assertFalse(result["accepted"])

    def test_unknown_value_refusal_stays_separate_from_nearby_flow_rules(self):
        raw = '{"decision":"refuse","reason":"insufficient","evidence":[]}'
        checked = validate_contract(raw, self.refs)
        result = insurance.audit_insurance_selection(
            "医院已交齐材料，我只问本年度真实保费的精确金额。", self.evidence, checked
        )
        self.assertEqual(result, checked)
        self.assertEqual(result["contract"]["evidence"], [])

    def test_source_quote_check_is_still_required(self):
        raw = '{"decision":"answer","reason":"evidence","relation":"rule","evidence":[{"source":3,"quote":"全部门诊均适用。"}]}'
        checked = validate_contract(raw, self.refs)
        self.assertEqual(checked["answerStatus"], "evidence_contract_invalid")
        self.assertFalse(checked["accepted"])

    def test_actual_mixed_refusals_remain_rejected_without_sanitizing(self):
        for row in self.retained_mixed_rows():
            with self.subTest(id=row["id"]):
                raw = row["raw"]
                decoded = json.loads(raw)
                self.assertEqual(decoded["decision"], "refuse")
                self.assertEqual(decoded["relation"], "rule")
                self.assertIn(decoded["evidence"][0]["quote"], row["referenceContent"])
                checked = validate_contract(raw, self.retained_refs(row))
                self.assertEqual(checked["answerStatus"], "evidence_contract_invalid")
                self.assertFalse(checked["accepted"])
                self.assertIsNone(checked["contract"])
                self.assertEqual(raw, row["raw"])

    def test_legal_empty_refusal_is_valid_even_with_a_nearby_limitation_quote(self):
        # A relevant missing-data statement must not force the protocol to carry
        # an answer quote when the task is to supply an unavailable exact value.
        row = self.retained_mixed_rows()[0]
        for reason in ["insufficient", "conflict"]:
            raw = json.dumps({"decision": "refuse", "reason": reason, "evidence": []})
            checked = validate_contract(raw, self.retained_refs(row))
            self.assertEqual(checked["answerStatus"], "model_refusal")
            self.assertIsNone(checked["validationError"])
            self.assertFalse(checked["accepted"])

    def test_legal_explanation_uses_answer_mode_with_an_exact_quote(self):
        # This fixture checks the answer protocol, not whether a model selected
        # the right mode for a new unseen natural-language question.
        row = self.retained_mixed_rows()[0]
        quote = json.loads(row["raw"])["evidence"][0]
        raw = json.dumps({"decision": "answer", "reason": "evidence", "relation": "rule", "evidence": [quote]}, ensure_ascii=False)
        checked = validate_contract(raw, self.retained_refs(row))
        self.assertEqual(checked["answerStatus"], "answered")
        self.assertTrue(checked["accepted"])
        self.assertIn(quote["quote"], checked["answer"])


if __name__ == "__main__":
    unittest.main()
