"""Focus display only after every source/selector has passed strict checks."""
import json
import unittest

from app.services.answer_contract import reference_evidence_units, validate_contract
from tests.test_answer_selector_codec import QUESTION, RULE, reference


class WaitingDisplayFocusTests(unittest.TestCase):
    def setUp(self):
        self.core = reference()
        self.definition = reference("医院指条款约定的具备相应资质的医疗机构。",role="definition",flow="other",doc="footnote")

    def raw(self, refs, question=QUESTION):
        selections = []
        for source,ref in enumerate(refs,1):
            unit = reference_evidence_units(ref.content,ref.evidenceStructure,question,doc_id=ref.docId)[0]["unit"]
            selections.append({"source":source,"unit":unit})
        return json.dumps({"decision":"answer","reason":"evidence","relation":"rule","evidence":selections})

    def test_valid_unasked_definition_is_audited_then_hidden_without_cutting_core_conditions(self):
        refs = [self.core,self.definition]
        raw = self.raw(refs)
        result = validate_contract(raw,refs,question=QUESTION)
        self.assertTrue(result["accepted"])
        self.assertEqual(len(result["quoteValidation"]),2)
        self.assertEqual(len(result["contract"]["evidence"]),1)
        self.assertEqual(result["contract"]["renderedUnits"][0]["text"],RULE)
        self.assertEqual(len(result["contract"]["selectedUnits"]),1)
        audit = result["scopePruning"]
        self.assertEqual(audit["rawSelectionCount"],2)
        self.assertEqual(audit["pruned"][0]["source"],2)
        self.assertIn("sourceSha256",audit["pruned"][0])
        self.assertIn("sourceSpans",audit["pruned"][0])
        self.assertEqual(json.loads(raw)["evidence"][1]["source"],2)

    def test_invalid_source_or_id_is_not_swallowed_by_definition_pruning(self):
        refs = [self.core,self.definition]
        value = json.loads(self.raw(refs))
        for bad in ({"source":99,"unit":value["evidence"][1]["unit"]},{"source":2,"unit":"u1-000000000000"}):
            value["evidence"][1]=bad
            result = validate_contract(json.dumps(value),refs,question=QUESTION)
            self.assertFalse(result["accepted"])
            self.assertNotIn("scopePruning",result)

    def test_definition_only_cannot_become_a_successful_empty_answer(self):
        result = validate_contract(self.raw([self.definition]),[self.definition],question=QUESTION)
        self.assertFalse(result["accepted"])
        self.assertEqual(result["validationError"],"scope_pruning_no_core_rule")
        self.assertEqual(len(result["quoteValidation"]),1)
        self.assertEqual(result["scopePruning"]["retainedUniqueRules"],0)

    def test_explicit_definition_request_and_nonwaiting_questions_keep_definitions(self):
        refs = [self.core,self.definition]
        for question in ("等待期从什么时候起算？医院的定义是什么？","请说明医院的含义。",
                         "等待期怎么算，什么是意外伤害？", "等待期怎么算，哪些医院算符合条款的医院？",
                         "等待期怎么算，医院范围是什么？"):
            result = validate_contract(self.raw(refs,question),refs,question=question)
            self.assertTrue(result["accepted"])
            self.assertEqual(len(result["contract"]["renderedUnits"]),2)
            self.assertNotIn("scopePruning",result)

    def test_nonwaiting_scope_does_not_prune_a_standalone_definition(self):
        question = "这份条款提供哪些一般说明？"
        result = validate_contract(self.raw([self.definition],question),[self.definition],question=question)
        self.assertTrue(result["accepted"])
        self.assertIn("医院指",result["answer"])
        self.assertNotIn("scopePruning",result)


if __name__ == "__main__":unittest.main()
