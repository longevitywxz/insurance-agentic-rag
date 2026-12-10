"""Whole eligible unit text can repair encoding; IDs/facts/scope stay strict."""
import hashlib
import json
import unittest

from app.models.schemas import Reference
from app.services.answer_contract import Contract, reference_evidence_units, validate_contract


QUESTION = "等待期从什么时候开始，有哪些例外？"
RULE = "合同生效后需等待90日，期间不承担该项责任，但意外伤害无等待期。"


def reference(text=RULE, *, role="rule", flow="waiting_period", doc="doc-1", structured=True):
    structure = {"version":"insurance-evidence-structure-v1", "id":"unit-private-123456",
                 "contentSha256":hashlib.sha256(text.encode()).hexdigest(), "role":role,
                 "workflow":{"kind":flow,"title":"原文流程","id":"flow-1"}, "items":[],
                 "spans":[{"doc_id":doc,"part_id":"p1","page":1,"part_start":0,"part_end":len(text),"outputStart":0,"outputEnd":len(text)}]}
    return Reference(docId=doc,filename="fixture.pdf",content=text,score=1,
                     evidenceStructure=structure if structured else None)


def raw(value, source=1, **extra):
    return json.dumps({"decision":"answer","reason":"evidence","relation":"rule",
                       "evidence":[{"source":source,"unit":value,**extra}]}, ensure_ascii=False)


class SelectorCodecTests(unittest.TestCase):
    def test_exact_whole_text_normalizes_to_original_public_id_with_original_audit(self):
        ref = reference()
        body = raw(RULE)
        with self.assertRaises(ValueError):
            Contract.model_validate_json(body)
        original = body
        result = validate_contract(body,[ref],question=QUESTION)
        expected = reference_evidence_units(ref.content,ref.evidenceStructure,QUESTION,doc_id=ref.docId)[0]["unit"]
        self.assertTrue(result["accepted"])
        self.assertEqual(body,original)
        audit = result["selectorNormalization"]
        self.assertFalse(audit["originalSchemaValid"])
        self.assertEqual(audit["rawSha256"],hashlib.sha256(body.encode()).hexdigest())
        self.assertEqual(audit["finalAnswerStatus"],"answered")
        self.assertEqual(audit["selections"][0]["method"],"exact_full_unit_text")
        self.assertEqual(audit["selections"][0]["originalField"],"unit")
        self.assertEqual(audit["selections"][0]["originalValue"],RULE)
        self.assertEqual(audit["selections"][0]["normalizedValue"],expected)
        self.assertEqual(result["contract"]["selectedUnits"][0]["unit"],expected)
        self.assertEqual(result["contract"]["renderedUnits"][0]["text"],RULE)

    def test_only_existing_layout_whitespace_equivalence_is_labeled_as_such(self):
        ref = reference("合同生效后需等\n待90日，期间不承担该项责任，但意外伤害无等待期。")
        result = validate_contract(raw(RULE),[ref],question=QUESTION)
        self.assertTrue(result["accepted"])
        self.assertEqual(result["selectorNormalization"]["selections"][0]["method"],"existing_layout_whitespace_full_unit_text")
        self.assertEqual(result["contract"]["renderedUnits"][0]["text"],ref.content)

    def test_fragment_numbers_negation_and_punctuation_are_never_repaired(self):
        values = ["但意外伤害无等待期。", RULE.replace("90","30"),RULE.replace("90","9 0"),
                  RULE.replace("不承担","承担"),RULE.replace("90","９０"),RULE.replace("，",","),RULE+"。"]
        for value in values:
            with self.subTest(value=value):
                result = validate_contract(raw(value),[reference()],question=QUESTION)
                self.assertFalse(result["accepted"])
                self.assertNotIn("selectorNormalization",result)

    def test_ascii_identifiers_do_not_casefold_or_join_whitespace(self):
        text = "Plan-A1 requires 100 days."
        for value in (text.replace("100","1 00"),text.replace("Plan-A1","plan-a1"),text.replace("Plan-A1","Plan- A1")):
            self.assertFalse(validate_contract(raw(value),[reference(text)],question=QUESTION)["accepted"])

    def test_internal_unknown_and_stale_ids_do_not_become_aliases(self):
        ref = reference()
        current = reference_evidence_units(ref.content,ref.evidenceStructure,QUESTION,doc_id=ref.docId)[0]["unit"]
        other_question = "等待期内哪些情形不承担责任？"
        stale = reference_evidence_units(ref.content,ref.evidenceStructure,other_question,doc_id=ref.docId)[0]["unit"]
        self.assertNotEqual(current,stale)
        for value in (ref.evidenceStructure["id"]," unit-private-123456 ","u1-000000000000",stale,"u0-invalid"):
            with self.subTest(value=value):
                result = validate_contract(raw(value),[ref],question=QUESTION)
                self.assertFalse(result["accepted"])
                self.assertNotIn("selectorNormalization",result)
        self.assertTrue(validate_contract(raw(current),[ref],question=QUESTION)["accepted"])

    def test_wrong_source_unknown_source_and_wrong_workflow_fail(self):
        other = reference("申请保险金需提供材料证明。",doc="doc-2")
        self.assertFalse(validate_contract(raw(other.content),[reference(),other],question=QUESTION)["accepted"])
        for source in (0,3,True,1.0,"1"):
            self.assertFalse(validate_contract(raw(RULE,source),[reference()],question=QUESTION)["accepted"])
        wrong = reference("以上资料不完整的，我们一次性通知补充。",role="supplement_notice",flow="treatment_qualification")
        self.assertFalse(validate_contract(raw(wrong.content),[wrong],question="申请保险金资料不完整怎么办？")["accepted"])

    def test_ambiguous_full_text_in_the_same_source_is_rejected(self):
        text = "完整的一般规则。"
        ref = reference(text+text,structured=False)
        units = reference_evidence_units(ref.content,None,QUESTION)
        self.assertEqual(sum(u["text"]==text for u in units),2)
        self.assertFalse(validate_contract(raw(text),[ref],question=QUESTION)["accepted"])

    def test_real_question_is_required_not_inferred_from_source_or_text(self):
        for question in (None,"", "   "):
            self.assertFalse(validate_contract(raw(RULE),[reference()],question=question)["accepted"])

    def test_other_fields_and_eight_selection_cap_keep_original_schema(self):
        bad = [raw(RULE,extra="not-allowed"),raw(RULE,quote=RULE)]
        value = json.loads(raw(RULE));value["extra"]="not-allowed";bad.append(json.dumps(value))
        value = json.loads(raw(RULE));value["decision"]="refuse";bad.append(json.dumps(value))
        value = json.loads(raw(RULE));value["evidence"]*=9;bad.append(json.dumps(value))
        for body in bad:
            with self.subTest(body=body):
                result = validate_contract(body,[reference()],question=QUESTION)
                self.assertFalse(result["accepted"])
                self.assertNotIn("selectorNormalization",result)

    def test_no_partial_normalization_hides_a_second_invalid_body(self):
        value = json.loads(raw(RULE))
        value["evidence"].append({"source":1,"unit":"无依据的另一结论。"})
        result = validate_contract(json.dumps(value),[reference()],question=QUESTION)
        self.assertFalse(result["accepted"])
        self.assertNotIn("selectorNormalization",result)


if __name__ == "__main__":unittest.main()
