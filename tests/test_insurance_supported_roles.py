"""An inline notice supports a role only with exact displayed, same-flow proof."""
import copy
import hashlib
import json
import unittest

from app.business.insurance_evidence_structure import build_evidence_structure, source_supported_roles
from app.models.schemas import Reference
from app.services.answer_contract import reference_evidence_units, validate_contract


QUESTION = "申请保险金，合同和身份证都已经提供，还需哪些证明材料？资料不完整如何通知补齐？"
NOTICE = "以上证明和资料不完整的，我们将及时一次性通知申请人补充提供。"


class SupportedRoleTests(unittest.TestCase):
    def material(self, notice=NOTICE):
        one = ("5.2 保险金申请\n\n申请时需提供下列证明和资料：\n\n"
               "重大疾病保险金申请所需的证明和资料\n\n"
               "1.保险合同；\n2.申请人的有效身份证件；\n3.医院出具的诊断证明；\n"
               "4.所能提供的其他事故原因证明。\n" + notice)
        # Include a physical page boundary inside the final source statement.
        split = one.index("我们将") if "我们将" in one else len(one)
        parts = [{"doc_id": "bound-v1", "part_id": "p1", "page": 1, "text": one[:split]},
                 {"doc_id": "bound-v1", "part_id": "p2", "page": 2, "text": one[split:]}]
        group = next(r for r in build_evidence_structure(parts)["references"] if r["role"] == "material_list")
        return Reference(docId="bound-v1", filename="source.pdf", content=group["text"], score=1,
                         evidenceStructure=group["structure"])

    def raw(self, ref):
        unit = reference_evidence_units(ref.content, ref.evidenceStructure, QUESTION, doc_id=ref.docId)[0]
        return json.dumps({"decision": "answer", "reason": "evidence", "relation": "rule",
                           "evidence": [{"source": 1, "unit": unit["unit"]}]})

    def test_inline_same_flow_notice_counts_only_when_the_full_notice_is_displayed(self):
        ref = self.material()
        raw = self.raw(ref)
        support = ref.evidenceStructure["supportedRoles"]
        self.assertEqual(len(support), 1)
        self.assertEqual(support[0]["workflowId"], ref.evidenceStructure["workflow"]["id"])
        span = support[0]["sourceSpans"][0]
        notice = ref.content[span["sourceStart"]:span["sourceEnd"]]
        self.assertEqual("".join(notice.split()), NOTICE)
        self.assertEqual(hashlib.sha256(notice.encode()).hexdigest(), support[0]["contentSha256"])
        result = validate_contract(raw, [ref], question=QUESTION)
        self.assertTrue(result["accepted"])
        self.assertEqual(result["structuralCoverage"]["selectedRoles"], ["material_list", "supplement_notice"])
        self.assertIn("补充提供", result["answer"])
        self.assertNotIn("1.保险合同", result["answer"])
        self.assertNotIn("2.申请人的有效身份证件", result["answer"])
        self.assertTrue(result["structuralCoverage"]["supportingRoleEvidence"])

    def test_source_annotation_does_not_change_public_unit_id_or_allow_a_role_without_proof(self):
        ref = self.material()
        raw = self.raw(ref)
        old = ref.model_copy(deep=True)
        del old.evidenceStructure["supportedRoles"]
        self.assertEqual(json.loads(raw)["evidence"][0]["unit"], json.loads(self.raw(old))["evidence"][0]["unit"])
        self.assertFalse(validate_contract(raw, [old], question=QUESTION)["accepted"])
        self.assertTrue(validate_contract(raw, [ref], question=QUESTION)["accepted"])

    def test_missing_notice_and_condition_without_supplement_action_still_fail(self):
        for ending in ("", "以上证明和资料不完整的，我们不承担该项责任。"):
            with self.subTest(ending=ending):
                ref = self.material(ending)
                self.assertFalse(ref.evidenceStructure["supportedRoles"])
                result = validate_contract(self.raw(ref), [ref], question=QUESTION)
                self.assertFalse(result["accepted"])
                self.assertEqual(result["structuralCoverage"]["missingRoles"], ["supplement_notice"])

    def test_wrong_workflow_and_forged_support_proof_do_not_bypass_scope(self):
        ref = self.material()
        raw = self.raw(ref)
        wrong = ref.model_copy(deep=True)
        wrong.evidenceStructure["workflow"] = {"id": "qualification-flow", "kind": "treatment_qualification", "title": "就医资格评估"}
        wrong.evidenceStructure["supportedRoles"] = source_supported_roles(wrong.content, wrong.evidenceStructure["workflow"])
        self.assertFalse(validate_contract(raw, [wrong], question=QUESTION)["accepted"])
        for key, value in (("workflowId", "another-workflow"), ("contentSha256", "0"*64)):
            forged = ref.model_copy(deep=True)
            forged.evidenceStructure["supportedRoles"][0][key] = value
            self.assertFalse(validate_contract(raw, [forged], question=QUESTION)["accepted"])

    def test_notice_in_an_excluded_source_interval_is_not_counted(self):
        text = ("申请需提交下列资料：\n1.保险合同。" + NOTICE +
                "\n2.申请人的身份证件；\n3.医院出具的诊断证明。")
        values = [(text.index("1."), text.index("2."), "contract"),
                  (text.index("2."), text.index("3."), "identity"),
                  (text.index("3."), len(text), "medical")]
        flow = {"id": "claim-flow", "kind": "claim_application", "title": "保险金申请"}
        structure = {"version": "insurance-evidence-structure-v1", "contentSha256": hashlib.sha256(text.encode()).hexdigest(),
                     "workflow": flow, "role": "material_list", "items": [{"start":a,"end":b,"kind":kind} for a,b,kind in values],
                     "spans": [{"doc_id":"bound-v1","part_id":"p1","page":1,"part_start":0,"part_end":len(text),"outputStart":0,"outputEnd":len(text)}],
                     "supportedRoles": source_supported_roles(text, flow)}
        self.assertTrue(structure["supportedRoles"])
        ref = Reference(docId="bound-v1", filename="fixture", content=text, score=1, evidenceStructure=structure)
        units = reference_evidence_units(text, structure, QUESTION, doc_id=ref.docId)
        self.assertNotIn("supplement_notice", [s["role"] for s in units[0].get("supportedRoles",[])])
        result = validate_contract(self.raw(ref), [ref], question=QUESTION)
        self.assertFalse(result["accepted"])
        self.assertEqual(result["structuralCoverage"]["missingRoles"], ["supplement_notice"])


if __name__ == "__main__":
    unittest.main()
