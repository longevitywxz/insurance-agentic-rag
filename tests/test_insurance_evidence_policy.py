"""Zero-provider checks of source, workflow, and question scope boundaries."""

import hashlib
import json
import unittest

from app.business.insurance_evidence_policy import question_policy
from app.models.schemas import Reference
from app.services.answer_contract import reference_evidence_units, render_evidence_catalog, validate_contract


class StructuredEvidencePolicyTests(unittest.TestCase):
    def source(self, text, *, role="rule", flow="other", items=None, split=None):
        points = [0, *(split or []), len(text)]
        spans = [{"part_id": f"p{i}", "doc_id": "bound-document", "page": i + 1,
                  "part_start": 0, "part_end": b-a, "outputStart": a, "outputEnd": b}
                 for i, (a, b) in enumerate(zip(points, points[1:]))]
        structure = {"version": "insurance-evidence-structure-v1",
                     "contentSha256": hashlib.sha256(text.encode()).hexdigest(),
                     "workflow": {"kind": flow, "title": "原文流程标题"},
                     "role": role, "items": items or [], "spans": spans}
        return Reference(docId="bound-document", filename="bound.pdf", content=text,
                         score=1, evidenceStructure=structure)

    def unit(self, ref, question):
        units = reference_evidence_units(ref.content, ref.evidenceStructure, question, doc_id=ref.docId)
        return units[0]["unit"]

    def raw(self, source=1, **selector):
        return json.dumps({"decision": "answer", "reason": "evidence", "relation": "rule",
                           "evidence": [{"source": source, **selector}]}, ensure_ascii=False)

    def test_cross_page_rule_catalog_never_allows_tail_without_prerequisite(self):
        text = "已经基本医保结算且获得补偿的，合理且必要的医疗费用超过免赔额后按80%给付。"
        split = text.index("合理")
        ref = self.source(text, split=[split])
        question = "医保结算后按什么比例赔付？"
        result = validate_contract(self.raw(unit=self.unit(ref, question)), [ref], question=question)
        self.assertTrue(result["accepted"])
        self.assertIn("已经基本医保结算且获得补偿", result["answer"])
        bad = validate_contract(self.raw(quote=text[split:]), [ref], question=question)
        self.assertFalse(bad["accepted"])
        self.assertEqual(bad["quoteValidation"][0]["reason"], "quote_not_complete_eligible_structured_unit")

    def test_identical_supplement_wording_from_other_workflow_is_rejected(self):
        text = "以上证明和资料不完整的，我们将及时一次性通知申请人补充提供。"
        claim = self.source(text, role="supplement_notice", flow="claim_application")
        qualification = self.source(text, role="supplement_notice", flow="treatment_qualification")
        question = "申请医疗保险金时资料不全怎么办？"
        claim_id = self.unit(claim, question)
        ok = validate_contract(self.raw(unit=claim_id), [claim], question=question)
        self.assertTrue(ok["accepted"])
        for selector in ({"unit": claim_id}, {"quote": text}):
            blocked = validate_contract(self.raw(**selector), [qualification], question=question)
            self.assertFalse(blocked["accepted"])
        catalog = render_evidence_catalog([{"quote": text, "sourceId": qualification.docId,
                                           "evidenceStructure": qualification.evidenceStructure}], question)
        self.assertNotIn(text, catalog)
        self.assertNotIn("[unit=", catalog)

    def test_remaining_materials_group_excludes_only_explicitly_provided_items(self):
        intro = "申请保险金需提供以下资料：\n"
        values = ["1.保险合同；\n", "2.身份证明；\n", "3.诊断证明、原始票据及费用清单；\n", "4.其他事故原因证明资料。"]
        kinds = ["contract", "identity", "medical", "other_proof"]
        text = intro + "".join(values)
        cursor, items = len(intro), []
        for value, kind in zip(values, kinds):
            items.append({"start": cursor, "end": cursor + len(value), "kind": kind})
            cursor += len(value)
        ref = self.source(text, role="material_list", flow="claim_application", items=items)
        question = "申请保险金，合同和身份证我已准备好，还需哪些医疗证明和票据，材料不齐怎么办？"
        missing = validate_contract(self.raw(unit=self.unit(ref, question)), [ref], question=question)
        self.assertFalse(missing["accepted"])
        self.assertEqual(missing["structuralCoverage"]["missingRoles"], ["supplement_notice"])
        supplement = self.source("资料不完整的，我们及时一次性通知申请人补充。", role="supplement_notice", flow="claim_application")
        raw = json.loads(self.raw(unit=self.unit(ref, question)))
        raw["evidence"].append({"source": 2, "unit": self.unit(supplement, question)})
        result = validate_contract(json.dumps(raw), [ref, supplement], question=question)
        self.assertTrue(result["accepted"])
        rendered = result["contract"]["renderedUnits"][0]
        self.assertEqual(rendered["text"], intro.strip() + "\n" + "".join(values[2:]))
        self.assertNotIn("1.保险合同", result["answer"])
        self.assertNotIn("2.身份证明", result["answer"])
        self.assertIn("4.其他事故原因证明资料", result["answer"])
        self.assertEqual(len(rendered["sourceSpans"]), 2)
        pieces = [text[s["sourceStart"]:s["sourceEnd"]].strip() for s in rendered["sourceSpans"]]
        self.assertEqual(rendered["text"], "\n".join(pieces))
        self.assertGreater(rendered["sourceSpans"][1]["sourceStart"], rendered["sourceSpans"][0]["sourceEnd"])
        blocked = validate_contract(self.raw(quote=values[2].strip()), [ref], question=question)
        self.assertFalse(blocked["accepted"])

    def test_uncertain_or_negated_completion_does_not_remove_materials(self):
        self.assertEqual(question_policy("合同和身份证没有准备好，还需什么？")["providedKinds"], [])
        self.assertEqual(question_policy("合同和身份证是否准备好就可以？")["providedKinds"], [])
        self.assertEqual(question_policy("合同和身份证我已准备好，还需什么？")["providedKinds"], ["contract", "identity"])

    def test_specific_special_receipt_cannot_reintroduce_general_materials(self):
        question = "申请交通津贴，除一般医疗资料外要交哪张特别收据，资料不齐怎么办？"
        general = self.source("申请需提交合同、身份证、诊断证明和其他材料。", role="material_list", flow="claim_application")
        special = self.source("申请交通津贴，需提供专用交通费原始收据。", role="material_item", flow="claim_application")
        with self.assertRaises(IndexError):
            self.unit(general, question)
        supplement = self.source("资料不完整的，我们及时一次性通知申请人补充。", role="supplement_notice", flow="claim_application")
        raw = json.loads(self.raw(unit=self.unit(special, question)))
        raw["evidence"].append({"source": 2, "unit": self.unit(supplement, question)})
        result = validate_contract(json.dumps(raw), [special, supplement], question=question)
        self.assertTrue(result["accepted"])
        blocked = validate_contract(self.raw(quote=general.content), [general], question=question)
        self.assertFalse(blocked["accepted"])

    def test_waiting_period_background_does_not_open_reinstatement_procedure(self):
        question = "复效后的等待期从哪天起算，发生事故怎么办？"
        procedure = self.source("申请复效须交纳保费，中止期间不承担责任。", flow="reinstatement")
        waiting = self.source("从复效之日起计算等待期，但意外伤害无等待期。", flow="waiting_period")
        self.assertEqual(reference_evidence_units(procedure.content, procedure.evidenceStructure, question), [])
        self.assertTrue(validate_contract(self.raw(unit=self.unit(waiting, question)), [waiting], question=question)["accepted"])

    def test_stale_question_id_hash_change_and_unknown_id_are_rejected(self):
        question = "申请保险金需要什么材料？"
        ref = self.source("申请需提供诊断证明。", role="material_list", flow="claim_application")
        selected = self.unit(ref, question)
        self.assertFalse(validate_contract(self.raw(unit=selected), [ref], question="申请保险金需要什么票据？")["accepted"])
        ref.content = "申请无需提供诊断证明。"
        blocked = validate_contract(self.raw(unit=selected), [ref], question=question)
        self.assertEqual(blocked["quoteValidation"][0]["reason"], "structured_source_hash_mismatch")

    def test_missing_question_wrong_doc_and_broken_provenance_fail_closed(self):
        ref = self.source("申请需提交诊断证明。")
        with self.assertRaisesRegex(ValueError, "actual_question"):
            reference_evidence_units(ref.content, ref.evidenceStructure)
        ref.evidenceStructure["spans"][0]["doc_id"] = "other-document"
        with self.assertRaisesRegex(ValueError, "wrong_document"):
            reference_evidence_units(ref.content, ref.evidenceStructure, "需要什么？", doc_id=ref.docId)
        ref.evidenceStructure["spans"][0]["doc_id"] = ref.docId
        ref.evidenceStructure["spans"][0]["outputEnd"] -= 1
        with self.assertRaises(ValueError):
            reference_evidence_units(ref.content, ref.evidenceStructure, "需要什么？")

    def test_plain_generic_legacy_quote_and_unit_protocol_remain_compatible(self):
        ref = Reference(docId="generic", filename="generic.txt", content="接口超时后可进行一次重试。", score=1)
        result = validate_contract(self.raw(quote="超时后可进行一次重试"), [ref])
        self.assertTrue(result["accepted"])
        self.assertNotIn("sourceSpans", result["contract"]["renderedUnits"][0])

    def test_judgment_no_list_and_already_submitted_are_not_forced_to_material_list(self):
        questions = ["申请保险金是否需要提供身份证明？", "申请保险金，仅解释身份证明要求，不需要清单。",
                     "申请保险金时，身份证明需要包含哪些内容？",
                     "申请保险金，材料全部已提交，不用列清单，只问资料不全怎么办？"]
        proof = self.source("申请保险金需要提供有效身份证明。", role="rule", flow="claim_application")
        for question in questions[:-1]:
            with self.subTest(question=question):
                result = validate_contract(self.raw(unit=self.unit(proof, question)), [proof], question=question)
                self.assertTrue(result["accepted"])
                self.assertEqual(result["structuralCoverage"]["requiredRoles"], [])
        notice = self.source("证明资料不完整时，及时一次性通知申请人补充。", role="supplement_notice", flow="claim_application")
        question = questions[-1]
        result = validate_contract(self.raw(unit=self.unit(notice, question)), [notice], question=question)
        self.assertTrue(result["accepted"])
        self.assertEqual(result["structuralCoverage"]["requiredRoles"], ["supplement_notice"])

    def test_unknown_real_world_bed_count_can_still_refuse_without_role_requirements(self):
        ref = self.source("就诊需核实指定医疗机构，资料不提供实时病床数量。", flow="treatment_qualification")
        question = "现在这家医院还有多少空病床，给我准确数量？"
        raw = json.dumps({"decision": "refuse", "reason": "insufficient", "evidence": []})
        result = validate_contract(raw, [ref], question=question)
        self.assertEqual(result["answerStatus"], "model_refusal")

    def test_named_benefit_does_not_allow_sibling_list_under_same_claim_parent(self):
        question = "申请细胞免疫医疗保险金，需要哪些材料？"
        right = self.source("3.治疗发票；4.其他事故证明。", role="material_list", flow="claim_application")
        right.evidenceStructure["clausePath"] = [{"number":"4.3.1", "title":"细胞免疫医疗保险金申请所需材料"}]
        wrong = self.source("3.基因检测发票；4.检测报告。", role="material_list", flow="claim_application")
        wrong.evidenceStructure["clausePath"] = [{"number":"4.3.2", "title":"基因检测费用保险金申请所需材料"}]
        self.assertTrue(reference_evidence_units(right.content, right.evidenceStructure, question))
        self.assertEqual(reference_evidence_units(wrong.content, wrong.evidenceStructure, question), [])
        self.assertFalse(validate_contract(self.raw(quote=wrong.content), [wrong], question=question)["accepted"])
        # The shared, unnamed parent notice is still eligible.
        notice = self.source("资料不全时一次性通知申请人补充。", role="supplement_notice", flow="claim_application")
        self.assertTrue(reference_evidence_units(notice.content, notice.evidenceStructure, question))

    def test_shared_benefit_title_does_not_override_self_contained_special_item(self):
        question = "申请逸行意外险救护车津贴，知道事故后多久要通知？除一般医疗资料外要交哪张特别收据，缺项怎么补？"
        item = self.source("5.申请救护车津贴保险金，需提供救护车费用收据；", role="material_item", flow="claim_application")
        item.evidenceStructure.update(selfContained=True,
            listTitle="意外伤害医疗保险金、救护车津贴保险金申请所需的证明和资料",
            clausePath=[{"number":"4.3", "title":"保险金申请"}])
        units = reference_evidence_units(item.content, item.evidenceStructure, question)
        self.assertEqual(len(units), 1)
        self.assertEqual(units[0]["text"], item.content)
        general = self.source("申请需要提供合同、身份证和诊断证明。", role="material_list", flow="claim_application")
        general.evidenceStructure["listTitle"] = item.evidenceStructure["listTitle"]
        self.assertEqual(reference_evidence_units(general.content, general.evidenceStructure, question), [])
        # A complete-list question can legitimately target either benefit in
        # the shared title, but not a third benefit from another list.
        for target in ("意外伤害医疗保险金", "救护车津贴保险金"):
            self.assertTrue(reference_evidence_units(general.content, general.evidenceStructure,
                                                     f"申请{target}需要哪些材料？"))
        self.assertEqual(reference_evidence_units(general.content, general.evidenceStructure,
                         "申请基因检测费用保险金需要哪些材料？"), [])

    def test_demonstrative_policy_reference_is_not_part_of_named_benefit(self):
        materials = self.source("3.医院诊断证明；4.医疗票据及医保补偿证明；5.其他资料。",
                                role="material_list", flow="claim_application")
        materials.evidenceStructure["listTitle"] = (
            "阿尔茨海默病指定药品费用保险金、阿尔茨海默病指定检测医疗保险金、"
            "轻度阿尔茨海默病保险金、严重阿尔茨海默病保险金申请所需的证明和资料")
        for prefix in ("这份", "这一份", "该项", "这款合同的", ""):
            with self.subTest(prefix=prefix):
                question = f"申请{prefix}阿尔茨海默病保险金，除了合同和身份证，还要什么诊断证明、医疗票据和医保补偿证明？材料不全怎么办？"
                self.assertEqual(question_policy(question)["namedBenefit"], "阿尔茨海默病")
                self.assertTrue(reference_evidence_units(materials.content, materials.evidenceStructure, question))
        # Removing only referential words must retain a genuinely different
        # benefit name, including its medical/expense qualifier.
        wrong = "申请这份基因检测费用保险金，需要哪些材料？"
        self.assertEqual(reference_evidence_units(materials.content, materials.evidenceStructure, wrong), [])

    def test_except_contract_and_identity_is_scope_not_a_completion_claim(self):
        question = "申请这份医疗保险金，除了合同和身份证，还要什么诊断证明、医疗票据？材料不全怎么办？"
        policy = question_policy(question)
        self.assertEqual(policy["providedKinds"], [])
        self.assertEqual(policy["excludedKinds"], ["contract", "identity"])
        text = "申请所需资料：1.保险合同；2.身份证明；3.诊断证明；4.其他事故证明。"
        values = ["1.保险合同；", "2.身份证明；", "3.诊断证明；", "4.其他事故证明。"]
        kinds = ["contract", "identity", "medical", "other_proof"]
        items = [{"start":text.index(v),"end":text.index(v)+len(v),"kind":k} for v,k in zip(values,kinds)]
        ref = self.source(text, role="material_list", flow="claim_application", items=items)
        units = reference_evidence_units(text, ref.evidenceStructure, question)
        self.assertNotIn("1.保险合同", units[0]["text"])
        self.assertNotIn("2.身份证明", units[0]["text"])
        self.assertIn("3.诊断证明", units[0]["text"])
        self.assertIn("4.其他事故证明", units[0]["text"])
        # Asking permission to omit an identity document is a judgment question,
        # not an explicit instruction to omit it from this answer's evidence.
        self.assertEqual(question_policy("申请保险金，身份证能否不交？")["excludedKinds"], [])


if __name__ == "__main__":
    unittest.main()
