"""Offline unit-selector boundaries, not a model-completeness benchmark."""

import json
import unittest

from app.models.schemas import Reference
from app.services.answer_contract import (
    evidence_units,
    render_evidence_catalog,
    validate_contract,
)


class AnswerContractUnitTests(unittest.TestCase):
    def refs(self, *texts):
        return [Reference(docId=f"d{i}", filename=f"s{i}", content=text, score=1)
                for i, text in enumerate(texts, 1)]

    def raw(self, *items, **overrides):
        return json.dumps({"decision": "answer", "reason": "evidence",
                           "relation": "rule", "evidence": list(items),
                           **overrides}, ensure_ascii=False)

    def selected(self, text, index=0, source=1):
        return {"source": source, "unit": evidence_units(text)[index]["unit"]}

    def rejected(self, raw, *texts):
        result = validate_contract(raw, self.refs(*texts))
        self.assertFalse(result["accepted"])
        self.assertEqual(result["answerStatus"], "evidence_contract_invalid")
        return result

    def test_catalog_ids_are_deterministic_and_every_offset_is_original(self):
        text = "  条款版本说明。\n申请材料应齐全。  "
        units = evidence_units(text)
        self.assertEqual(units, evidence_units(text))
        self.assertEqual(len(units), 2)
        for index, unit in enumerate(units, 1):
            self.assertRegex(unit["unit"], rf"^u{index}-[0-9a-f]{{12}}$")
            self.assertEqual(unit["text"], text[unit["sourceStart"]:unit["sourceEnd"]])

    def test_pdf_newlines_do_not_fragment_a_single_sentence(self):
        text = "等待期从生效当日\n  起计算30\n  日。被保险人因意外\n伤害就诊无等待期。"
        units = evidence_units(text)
        self.assertEqual(len(units), 2)
        self.assertIn("30\n  日", units[0]["text"])
        self.assertIn("意外\n伤害", units[1]["text"])

    def test_direct_exception_stays_in_one_contiguous_nonoverlapping_rule(self):
        text = "等待期为30日。\n  但意外伤害无等待期。除此以外需核实日期。申请应提供身份证明。"
        units = evidence_units(text)
        self.assertEqual(len(units), 2)
        self.assertEqual(units[0]["text"], "等待期为30日。\n  但意外伤害无等待期。除此以外需核实日期。")
        self.assertLessEqual(units[0]["sourceEnd"], units[1]["sourceStart"])
        self.assertEqual(units[0]["text"], text[units[0]["sourceStart"]:units[0]["sourceEnd"]])

    def test_catalog_places_ids_next_to_each_original_body_once(self):
        text = "本条专门说明等待期30日。其他条款单独列出材料要求。"
        units = evidence_units(text)
        rendered = render_evidence_catalog([{"quote": text}])
        for unit in units:
            self.assertEqual(rendered.count(unit["text"]), 1)
            self.assertIn(f"[unit={unit['unit']}] {unit['text']}", rendered)
        self.assertEqual(rendered.count("[source=1]"), 1)
        self.assertEqual(render_evidence_catalog([]), "")

    def test_two_distant_units_from_one_source_are_both_rendered(self):
        text = "需先经过基本医保结算。无关条款说明。给付比例为80%。"
        first, last = self.selected(text), self.selected(text, 2)
        result = validate_contract(self.raw(first, last), self.refs(text))
        self.assertTrue(result["accepted"])
        self.assertEqual(len(result["contract"]["evidence"]), 2)
        self.assertEqual([item["source"] for item in result["contract"]["evidence"]], [1, 1])
        self.assertEqual([item["quote"] for item in result["contract"]["evidence"]],
                         ["需先经过基本医保结算。", "给付比例为80%。"])
        self.assertNotIn("无关条款", result["answer"])
        self.assertEqual(len(result["contract"]["selectedUnits"]), 2)
        self.assertTrue(all(item["method"] == "catalog_unit" for item in result["quoteValidation"]))

    def test_unit_rendering_preserves_numbers_negation_and_pdf_layout(self):
        text = "版本编号为ABC-301。等待期为３０\n日，不承担该期间的疾病责任。"
        result = validate_contract(self.raw(self.selected(text, 1)), self.refs(text))
        self.assertTrue(result["accepted"])
        unit = result["contract"]["renderedUnits"][0]
        self.assertEqual(unit["text"], text[unit["sourceStart"]:unit["sourceEnd"]])
        self.assertIn("３０\n日，不承担", result["answer"])
        self.assertNotIn("unit", result["contract"]["evidence"][0])

    def test_duplicate_unit_is_normalized_after_actual_source_validation(self):
        text = "申请材料应齐全。"
        item = self.selected(text)
        result = validate_contract(self.raw(item, item), self.refs(text))
        self.assertTrue(result['accepted'])
        self.assertEqual(len(result['contract']['renderedUnits']), 1)
        self.assertEqual(len(result['removedDuplicates']), 1)
        self.assertEqual(result['removedDuplicates'][0]['duplicateOf'], 1)

    def test_unknown_well_formed_unit_is_rejected(self):
        result = self.rejected(self.raw({"source": 1, "unit": "u1-000000000000"}), "申请材料应齐全。")
        self.assertEqual(result["quoteValidation"][0]["reason"], "unit_not_in_cited_source")

    def test_unit_cannot_be_moved_to_a_different_source(self):
        first, second = "等待期为30日。", "需提交身份证明。"
        result = self.rejected(self.raw(self.selected(first, source=2)), first, second)
        self.assertEqual(result["quoteValidation"][0]["reason"], "unit_not_in_cited_source")

    def test_source_out_of_range_is_rejected_before_catalog_lookup(self):
        text = "等待期为30日。"
        result = self.rejected(self.raw(self.selected(text, source=2)), text)
        self.assertEqual(result["quoteValidation"][0]["reason"], "source_out_of_range")

    def test_stale_ids_fail_after_numeric_negation_version_or_identifier_change(self):
        original = "版本v3产品编号ABC-301，等待期为30日，不承担等待期内疾病责任。"
        item = self.selected(original)
        mutations = [original.replace("30日", "90日"), original.replace("不承担", "承担"),
                     original.replace("v3", "v4"), original.replace("ABC-301", "ABC-302"),
                     original.replace("30日", "３０日")]
        for changed in mutations:
            with self.subTest(changed=changed):
                self.rejected(self.raw(item), changed)

    def test_whitespace_changes_also_invalidate_stale_catalog_ids(self):
        text = "等待期为30日。"
        self.rejected(self.raw(self.selected(text)), "等待期为30\n日。")

    def test_reordering_source_text_invalidates_old_id(self):
        text = "需提交身份证明。等待期为30日。"
        self.rejected(self.raw(self.selected(text, 1)), "等待期为30日。需提交身份证明。")

    def test_strict_source_and_unit_types_and_300_series_ids(self):
        text = "产品编号为ABC-301，金额为300元。"
        unit = evidence_units(text)[0]["unit"]
        for item in [{"source": True, "unit": unit}, {"source": "1", "unit": unit},
                     {"source": 1.0, "unit": unit}, {"source": 0, "unit": unit},
                     {"source": 301, "unit": unit}, {"source": 1, "unit": 301},
                     {"source": 1, "unit": "u1-301"}, {"source": 1, "unit": True}]:
            with self.subTest(item=item):
                self.rejected(self.raw(item), text)

    def test_selector_requires_exactly_one_of_unit_or_legacy_quote(self):
        text = "等待期为30日。"
        self.rejected(self.raw({**self.selected(text), "quote": text}), text)
        self.rejected(self.raw({**self.selected(text), "quote": None}), text)
        self.rejected(self.raw({"source": 1, "quote": text, "unit": None}), text)
        self.rejected(self.raw({"source": 1}), text)
        self.rejected(self.raw({"source": 1, "unit": None, "quote": None}), text)

    def test_unit_does_not_allow_model_generated_text_or_extra_fields(self):
        text = "等待期为30日。"
        self.rejected(self.raw({**self.selected(text), "text": "等待期为90日。"}), text)

    def test_legacy_and_unit_resolving_to_the_same_span_are_duplicate(self):
        text = "等待期为30日。其他规定。"
        result = self.rejected(self.raw(self.selected(text), {"source": 1, "quote": "等待期为30日。"}), text)
        self.assertEqual(result["quoteValidation"][-1]["reason"], "duplicate_resolved_source_span")

    def test_two_legacy_quotes_expanding_to_identical_rule_are_duplicate(self):
        text = "等待期为30日，起点是合同生效当日。"
        result = self.rejected(self.raw({"source": 1, "quote": "等待期为30日"},
                                        {"source": 1, "quote": "合同生效当日"}), text)
        self.assertEqual(result["quoteValidation"][-1]["reason"], "duplicate_resolved_source_span")

    def test_distinct_legacy_quotes_in_same_source_are_compatible(self):
        text = "等待期为30日。需提交身份证明。"
        result = validate_contract(self.raw({"source": 1, "quote": "等待期为30日。"},
                                             {"source": 1, "quote": "需提交身份证明。"}), self.refs(text))
        self.assertTrue(result["accepted"])
        self.assertEqual(result["contract"]["selectedUnits"], [])

    def test_discontinuous_legacy_quote_still_cannot_be_stitched(self):
        text = "等待期为30日。无关说明。需提交身份证明。"
        self.rejected(self.raw({"source": 1, "quote": "等待期为30日。需提交身份证明。"}), text)

    def test_repeated_text_can_be_explicitly_selected_by_offset_but_quote_is_ambiguous(self):
        text = "等待期为30日。其他规定。等待期为30日。"
        units = evidence_units(text)
        self.assertNotEqual(units[0]["unit"], units[2]["unit"])
        self.rejected(self.raw({"source": 1, "quote": "等待期为30日。"}), text)
        result = validate_contract(self.raw(self.selected(text, 2)), self.refs(text))
        self.assertTrue(result["accepted"])
        self.assertEqual(result["contract"]["renderedUnits"][0]["sourceStart"], units[2]["sourceStart"])

    def test_valid_protocol_does_not_auto_complete_omitted_conditions(self):
        text = "需先经过基本医保结算。给付比例为80%。"
        result = validate_contract(self.raw(self.selected(text, 1)), self.refs(text))
        self.assertTrue(result["accepted"])
        self.assertEqual(len(result["contract"]["renderedUnits"]), 1)
        self.assertNotIn("基本医保结算", result["answer"])

    def test_refusal_does_not_select_units_and_answer_still_has_limit(self):
        text = "等待期为30日。"
        self.rejected(self.raw(self.selected(text), decision="refuse", reason="insufficient", relation=None), text)
        many = "".join(f"规则{i}应核实。" for i in range(9))
        self.rejected(self.raw(*(self.selected(many, i) for i in range(9))), many)
        result = validate_contract('{"decision":"refuse","reason":"insufficient","evidence":[]}', self.refs(text))
        self.assertEqual(result["answerStatus"], "model_refusal")


if __name__ == "__main__":
    unittest.main()
