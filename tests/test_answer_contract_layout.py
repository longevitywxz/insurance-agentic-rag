"""Traceable PDF layout tolerance, never a semantic quote-repair mechanism.

The waiting-period excerpt is from the official 4039Z-1 PDF page 2, retained
from the 2026-12-02 live failure. All tests are offline; no model is invoked.
"""
import hashlib
import json
import unittest

from app.models.schemas import Reference
from app.services.answer_contract import rule_units, validate_contract
from app.business.insurance_collaboration_graph import assess_candidate


PDF_WAITING_RULE = (
    " 1.2.1  等待期       从本合同生效当日起（含当日）90 日内，被保险人经医院 1确诊为本合同所定\n\n"
    "              义的“恶性肿瘤——重度”，我们不承担保险责任，将退还您所支付的本合同\n"
    "               的保险费，本合同终止，这90 日的时间称为等待期。被保险人因意外伤害 2发\n\n"
    "              生上述情形的，无等待期。"
)
PDF_MODEL_QUOTE = (
    "1.2.1  等待期       从本合同生效当日起（含当日）90 日内，被保险人经医院 1确诊为本合同所定义的"
    "“恶性肿瘤——重度”，我们不承担保险责任，将退还您所支付的本合同的保险费，本合同终止，"
    "这90 日的时间称为等待期。被保险人因意外伤害 2发生上述情形的，无等待期。"
)


class AnswerContractLayoutTests(unittest.TestCase):
    def refs(self, *texts):
        return [Reference(docId=f"doc-{i}", filename=f"source-{i}", content=text, score=1)
                for i, text in enumerate(texts, 1)]

    def raw(self, quote, source=1):
        return json.dumps({"decision":"answer","reason":"evidence","relation":"rule",
                           "evidence":[{"source":source,"quote":quote}]}, ensure_ascii=False)

    def checked(self, text, quote):
        return validate_contract(self.raw(quote), self.refs(text))

    def assert_rejected(self, text, quote, reason=None):
        result=self.checked(text,quote)
        self.assertEqual(result["answerStatus"],"evidence_contract_invalid")
        self.assertFalse(result["accepted"])
        if reason is not None:
            self.assertEqual(result["quoteValidation"][-1]["reason"],reason)
        return result

    def test_literal_exact_keeps_original_contract_quote_and_offsets(self):
        text="前言。等待期为30日。后文。"
        quote="等待期为30日。"
        result=self.checked(text,quote)
        self.assertTrue(result["accepted"])
        self.assertEqual(result["contract"]["evidence"][0]["quote"],quote)
        audit=result["quoteValidation"][0]
        self.assertEqual(audit["method"],"literal_exact")
        self.assertEqual(text[audit["sourceStart"]:audit["sourceEnd"]],quote)
        self.assertEqual(audit["sourceSha256"],hashlib.sha256(text.encode()).hexdigest())

    def test_real_pdf_line_wrap_maps_to_original_source_and_renders_that_source(self):
        self.assertNotIn(PDF_MODEL_QUOTE,PDF_WAITING_RULE)
        result=self.checked(PDF_WAITING_RULE,PDF_MODEL_QUOTE)
        self.assertTrue(result["accepted"])
        audit=result["quoteValidation"][0]
        self.assertEqual(audit["method"],"layout_whitespace_only")
        self.assertIn("所定\n\n              义",PDF_WAITING_RULE[audit["sourceStart"]:audit["sourceEnd"]])
        rendered=result["contract"]["renderedUnits"][0]
        self.assertEqual(rendered["text"],PDF_WAITING_RULE[rendered["sourceStart"]:rendered["sourceEnd"]])
        self.assertIn("意外伤害 2发\n\n              生",rendered["text"])
        self.assertEqual(result["contract"]["evidence"][0]["quote"],PDF_MODEL_QUOTE)

    def test_rule_expansion_uses_source_span_and_keeps_attached_exception(self):
        text="保单说明。等待期为30\n  日。\n  但意外伤害无等待期。其他规定。"
        result=self.checked(text,"等待期为30日。")
        self.assertTrue(result["accepted"])
        rendered=result["contract"]["renderedUnits"][0]
        self.assertIn("但意外伤害无等待期。",rendered["text"])
        self.assertEqual(rendered["text"],text[rendered["sourceStart"]:rendered["sourceEnd"]])
        self.assertEqual(rule_units(text,"等待期为30日。"),rendered["text"])

    def test_whitespace_between_ascii_digits_does_not_join_a_new_number(self):
        self.assert_rejected("等待期为1 0日。","等待期为10日。")
        self.assert_rejected("等待期为1\n 0日。","等待期为10日。")
        self.assert_rejected("等待期为10日。","等待期为1 0日。")

    def test_whitespace_between_ascii_letters_does_not_join_a_new_identifier(self):
        self.assert_rejected("产品代码为A B。","产品代码为AB。")
        self.assert_rejected("产品代码为AB。","产品代码为A\n B。")

    def test_ascii_separator_runs_can_collapse_without_joining_tokens(self):
        result=self.checked("产品代码为A\t \nB。","产品代码为A B。")
        self.assertTrue(result["accepted"])
        self.assertIn("A\t \nB",result["contract"]["renderedUnits"][0]["text"])

    def test_decimal_or_identifier_punctuation_boundaries_are_conservative(self):
        self.assert_rejected("保险金额为1 .0万元。","保险金额为1.0万元。")
        self.assert_rejected("产品代码为A - B。","产品代码为A-B。")

    def test_numbers_units_negation_and_punctuation_are_never_repaired(self):
        for text,quote in [
            ("等待期为30 日。","等待期为90日。"),
            ("等待期为30 日。","等待期为30月。"),
            ("此情形不\n 承担责任。","此情形承担责任。"),
            ("此情形承担责任。","此情形不承担责任。"),
            ("适用条件甲；乙。","适用条件甲，乙。"),
        ]:
            with self.subTest(text=text,quote=quote):self.assert_rejected(text,quote)

    def test_column_noise_is_not_a_spelling_correction(self):
        self.assert_rejected("需提供药品明细处\n料 方。","需提供药品明细处方。")

    def test_quote_is_checked_only_in_its_numbered_source(self):
        refs=self.refs("本来源仅含免责条款。","等待期为30 日。")
        result=validate_contract(self.raw("等待期为30日。",source=1),refs)
        self.assertFalse(result["accepted"])
        self.assertTrue(validate_contract(self.raw("等待期为30日。",source=2),refs)["accepted"])

    def test_source_out_of_range_is_rejected(self):
        result=validate_contract(self.raw("等待期为30日。",source=2),self.refs("等待期为30日。"))
        self.assertEqual(result["quoteValidation"][0]["reason"],"source_out_of_range")

    def test_repeated_literal_quote_is_ambiguous_and_rejected(self):
        self.assert_rejected("等待期为30日。其他规定。等待期为30日。","等待期为30日。","ambiguous_quote_span")

    def test_repeated_layout_normalized_quote_is_ambiguous_and_rejected(self):
        self.assert_rejected("等待期为30 日。其他规定。等待期 为30 日。","等待期为30日。","ambiguous_quote_span")

    def test_unique_literal_match_has_priority_over_a_layout_only_alternative(self):
        result=self.checked("等待期为30日。另一段：等待期 为30 日。","等待期为30日。")
        self.assertTrue(result["accepted"])
        self.assertEqual(result["quoteValidation"][0]["method"],"literal_exact")

    def test_unicode_layout_spaces_are_supported_but_ascii_boundaries_remain(self):
        for whitespace in ["\u00a0","\u2009","\u202f","\u3000","\u2028"]:
            with self.subTest(whitespace=ascii(whitespace)):
                self.assertTrue(self.checked(f"申请{whitespace}材料应齐全。","申请材料应齐全。")["accepted"])
                self.assert_rejected(f"等待期为1{whitespace}0日。","等待期为10日。")

    def test_zero_width_format_characters_are_not_silently_removed(self):
        for char in ["\u200b","\ufeff","\u2060"]:
            with self.subTest(char=ascii(char)):
                self.assert_rejected(f"申请{char}材料应齐全。","申请材料应齐全。")

    def test_record_separators_are_not_treated_as_pdf_layout_whitespace(self):
        for char in ["\x1c","\x1d","\x1e","\x1f"]:
            with self.subTest(char=ascii(char)):
                self.assert_rejected(f"申请{char}材料应齐全。","申请材料应齐全。")

    def test_fullwidth_digits_and_case_are_not_normalized(self):
        self.assert_rejected("等待期为３０ 日。","等待期为30日。")
        self.assert_rejected("产品代码为ABCD。","产品代码为abcd。")

    def test_unicode_numbers_never_merge_across_layout_whitespace(self):
        for left,right in [("１","０"),("١","٠"),("۱","۰"),("𝟙","𝟘"),("一","〇")]:
            with self.subTest(left=left,right=right):
                self.assert_rejected(f"保额为{left} {right}万元。",f"保额为{left}{right}万元。")
                self.assert_rejected(f"保额为{left}{right}万元。",f"保额为{left}\n {right}万元。")

    def test_unicode_non_cjk_identifiers_never_merge(self):
        for left,right in [("Α","Β"),("А","Б"),("Ａ","Ｂ"),("é","x"),("ا","ب")]:
            with self.subTest(left=left,right=right):
                self.assert_rejected(f"产品代码为{left} {right}。",f"产品代码为{left}{right}。")
                self.assertTrue(self.checked(f"产品代码为{left}\n\t{right}。",f"产品代码为{left} {right}。")["accepted"])

    def test_unicode_combining_marks_cannot_attach_across_whitespace(self):
        self.assert_rejected("产品代码为e \u0301x。","产品代码为e\u0301x。")
        self.assert_rejected("产品代码为e\u0301 x。","产品代码为e\u0301x。")
        self.assert_rejected("产品代码为保 \u0301险。","产品代码为保\u0301险。")
        self.assert_rejected("产品代码为e\u0301x。","产品代码为éx。")

    def test_unicode_decimal_separators_cannot_form_a_new_number(self):
        self.assert_rejected("保额为١ ٫ ٠万元。","保额为١٫٠万元。")
        self.assert_rejected("保额为１ ． ０万元。","保额为１．０万元。")

    def test_cjk_layout_breaks_still_match_without_any_shape_normalization(self):
        self.assertTrue(self.checked("保险条\n 款保持原文。","保险条款保持原文。")["accepted"])
        self.assert_rejected("保额为１万元。","保额为1万元。")

    def test_whitespace_only_quote_is_rejected(self):
        self.assert_rejected("前文。\n    \n后文。","    ")

    def test_refusal_schema_and_evidence_rules_are_unchanged(self):
        legal='{"decision":"refuse","reason":"insufficient","evidence":[]}'
        result=validate_contract(legal,self.refs(PDF_WAITING_RULE))
        self.assertEqual(result["answerStatus"],"model_refusal")
        self.assertEqual(result["quoteValidation"],[])
        mixed=json.dumps({"decision":"refuse","reason":"insufficient","relation":"rule","evidence":[{"source":1,"quote":PDF_MODEL_QUOTE}]},ensure_ascii=False)
        self.assertEqual(validate_contract(mixed,self.refs(PDF_WAITING_RULE))["answerStatus"],"evidence_contract_invalid")

    def test_collaboration_candidate_guard_accepts_layout_but_not_source_mismatch(self):
        state={"raw":self.raw(PDF_MODEL_QUOTE),"scope":{"allowedSourceId":"official-clause","productVersion":"v1"},
               "last_retrieval":{"evidence":[{"sourceId":"official-clause","version":"v1","quote":PDF_WAITING_RULE}]}}
        self.assertEqual(assess_candidate(state)["status"],"answered")
        state["last_retrieval"]["evidence"][0]["sourceId"]="another-source"
        self.assertEqual(assess_candidate(state)["status"],"invalid")


if __name__=="__main__":unittest.main()
