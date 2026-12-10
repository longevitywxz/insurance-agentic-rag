"""Complete consequences and focused list rules, with original-source bounds."""
import hashlib
import json
import unittest

from app.models.schemas import Reference
from app.services.answer_contract import PROTOCOL, evidence_units, render_evidence_catalog, validate_contract


class LogicalRuleBoundaryTests(unittest.TestCase):
    def select(self, text, unit):
        raw = json.dumps({'decision':'answer','reason':'evidence','relation':'rule',
                          'evidence':[{'source':1,'unit':unit['unit']}]}, ensure_ascii=False)
        return validate_contract(raw, [Reference(docId='bound-v1', filename='policy', content=text, score=1)])

    def assert_original(self, text):
        units=evidence_units(text)
        for unit in units:
            self.assertEqual(unit['text'], text[unit['sourceStart']:unit['sourceEnd']])
        for first, second in zip(units, units[1:]):
            self.assertLessEqual(first['sourceEnd'], second['sourceStart'])
        return units

    def test_repeated_action_keeps_conditional_consequence_with_decision(self):
        text='未在约定期限内达成协议，我们有权撤销该申请。我们撤销本申请的，向您返还已交费用。其他申请单独处理。'
        units=self.assert_original(text)
        self.assertEqual(len(units),2)
        result=self.select(text,units[0])
        self.assertTrue(result['accepted'])
        self.assertIn('返还已交费用',result['answer'])
        self.assertNotIn('其他申请单独处理',result['answer'])

    def test_pdf_wrap_does_not_hide_the_same_action_followup(self):
        text='满约定期限未达成协议，我们有权解除合同。我们解\n\n  除本合同的，向您退还中止时的合同价值。'
        units=self.assert_original(text)
        self.assertEqual(len(units),1)
        self.assertEqual(units[0]['text'],text)
        self.assertIn('我们解\n\n  除本合同',self.select(text,units[0])['answer'])

    def test_unrelated_conditional_sentence_is_not_pulled_into_selected_rule(self):
        text='我们有权催交保费。我们解除本合同的，向您返还已交费用。'
        units=self.assert_original(text)
        self.assertEqual(len(units),2)
        self.assertNotIn('返还',self.select(text,units[0])['answer'])

    def test_numbered_new_clause_is_not_bound_as_a_followup(self):
        text='我们有权解除合同。4.2 我们解除本合同的，按另一规则处理。'
        self.assertEqual(len(self.assert_original(text)),2)

    def test_old_partial_boundary_id_is_rejected_rather_than_reinterpreted(self):
        first='我们有权撤销该申请。'
        text=first+'我们撤销本申请的，向您返还已交费用。'
        content_hash=hashlib.sha256(text.encode('utf-8')).hexdigest()
        old_partial_hash=hashlib.sha256(f'{PROTOCOL}\0{content_hash}\0{0}:{len(first)}'.encode('utf-8')).hexdigest()[:12]
        old_item={'unit':'u1-'+old_partial_hash}
        rejected=self.select(text,old_item)
        self.assertEqual(rejected['answerStatus'],'evidence_contract_invalid')
        self.assertEqual(rejected['quoteValidation'][0]['reason'],'unit_not_in_cited_source')
        valid=self.select(text,evidence_units(text)[0])
        self.assertTrue(valid['accepted'])
        self.assertIn('返还已交费用',valid['answer'])

    def test_list_can_select_special_document_without_the_general_material_table(self):
        text=('申请保险金应提供：\n1.保险合同；\n2.申请人身份证明；\n'
              '3.医疗原始凭证；\n4.申请院外交通补贴，需提供交通费用收据（不接受复印件）；\n'
              '5.其他证明和资料。资料不齐应一次性通知补充。')
        units=self.assert_original(text)
        special=next(u for u in units if u['text'].startswith('4.申请'))
        result=self.select(text,special)
        self.assertTrue(result['accepted'])
        self.assertIn('需提供交通费用收据（不接受复印件）',result['answer'])
        self.assertNotIn('身份证明',result['answer'])
        self.assertNotIn('医疗原始凭证',result['answer'])
        self.assertNotIn('其他证明和资料',result['answer'])
        self.assertNotIn('一次性通知',result['answer'])

    def test_plain_noun_items_keep_their_scope_leadin(self):
        text='申请门诊报销时提供：1.保险合同；\n2.身份证明；\n3.收费票据。'
        units=self.assert_original(text)
        self.assertEqual(len(units),1)
        self.assertTrue(units[0]['text'].startswith('申请门诊报销时提供'))

    def test_first_self_contained_item_can_be_selected_below_a_leadin(self):
        text='资料要求如下：\n1.申请专项补贴，需提供费用收据；\n2.其他事故证明。'
        units=self.assert_original(text)
        item=next(u for u in units if u['text'].startswith('1.申请专项'))
        self.assertNotIn('其他事故证明',self.select(text,item)['answer'])

    def test_nested_list_conditions_remain_in_same_rule(self):
        text=('申请专项服务应提供：\n1.身份证明；\n2.申请交通补贴，需同时满足（1.已完成诊治；'
              '\n2.申请人应提供交通费用收据）；\n3.其他证明。')
        units=self.assert_original(text)
        selected=next(u for u in units if u['text'].startswith('2.申请交通'))
        self.assertIn('已完成诊治',selected['text'])
        self.assertIn('申请人应提供交通费用收据',selected['text'])

    def test_decimal_money_or_section_number_does_not_become_a_list_item(self):
        text='1.2 赔偿金额为1.5万元；2.3 另行规定责任。'
        self.assertEqual(len(self.assert_original(text)),1)

    def test_exception_attached_to_selected_special_rule_is_preserved(self):
        text='申请时提供：\n1.身份证明；\n2.申请服务补贴，需提供费用收据。\n但已按约定电子核验的，无须重复提交。'
        units=self.assert_original(text)
        selected=next(u for u in units if u['text'].startswith('2.申请'))
        self.assertIn('无须重复提交',self.select(text,selected)['answer'])

    def test_same_fact_catalog_is_not_repeated_after_finer_splits(self):
        text='需要提供：1.身份证明；\n2.申请交通补贴，需提供费用收据；\n3.其他证明。'
        catalog=render_evidence_catalog([{'quote':text}])
        self.assertEqual(catalog.count('交通补贴'),1)
        for u in self.assert_original(text):
            self.assertIn(f"[unit={u['unit']}] {u['text']}",catalog)


if __name__=='__main__':unittest.main()
