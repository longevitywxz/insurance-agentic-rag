"""Only exact valid source/unit repetition may be normalized, after raw bounds."""
import json
import unittest
from unittest.mock import patch

from app.models.schemas import Reference
from app.services import answer_contract as ac


class ExactUnitDuplicateTests(unittest.TestCase):
    text='申请材料须齐全。等待期按生效日计算。'

    def refs(self,*texts):
        return [Reference(docId=f'd{i}',filename='bound',content=t,score=1) for i,t in enumerate(texts or (self.text,),1)]

    def item(self,index=0,source=1,text=None):
        return {'source':source,'unit':ac.evidence_units(text or self.text)[index]['unit']}

    def raw(self,*items):
        return json.dumps({'decision':'answer','reason':'evidence','relation':'rule','evidence':list(items)},ensure_ascii=False)

    def invalid(self,*items,refs=None):
        result=ac.validate_contract(self.raw(*items),refs or self.refs())
        self.assertEqual(result['answerStatus'],'evidence_contract_invalid')
        self.assertFalse(result['accepted'])
        return result

    def test_exact_valid_unit_repeat_is_removed_with_per_item_provenance(self):
        item=self.item()
        result=ac.validate_contract(self.raw(item,item),self.refs())
        self.assertTrue(result['accepted'])
        self.assertEqual(result['answer'].count('申请材料须齐全'),1)
        self.assertEqual(len(result['contract']['evidence']),1)
        self.assertEqual(len(result['contract']['selectedUnits']),1)
        self.assertEqual([q['inputSelection'] for q in result['quoteValidation']],[1,2])
        self.assertTrue(all('sourceSha256' in q for q in result['quoteValidation']))
        self.assertEqual(result['quoteValidation'][1]['method'],'catalog_unit_duplicate_removed')
        removed=result['removedDuplicates'][0]
        self.assertEqual((removed['inputSelection'],removed['duplicateOf']),(2,1))
        self.assertEqual((removed['source'],removed['unit']),(1,item['unit']))

    def test_deduplication_preserves_first_selection_order(self):
        a,b=self.item(),self.item(1)
        result=ac.validate_contract(self.raw(b,a,b),self.refs())
        self.assertTrue(result['accepted'])
        self.assertEqual([x['quote'] for x in result['contract']['evidence']],
                         ['等待期按生效日计算。','申请材料须齐全。'])
        self.assertEqual(result['removedDuplicates'][0]['duplicateOf'],1)
        self.assertEqual(result['removedDuplicates'][0]['inputSelection'],3)

    def test_eight_raw_items_can_normalize_but_nine_cannot_bypass_raw_bound(self):
        item=self.item()
        result=ac.validate_contract(self.raw(*([item]*8)),self.refs())
        self.assertTrue(result['accepted'])
        self.assertEqual(len(result['removedDuplicates']),7)
        self.assertEqual(len(result['quoteValidation']),8)
        invalid=self.invalid(*([item]*9))
        self.assertEqual(invalid['removedDuplicates'],[])
        self.assertEqual(invalid['quoteValidation'],[])

    def test_duplicate_unknown_unit_and_out_of_range_source_do_not_become_valid(self):
        item={'source':1,'unit':'u1-000000000000'}
        self.invalid(item,item)
        outside=self.item(source=2)
        self.invalid(outside,outside)

    def test_wrong_source_unit_is_validated_even_if_repeated(self):
        item=self.item(source=2)
        self.invalid(item,item,refs=self.refs(self.text,'别的来源只有一条材料要求。'))

    def test_valid_duplicate_does_not_hide_later_unknown_selection(self):
        result=self.invalid(self.item(),self.item(),{'source':1,'unit':'u1-000000000000'})
        self.assertEqual(len(result['removedDuplicates']),1)
        self.assertEqual(result['quoteValidation'][-1]['reason'],'unit_not_in_cited_source')

    def test_identical_quotes_are_still_rejected(self):
        item={'source':1,'quote':'申请材料须齐全。'}
        result=self.invalid(item,item)
        self.assertEqual(result['removedDuplicates'],[])

    def test_unit_and_quote_alias_of_the_same_span_is_still_rejected(self):
        result=self.invalid(self.item(),{'source':1,'quote':'申请材料须齐全。'})
        self.assertEqual(result['quoteValidation'][-1]['reason'],'duplicate_resolved_source_span')

    def test_distinct_selectors_cannot_use_dedup_to_bypass_canonical_span_guard(self):
        entries=[{'unit':'u1-111111111111','text':self.text,'sourceStart':0,'sourceEnd':len(self.text)},
                 {'unit':'u2-222222222222','text':self.text,'sourceStart':0,'sourceEnd':len(self.text)}]
        with patch.object(ac,'evidence_units',return_value=entries):
            result=self.invalid({'source':1,'unit':entries[0]['unit']},{'source':1,'unit':entries[1]['unit']})
        self.assertEqual(result['quoteValidation'][-1]['reason'],'duplicate_resolved_source_span')
        self.assertEqual(result['removedDuplicates'],[])

    def test_changed_numbers_negation_or_content_keep_stale_id_rejected(self):
        text='等待期为30日，不承担期间责任。';item=self.item(text=text)
        for changed in [text.replace('30','90'),text.replace('不承担','承担'),text+'其他规则。']:
            with self.subTest(changed=changed):self.invalid(item,item,refs=self.refs(changed))

    def test_selection_types_and_mixed_fields_are_not_relaxed(self):
        item=self.item()
        for malformed in [{**item,'source':True},{**item,'source':1.0},{**item,'quote':None},{**item,'text':'改写'}]:
            with self.subTest(malformed=malformed):self.invalid(malformed,malformed)

    def test_nonduplicate_answer_and_refusal_keep_empty_normalization_audit(self):
        result=ac.validate_contract(self.raw(self.item(),self.item(1)),self.refs())
        self.assertTrue(result['accepted'])
        self.assertEqual(result['removedDuplicates'],[])
        self.assertEqual(len(result['contract']['renderedUnits']),2)
        refusal=ac.validate_contract('{"decision":"refuse","reason":"insufficient","evidence":[]}',self.refs())
        self.assertEqual(refusal['answerStatus'],'model_refusal')
        self.assertEqual(refusal['removedDuplicates'],[])


if __name__=='__main__':unittest.main()
