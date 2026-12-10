"""Prompt/contract boundaries only; these tests do not assert real model quality."""
import importlib.util,json,unittest
from pathlib import Path
from app.business import insurance
from app.models.schemas import Reference
from app.services.answer_contract import validate_contract


class InsurancePromptTests(unittest.TestCase):
    def test_insurance_prompt_separates_rule_explanation_from_missing_case_facts(self):
        body=insurance.Ask(productId='TEACH-MED-01',productVersion='v1',claimType='inpatient',question='缺生效日期时，能解释等待期规则吗？',live=True)
        evidence=[{'quote':'## 等待期及边界\n示例疾病等待期30自然日，应共同核对保单生效日与就诊日。','version':'v1','chapterId':'custom-source:boundary'}]
        system,user=insurance.insurance_model_prompt(body,evidence,['effectiveOn'])
        self.assertNotIn('只在资料明确支持问题所需全部事实、条件和时点时选answer',system)
        self.assertNotIn('关键条件缺失或冲突且无优先级时选refuse',system)
        self.assertIn('解释规则不要求客户已经满足该规则',system)
        self.assertIn('应refuse，不估算、不补常识',system)
        self.assertIn('逐一回答问题的各个部分',system)
        self.assertIn('字段核实要求不等于字段的具体规则',system)
        self.assertIn('"source": 1, "chapter": "等待期及边界"',user)
        self.assertIn('effectiveOn',user);self.assertIn(body.question,user)
        self.assertNotIn('necessaryPoints',user);self.assertNotIn('gold',user)

    def test_contract_does_not_upgrade_an_old_refusal_or_repair_missing_selections(self):
        refs=[Reference(chunkId='c1',docId='d',filename='d',content='约定住院医疗是本版本教学范围。',score=1)]
        refusal='{"decision":"refuse","reason":"insufficient","evidence":[]}'
        checked=validate_contract(refusal,refs)
        self.assertEqual(checked['answerStatus'],'model_refusal');self.assertFalse(checked['accepted'])
        raw=json.dumps({'decision':'answer','reason':'evidence','relation':'rule','evidence':[{'source':1,'quote':'约定住院医疗'}]},ensure_ascii=False)
        checked=validate_contract(raw,refs)
        self.assertEqual(len(checked['contract']['evidence']),1)
        self.assertEqual(checked['contract']['evidence'][0]['quote'],'约定住院医疗')
        self.assertNotIn('机构',checked['answer'])

    def test_helper_known_controls_and_previous_context_do_not_touch_new_data(self):
        from evaluation import scoring as module




        prior={'productVersion':'v1','statements':{'eventOn':'2026-11-01'}}
        payload=module.initial_payload({'previousInput':prior})
        self.assertEqual(payload['turns'][0]['input'],prior)
        payload['turns'][0]['input']['statements']['eventOn']='changed'
        self.assertEqual(prior['statements']['eventOn'],'2026-11-01')
        full={'turns':[{'input':prior}],'answer':'historical explanation'}
        self.assertEqual(module.initial_payload({'initialPayload':full}),full)


if __name__=='__main__':unittest.main()
