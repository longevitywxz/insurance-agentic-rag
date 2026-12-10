"""The generated source catalog is evidence, never evaluation labels."""

import unittest

from app.business import insurance
from app.services.answer_contract import evidence_units


class InsuranceUnitPromptTests(unittest.TestCase):
    def test_unit_catalog_occurs_once_and_does_not_duplicate_raw_evidence(self):
        text = "## 等待期\n等待期为30日。需先经过基本医保结算。"
        body = insurance.Ask(productId="TEACH-MED-01", productVersion="v1",
                             claimType="inpatient", question="等待期起点和医保结算要求是什么？", live=True)
        evidence = [{"quote": text, "version": "v1", "chapterId": "custom:waiting"}]
        system, user = insurance.insurance_model_prompt(body, evidence, ["effectiveOn"])
        for item in evidence_units(text):
            self.assertIn(item["unit"], user)
            self.assertEqual(user.count(item["text"]), 1)
        self.assertIn('"unit"', system)
        self.assertIn("允许同一source的多个不同unit", system)
        self.assertIn("只选一个结论而漏掉前提不算完整", system)
        self.assertNotIn("necessaryPoints", user)
        self.assertNotIn("gold", user)
        self.assertIn(body.question, user)

    def test_prompt_retains_rule_explanation_and_unknown_fact_refusal_boundaries(self):
        self.assertIn("解释规则不要求客户已经满足该规则", insurance.INSURANCE_SYSTEM)
        self.assertIn("应refuse，不估算、不补常识", insurance.INSURANCE_SYSTEM)
        self.assertIn("每项只能有unit或quote其中一种", insurance.INSURANCE_SYSTEM)
        self.assertIn("不能改写、拼接", insurance.INSURANCE_SYSTEM)


if __name__ == "__main__":
    unittest.main()
