"""Composite references must remain exact immutable-parent excerpts."""
import copy
import hashlib
import unittest

from app.business.insurance_retrieval import _validate_structured_spans
from app.services.providers import ProviderError


class CompositeProvenanceTests(unittest.TestCase):
    def setUp(self):
        self.parts = [
            dict(part_id="p2", doc_id="product-v1", page=2, text="前置说明。已取得医疗补偿的，"),
            dict(part_id="p3", doc_id="product-v1", page=3, text="按约定比例给付。其他说明。"),
        ]
        self.text = "已取得医疗补偿的，\n按约定比例给付。"
        first = self.parts[0]["text"].index("已")
        end = self.parts[1]["text"].index("其他")
        self.reference = dict(text=self.text, structure={
            "contentSha256": hashlib.sha256(self.text.encode()).hexdigest()}, spans=[
                dict(part_id="p2", doc_id="product-v1", page=2,
                     part_start=first, part_end=len(self.parts[0]["text"]),
                     outputStart=0, outputEnd=len(self.parts[0]["text"]) - first),
                dict(part_id="p3", doc_id="product-v1", page=3,
                     part_start=0, part_end=end,
                     outputStart=len(self.text) - end, outputEnd=len(self.text)),
            ])

    def test_two_page_rule_preserves_both_exact_slices(self):
        _validate_structured_spans(self.reference, self.parts)

    def test_missing_parent_wrong_page_changed_fact_or_unbound_text_rejected(self):
        variants = []
        wrong = copy.deepcopy(self.reference)
        wrong["spans"][0]["part_id"] = "unverified"
        variants.append(wrong)
        wrong = copy.deepcopy(self.reference)
        wrong["spans"][0]["page"] = 5
        variants.append(wrong)
        wrong = copy.deepcopy(self.reference)
        wrong["text"] = wrong["text"].replace("已取得", "未取得")
        variants.append(wrong)
        wrong = copy.deepcopy(self.reference)
        wrong["text"] += "全部报销。"
        variants.append(wrong)
        for wrong in variants:
            with self.subTest(wrong=wrong), self.assertRaises(ProviderError):
                _validate_structured_spans(wrong, self.parts)

    def test_metadata_hash_is_bound_to_exact_quote(self):
        wrong = copy.deepcopy(self.reference)
        wrong["structure"]["contentSha256"] = "0" * 64
        with self.assertRaises(ProviderError):
            _validate_structured_spans(wrong, self.parts)


if __name__ == "__main__":
    unittest.main()
