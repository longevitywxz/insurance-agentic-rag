"""Retrieval rescue behavior; model quality remains separately evaluated."""
import copy
from types import SimpleNamespace
import unittest

from app.business.insurance_retrieval import MATERIALS_QUERY, chapter_role, material_list_focus, retrieve_insurance


def hit(role, source="product-version", ident=None):
    return SimpleNamespace(chunk=SimpleNamespace(
        chunk_id=ident or source + ":" + role, doc_id=source,
        content=f"来源：{source} / 版本：v9 / 章节：{source}:{role}\n原文：fixture.md:L1-L2 / 修订：fixture-v1 / SHA256：{'0' * 64}\n## {role}\n真实教学原文。",
    ))


class Store:
    def __init__(self, primary, supplement):
        self.primary = {"selected": primary, "timings": {}}
        self.supplement = {"selected": supplement}
        self.calls = []

    def explain_search(self, namespace, question, mode, top_k, rerank, **kwargs):
        self.calls.append((namespace, question, mode, top_k, rerank, kwargs))
        if mode == "keyword" and question == MATERIALS_QUERY:
            return self.supplement
        return self.primary


class InsuranceMaterialRetrievalTests(unittest.TestCase):
    def test_explicit_list_intents_and_background_are_distinct(self):
        for text in ["请列申请材料，并解释以前的规则能否沿用。", "需要准备哪些材料？", "材料清单有哪些？", "请说明所需材料。"]:
            with self.subTest(text=text):
                self.assertIsNotNone(material_list_focus(text))
        for text in ["材料已经交齐了，可以直接批准吗？", "医院提交了材料，我只问等待期。",
                     "我看过资料清单，只想知道疾病等待期。", "不要列材料清单，请解释等待期。",
                     "昨天我已经看过材料清单，疾病等待期是多少天？",
                     "特定门诊说明能否省略？"]:
            with self.subTest(text=text):
                self.assertIsNone(material_list_focus(text))

    def test_rescue_preserves_requested_boundary_and_version_topics(self):
        primary = [hit(role) for role in ["scope", "conditions", "boundary", "changes", "identity"]]
        store = Store(primary, [hit("materials")])
        before = copy.deepcopy(store.primary)
        result = retrieve_insurance(store, "owner", "请列申请材料，旧版和疾病30日规则能沿用吗？", "hybrid", 5, "product-version")
        self.assertEqual([chapter_role(h) for h in result["selected"]], ["scope", "conditions", "boundary", "changes", "materials"])
        self.assertEqual(len(result["selected"]), 5)
        self.assertEqual(store.primary, before)
        self.assertTrue(result["materialCoverage"]["inserted"])
        self.assertEqual(store.calls[1][1:5], (MATERIALS_QUERY, "keyword", 5, 0))
        self.assertEqual(store.calls[1][5], {"doc_ids": ["product-version"]})

    def test_existing_materials_keeps_primary_result_identical_without_second_search(self):
        store = Store([hit("materials"), hit("boundary")], [hit("materials")])
        result = retrieve_insurance(store, "owner", "需要哪些材料？", "hybrid", 5, "product-version")
        self.assertIs(result, store.primary)
        self.assertEqual(len(store.calls), 1)

    def test_background_materials_keeps_primary_result_identical(self):
        store = Store([hit("scope"), hit("boundary")], [hit("materials")])
        result = retrieve_insurance(store, "owner", "我提交了材料，只问30日等待期的边界。", "hybrid", 5, "product-version")
        self.assertIs(result, store.primary)
        self.assertEqual(len(store.calls), 1)

    def test_supplement_must_match_source_and_materials_metadata(self):
        store = Store([hit("scope")], [hit("materials", "other-version"), hit("identity"), hit("materials")])
        result = retrieve_insurance(store, "owner", "列出材料清单。", "hybrid", 5, "product-version")
        self.assertEqual(len(result["selected"]), 2)
        self.assertTrue(all(h.chunk.doc_id == "product-version" for h in result["selected"]))
        self.assertEqual(len({h.chunk.chunk_id for h in result["selected"]}), 2)

    def test_missing_chapter_is_reported_without_synthesizing_a_candidate(self):
        store = Store([hit("scope")], [hit("materials", "other-version")])
        result = retrieve_insurance(store, "owner", "材料清单是什么？", "hybrid", 5, "product-version")
        self.assertEqual(result["selected"], store.primary["selected"])
        self.assertFalse(result["materialCoverage"]["inserted"])

    def test_no_requested_primary_topic_is_silently_evicted_when_budget_is_full(self):
        store = Store([hit(role) for role in ["scope", "conditions", "verification", "boundary", "changes"]], [hit("materials")])
        result = retrieve_insurance(store, "owner", "请列材料清单，并说明责任范围、医院条件、批准权限、30日等待期和版本变化。", "hybrid", 5, "product-version")
        self.assertEqual(result["selected"], store.primary["selected"])
        self.assertEqual(result["materialCoverage"]["reason"], "all_primary_chapters_explicitly_requested")


if __name__ == "__main__":
    unittest.main()
