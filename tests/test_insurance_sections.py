"""Clause coverage/offset/budget tests. All storage is temporary; no providers."""
import hashlib
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from sqlalchemy import create_engine
from sqlalchemy.pool import NullPool

from app.business.insurance_parent_child import (COURSE_STRATEGY, ParentRepository,
                                                  child_namespace, install_parent_child)
from app.business.insurance_retrieval import retrieve_insurance
from app.business.insurance_sections import build_sections, pack_evidence, segment_label
from app.core.config import Settings
from app.services.index_store import LocalIndexStore, SearchHit
from app.services.providers import ProviderError


class SectionEvidenceTests(unittest.TestCase):
    def part(self, ident, text, page=1, doc_id="bound", start=0):
        return {"part_id": ident, "doc_id": doc_id, "page": page,
                "text": text, "start": start}

    def check_offsets(self, result, parts):
        by_id = {p["part_id"]: p for p in parts}
        for s in result["segments"]:
            part = by_id[s["part_id"]]
            self.assertEqual(s["text"], part["text"][s["part_start"]:s["part_end"]])
            self.assertEqual(s["start"], part["start"] + s["part_start"])
            self.assertEqual(s["end"] - s["start"], len(s["text"]))
        actual = sum(len(s["text"]) + len(segment_label(by_id[s["part_id"]]))
                     for s in result["segments"])
        self.assertEqual(actual, result["trace"]["characters"])
        self.assertLessEqual(actual, result["trace"]["budget"])

    def test_cross_page_conditions_are_original_ranges(self):
        parts = [self.part("p1", "1.1 等待期\n初次投保需要等待。以下情况例外：\n", start=10),
                 self.part("p2", "意外伤害无需等待。重新投保须审核同意。\n1.2 保险期间\n到期须重新申请。", page=2, start=100)]
        result = pack_evidence("等待期及重新投保有什么例外？", parts, budget=800)
        self.check_offsets(result, parts)
        text = "".join(s["text"] for s in result["segments"])
        self.assertIn("以下情况例外", text)
        self.assertIn("须审核同意", text)

    def test_multiple_subquestions_preserve_short_complete_clauses(self):
        parts = [self.part("p1", "1.1 投保年龄\n需满足年龄范围且健康出院。\n1.2 合同生效\n附加险须与主险同时投保。"),
                 self.part("p2", "3.1 保险费的支付\n须与主险一同支付。\n4.1 保险事故通知\n应在约定期限内通知。\n4.2 保险金申请\n须提供病历、原始收据和诊断证明。", page=2)]
        result = pack_evidence("宝宝投保年龄和出院条件是什么，能单独投保吗，报案和材料要求有哪些？", parts, budget=1200)
        self.check_offsets(result, parts)
        text = "".join(s["text"] for s in result["segments"])
        for phrase in ["健康出院", "同时投保", "约定期限", "原始收据"]:
            self.assertIn(phrase, text)

    def test_small_budget_never_stitches_removed_gap(self):
        body = "1.1 等待期\n" + "一般说明，不构成承保结论。" * 200 + "\n4.1 保险金申请\n须提交原始收据。"
        parts = [self.part("p", body)]
        result = pack_evidence("等待期和申请材料？", parts, budget=700)
        self.check_offsets(result, parts)
        self.assertLessEqual(len(result["segments"]), 5)

    def test_mixed_source_and_duplicate_parts_are_rejected(self):
        with self.assertRaises(ValueError):
            pack_evidence("等待期", [self.part("a", "原文"), self.part("b", "其他版本", doc_id="other")])
        with self.assertRaises(ValueError):
            pack_evidence("等待期", [self.part("same", "原文"), self.part("same", "原文")])

    def test_footnote_definition_keeps_exact_source_and_no_product_values(self):
        parts = [self.part("p", "1.1 救援津贴\n救护车津贴按约定给付。\n4 救护车指由指定救援中心派出的车辆。\n5 医院指符合约定的医疗机构。")]
        result = pack_evidence("救护车是谁派出的，津贴怎么给？", parts, budget=700)
        self.check_offsets(result, parts)
        self.assertIn("指定救援中心", "".join(s["text"] for s in result["segments"]))

    def test_no_heading_uses_lexical_original_windows(self):
        parts = [self.part("plain", "说明文字。" * 300 + "申请材料须包含诊断证明和原始收据。" + "一般说明。" * 150)]
        result = pack_evidence("申请材料需要什么收据？", parts, budget=700)
        self.check_offsets(result, parts)
        self.assertIn("原始收据", "".join(s["text"] for s in result["segments"]))


class ProductionSectionIntegrationTests(unittest.TestCase):
    def test_pdf_packs_missing_clause_with_verified_binding_and_real_catalog_budget(self):
        from app.business.insurance_corpus import clean_excerpt
        from app.services.answer_contract import render_evidence_catalog
        with tempfile.TemporaryDirectory() as tmp:
            engine = create_engine("sqlite:///" + str(Path(tmp) / "isolated.db"), poolclass=NullPool)
            self.addCleanup(engine.dispose)
            repo = ParentRepository(engine)
            settings = Settings()
            settings.mode = "offline"
            settings.vector_backend = "json"
            settings.storage_dir = Path(tmp) / "index"
            settings.storage_dir.mkdir()
            settings.insurance_rerank_enabled = False
            store = LocalIndexStore(settings)
            bodies = ["1.1 等待期\n初次投保存在等待要求。\n" + "一般说明。" * 500,
                      "4.1 保险事故通知\n须按合同要求及时通知。\n4.2 保险金申请\n必须提交疾病诊断书和原始费用凭证。"]
            digest = hashlib.sha256("".join(bodies).encode()).hexdigest()
            doc = {"sourceId": "pdf-unit", "version": "v1", "revision": "unit-test",
                   "sha256": digest, "chunkStrategy": COURSE_STRATEGY}
            contents = [(f"来源：pdf-unit / 版本：v1 / 章节：pdf-unit:pdf-{i+1}\n"
                         f"原文：test.pdf / 提取章节：PDF page {i+1} / 修订：unit-test / SHA256：{digest}\n"
                         f"## PDF page {i+1}\n{body}", i+1) for i, body in enumerate(bodies)]
            install_parent_child(store, "insurance_test", doc, contents, repo)
            children = store.list_chunks(child_namespace("insurance_test"), "pdf-unit")
            initial = SearchHit(children[0], .8, .8, .8)
            # Simulate a semantic search missing the mandatory materials parent.
            actual_question = "报案有哪些要求，理赔申请材料要交什么？"
            with (patch.object(store, "explain_search", return_value={"selected": [initial], "timings": {}}),
                  patch("app.services.answer_contract.render_evidence_catalog",
                        wraps=render_evidence_catalog) as catalog_calls):
                result = retrieve_insurance(store, "insurance_test", actual_question + "\n补充检索重点：身份证明",
                                            "keyword", 5, "pdf-unit", parent_child=True,
                                            parent_repository=repo, evidence_question=actual_question)
            self.assertTrue(catalog_calls.call_args_list)
            self.assertTrue(all(c.kwargs["question"] == actual_question
                                for c in catalog_calls.call_args_list))
            self.assertEqual(result["sectionEvidence"]["newModelCalls"], 0)
            self.assertEqual(result["sectionEvidence"]["verifiedParents"], 2)
            self.assertIn("原始费用凭证", "".join(h.chunk.content for h in result["selected"]))
            self.assertTrue(all(h.chunk.doc_id == "pdf-unit" for h in result["selected"]))
            catalog = render_evidence_catalog(result["structuredEvidence"],
                                               question="报案有哪些要求，理赔申请材料要交什么？")
            self.assertLessEqual(len(catalog), 3000)
            self.assertEqual(result["sectionEvidence"]["modelCatalogCharacters"], len(catalog))
            originals = {"pdf-unit_"+str(i): body for i, body in enumerate(bodies)}
            for binding in result["sectionEvidence"]["bindings"]:
                original = originals[binding["parentId"]]
                quote = result["structuredEvidence"][binding["reference"] - 1]["quote"]
                self.assertEqual(quote[binding["outputStart"]:binding["outputEnd"]],
                                 original[binding["start"]:binding["end"]])


if __name__ == "__main__":
    unittest.main()
