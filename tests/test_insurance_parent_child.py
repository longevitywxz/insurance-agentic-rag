"""Behavioral hierarchy/reranking checks; all model methods are local substitutes.

Set TEST_MILVUS_URI for a real isolated Milvus roundtrip. Cloud provider calls are
never made by this module.
"""

import copy
import hashlib
import itertools
import os
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

from sqlalchemy import create_engine, select, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import SQLAlchemyError

from app.business.insurance_corpus import contents, corpus, install_document
from app.business.insurance_parent_child import (
    CHILD_OVERLAP,
    CHILD_SIZE,
    ParentRepository,
    child_namespace,
    child_windows,
    expand_parents,
    install_parent_child,
    parents,
)
from app.business.insurance_retrieval import retrieve_insurance
from app.core.config import Settings
from app.services.index_store import LocalIndexStore, SearchHit
from app.services.providers import ProviderError


def document(source="test-med-v1", version="v1", body=None):
    body = body or ("申请材料须提交真实文件。" * 22 + "终章条件：不得自动批准赔付。")
    return {
        "productId": "TEST",
        "sourceId": source,
        "version": version,
        "revision": "r1",
        "sha256": hashlib.sha256(body.encode()).hexdigest(),
        "file": "test.md",
        "sections": [
            {
                "chapterId": source + ":materials",
                "heading": "材料要求",
                "text": body,
                "startLine": 1,
                "endLine": 2,
            },
            {
                "chapterId": source + ":boundary",
                "heading": "等待期边界",
                "text": "等待期30日，应核对生效日和事件日，恰好30日交人工。",
                "startLine": 4,
                "endLine": 5,
            },
        ],
    }


class ParentChildTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        url = os.getenv("TEST_DATABASE_URL", "")
        if url:
            if not (make_url(url).database or "").endswith("_test"):
                raise RuntimeError("Only *_test database is allowed")
            base = create_engine(url, hide_parameters=True)
            schema = "parent_test_" + uuid.uuid4().hex
            with base.begin() as db:
                db.execute(text("CREATE SCHEMA " + schema))
            self.engine = base.execution_options(schema_translate_map={None: schema})

            def cleanup():
                with base.begin() as db:
                    db.execute(text("DROP SCHEMA " + schema + " CASCADE"))
                base.dispose()

            self.addCleanup(cleanup)
        else:
            self.engine = create_engine(
                "sqlite:///" + str(Path(self.tmp.name) / "parents.db")
            )
            self.addCleanup(self.engine.dispose)
        self.repo = ParentRepository(self.engine)
        self.env = patch.dict(
            os.environ,
            {
                "RAG_MODE": "live",
                "RAG_VECTOR_BACKEND": "json",
                "RAG_STORAGE_DIR": str(Path(self.tmp.name) / "index"),
                "RAG_RERANK_ENABLED": "true",
            },
        )
        self.env.start()
        self.addCleanup(self.env.stop)
        self.store = LocalIndexStore(Settings())
        self.embed = patch.object(
            self.store.client,
            "embed",
            side_effect=lambda texts: [[1.0, 0.0] for _ in texts],
        ).start()
        self.addCleanup(patch.stopall)
        self.doc = document()

    def install(self, doc=None, ns="insurance_1"):
        doc = doc or self.doc
        return install_parent_child(self.store, ns, doc, contents(doc), self.repo)

    def retrieve(self, question="等待期", **kwargs):
        return retrieve_insurance(
            self.store,
            "insurance_1",
            question,
            "hybrid",
            2,
            self.doc["sourceId"],
            parent_repository=self.repo,
            **kwargs,
        )

    def test_overlapping_children_preserve_exact_offsets_and_expand_full_parent(self):
        info = self.install()
        self.assertGreater(info["childCount"], info["parentCount"])
        children = self.store.list_chunks(
            child_namespace("insurance_1"), self.doc["sourceId"]
        )
        # The last child lacks the opening condition but expansion restores both.
        last = children[-2]
        hits, trace = expand_parents(
            [SearchHit(last, 0.9, 0, 0.9)],
            child_namespace("insurance_1"),
            self.doc["sourceId"],
            self.repo,
        )
        self.assertEqual(hits[0].chunk.content, contents(self.doc)[0][0])
        self.assertIn("不得自动批准赔付", hits[0].chunk.content)
        self.assertEqual(hits[0].chunk.chunk_id, self.doc["sourceId"] + "_0")
        self.assertGreater(trace[0]["start"], 0)
        windows = list(child_windows(self.doc["sections"][0]["text"]))
        for previous, current in itertools.pairwise(windows):
            self.assertEqual(previous[2][-CHILD_OVERLAP:], current[2][:CHILD_OVERLAP])
            self.assertLessEqual(len(current[2]), CHILD_SIZE)

    def test_repository_survives_reconstruction_and_is_scoped_to_owner_and_source(self):
        self.install()
        chunks = self.store.list_chunks(
            child_namespace("insurance_1"), self.doc["sourceId"]
        )
        hit = SearchHit(chunks[0], 1, 1, 1)
        reconstructed = ParentRepository(self.engine)
        expanded, _ = expand_parents(
            [hit, hit],
            child_namespace("insurance_1"),
            self.doc["sourceId"],
            reconstructed,
        )
        self.assertEqual(len(expanded), 1)
        with self.assertRaises(ProviderError):
            expand_parents(
                [hit],
                child_namespace("insurance_2"),
                self.doc["sourceId"],
                reconstructed,
            )
        with self.assertRaises(ProviderError):
            expand_parents(
                [hit], child_namespace("insurance_1"), "another-version", reconstructed
            )

    def test_corrupt_child_and_missing_parent_fail_closed(self):
        self.install()
        original = self.store.list_chunks(
            child_namespace("insurance_1"), self.doc["sourceId"]
        )[0]
        corrupt = copy.deepcopy(original)
        corrupt.content += "额外推断"
        with self.assertRaises(ProviderError):
            expand_parents(
                [SearchHit(corrupt, 1, 1, 1)],
                child_namespace("insurance_1"),
                self.doc["sourceId"],
                self.repo,
            )
        with self.engine.begin() as db:
            db.execute(parents.delete())
        with self.assertRaises(ProviderError):
            expand_parents(
                [SearchHit(original, 1, 1, 1)],
                child_namespace("insurance_1"),
                self.doc["sourceId"],
                self.repo,
            )

    def test_real_rerank_method_is_called_on_full_filtered_deduplicated_parents(self):
        self.install()
        self.install(
            document("other-v2", "v2", "等待期等待期等待期：错误版本不得泄漏。")
        )
        captured = []

        def rank(question, docs):
            captured.append((question, docs))
            return [
                (index, 1.0 - position / 10)
                for position, index in enumerate(reversed(range(len(docs))))
            ]

        with patch.object(self.store.client, "rerank", side_effect=rank):
            result = self.retrieve()
        self.assertEqual(len(captured), 1)
        self.assertEqual(len(captured[0][1]), len(set(captured[0][1])))
        self.assertTrue(all("other-v2" not in text for text in captured[0][1]))
        self.assertTrue(all("父子索引：" not in text for text in captured[0][1]))
        self.assertEqual(
            result["selected"][0].chunk.chunk_id,
            result["parentCandidates"][-1].chunk.chunk_id,
        )
        self.assertTrue(result["reranker"]["called"])
        self.assertEqual(len(result["selected"]), 2)
        self.assertEqual(len(self.embed.call_args_list), 3)  # 2 imports + 1 query

    def test_keyword_and_disabled_reranker_do_not_call_cloud(self):
        self.install()
        self.embed.reset_mock()
        with patch.object(
            self.store.client, "rerank", side_effect=AssertionError("no rerank")
        ):
            result = retrieve_insurance(
                self.store,
                "insurance_1",
                "等待期",
                "keyword",
                2,
                self.doc["sourceId"],
                parent_repository=self.repo,
                rerank_enabled=False,
            )
        self.embed.assert_not_called()
        self.assertFalse(result["reranker"]["called"])

    def test_reranker_failure_is_not_silently_reported_as_success(self):
        self.install()
        with (
            patch.object(
                self.store.client, "rerank", side_effect=ProviderError("timeout")
            ),
            self.assertRaises(ProviderError),
        ):
            self.retrieve()

    def test_parent_database_failure_is_explicit_and_recovers_without_embedding(self):
        self.install()
        hit = self.store.list_chunks(
            child_namespace("insurance_1"), self.doc["sourceId"]
        )[0]
        self.embed.reset_mock()
        with (
            patch.object(
                self.engine,
                "connect",
                side_effect=SQLAlchemyError("synthetic-private-db-detail"),
            ),
            self.assertRaises(ProviderError) as error,
        ):
            expand_parents(
                [SearchHit(hit, 1, 1, 1)],
                child_namespace("insurance_1"),
                self.doc["sourceId"],
                self.repo,
            )
        self.assertNotIn("synthetic-private-db-detail", str(error.exception))
        result, _ = expand_parents(
            [SearchHit(hit, 1, 1, 1)],
            child_namespace("insurance_1"),
            self.doc["sourceId"],
            self.repo,
        )
        self.assertEqual(len(result), 1)
        self.embed.assert_not_called()

    def test_existing_legacy_index_requires_explicit_import_and_is_retained(self):
        self.store.index_chunks(
            "insurance_1", self.doc["sourceId"], "legacy", contents(self.doc)
        )
        path = self.store.storage_dir / "kb_insurance_1.json"
        old = path.read_bytes()
        with self.assertRaisesRegex(ProviderError, "reimport"):
            self.retrieve(rerank_enabled=False)
        self.install()
        self.assertEqual(path.read_bytes(), old)
        result = self.retrieve(rerank_enabled=False)
        self.assertTrue(result["selected"])

    def test_retry_is_idempotent_and_failed_new_snapshot_retains_old_parent_binding(
        self,
    ):
        self.install()
        target = self.store.storage_dir / "kb_insurance_1_pc_v1.json"
        before = target.read_bytes()
        self.embed.reset_mock()
        self.install()
        self.embed.assert_not_called()
        newer = document(body="新版本材料清单：" * 40)
        newer["revision"] = "r2"
        with (
            patch.object(
                self.store.client, "embed", side_effect=ProviderError("timeout")
            ),
            self.assertRaises(ProviderError),
        ):
            self.install(newer)
        self.assertEqual(before, target.read_bytes())
        result = self.retrieve(rerank_enabled=False)
        self.assertTrue(
            all("新版本材料清单" not in h.chunk.content for h in result["selected"])
        )
        with self.engine.connect() as db:
            count = len(db.execute(select(parents)).all())
        self.assertEqual(count, 4)  # two immutable old + two orphan-safe new parents

    def test_material_rescue_happens_after_rerank_and_protects_version(self):
        self.install()
        with patch.object(
            self.store.client,
            "rerank",
            side_effect=lambda q, ds: [(i, float(i)) for i in reversed(range(len(ds)))],
        ):
            result = retrieve_insurance(
                self.store,
                "insurance_1",
                "列出申请材料清单",
                "hybrid",
                1,
                self.doc["sourceId"],
                parent_repository=self.repo,
            )
        self.assertIn(":materials", result["selected"][0].chunk.content)
        self.assertTrue(result["materialCoverage"]["inserted"])

    def test_ingestion_calls_hierarchy_and_preserves_teaching_locations(self):
        actual = corpus()[1]
        with (
            patch("app.business.insurance_corpus.state"),
            patch(
                "app.business.insurance_parent_child.ParentRepository",
                return_value=self.repo,
            ),
        ):
            result = install_document(self.store, "insurance_1", 1, actual)
        self.assertEqual(result["chapterCount"], 7)
        self.assertEqual(result["parentCount"], 7)
        self.assertEqual(result["parentChildNamespace"], "insurance_1_pc_v1")
        result = retrieve_insurance(
            self.store,
            "insurance_1",
            "特定门诊说明",
            "keyword",
            5,
            actual["sourceId"],
            parent_repository=self.repo,
            rerank_enabled=False,
        )
        self.assertTrue(
            all(
                " / 修订：" in hit.chunk.content and "SHA256：" in hit.chunk.content
                for hit in result["selected"]
            )
        )

    @unittest.skipUnless(os.getenv("TEST_MILVUS_URI"), "Real Milvus URI absent")
    def test_actual_milvus_child_vectors_filter_before_parent_lookup(self):
        with patch.dict(
            os.environ,
            {
                "RAG_VECTOR_BACKEND": "milvus",
                "RAG_MILVUS_URI": os.getenv("TEST_MILVUS_URI", ""),
            },
        ):
            store = LocalIndexStore(Settings())
        names = set()
        try:
            with patch.object(
                store.client,
                "embed",
                side_effect=lambda texts: [[1.0, 0.0] for _ in texts],
            ):
                for doc in [self.doc, document("other-v2", "v2", "错误版本等待期")]:
                    install_parent_child(
                        store, "insurance_1", doc, contents(doc), self.repo
                    )
                    all_chunks = store.list_chunks(child_namespace("insurance_1"))
                    names.add(
                        store.milvus.name(
                            child_namespace("insurance_1"),
                            all_chunks,
                            store.settings.fingerprint,
                        )
                    )
                result = retrieve_insurance(
                    store,
                    "insurance_1",
                    "等待期",
                    "vector",
                    2,
                    self.doc["sourceId"],
                    parent_repository=self.repo,
                    rerank_enabled=False,
                )
            self.assertTrue(result["selected"])
            self.assertTrue(
                all(h.chunk.doc_id == self.doc["sourceId"] for h in result["selected"])
            )
            self.assertTrue(
                all("other-v2" not in h.chunk.content for h in result["selected"])
            )
        finally:
            # These names are cryptographically derived from this test's tempdir.
            for name in names:
                if store.milvus.client.has_collection(name):
                    store.milvus.client.drop_collection(name)


if __name__ == "__main__":
    unittest.main()
