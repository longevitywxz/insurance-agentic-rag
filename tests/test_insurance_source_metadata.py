"""Provenance must survive user-controlled file names without silent forgery."""
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as N
import unittest
from unittest.mock import patch

from fastapi import HTTPException

from app.business.insurance_corpus import location
from app.business.insurance_pdf import (
    _safe_pdf_filename, _transform, import_pdf, PDF_LAYOUT_VERSION, PARSER_FINGERPRINT,
)
from app.services.providers import ProviderError


def chunks(filename, digest):
    parent = N(id="one", section_path=["PDF page 1"], content="Teaching rule.")
    child = N(metadata={"parent_id": "one"}, page_content="PDF page 1\nTeaching rule.")
    return _transform("TEACH-MED-01", "uploaded-test", digest, "pdf-source", filename, [parent], [child])


class InsuranceSourceMetadataTests(unittest.TestCase):
    def test_all_21_teaching_chapters_and_normal_pdf_keep_original_metadata_bytes(self):
        fixture = Path(__file__).parent / "fixtures/insurance-location-before-metadatafix.json"
        baseline = json.loads(fixture.read_text(encoding="utf-8"))
        self.assertTrue(baseline["capturedBeforeFix"])
        self.assertEqual(len(baseline["rows"]), 22)
        for row in baseline["rows"]:
            expected = json.dumps(row["expected"], ensure_ascii=False).encode()
            actual = json.dumps(location(row["text"]), ensure_ascii=False).encode()
            self.assertEqual(actual, expected)

    def test_metadata_words_inside_valid_filename_do_not_replace_true_hash(self):
        digest = "a" * 64
        for name in ("SHA256：" + "0" * 64 + ".pdf", "修订：fake.pdf", "normal.pdf"):
            _, target, _ = chunks(name, digest)
            parsed = location(target[0][0])
            self.assertEqual(parsed["documentHash"], digest)
            self.assertEqual(parsed["documentRevision"], PDF_LAYOUT_VERSION)
            self.assertNotEqual(parsed["documentRevision"], "fake")
            self.assertIn(name, parsed["sourceLocation"])

    def test_linebreak_nul_tabs_and_unicode_line_separators_are_sanitized(self):
        name = "../../nested\\name\r\n\x00\t\u2028\u2029.pdf"
        safe = _safe_pdf_filename(name)
        self.assertEqual(safe, "name      .pdf")
        _, target, _ = chunks(safe, "b" * 64)
        self.assertEqual(location(target[0][0])["documentHash"], "b" * 64)
        self.assertNotIn("nested", target[0][0])

    def test_older_broken_or_noncanonical_headers_fail_instead_of_emitting_false_provenance(self):
        for text in (
            "来源：source / 版本：v1 / 章节：one\n原文：name\ninjected.pdf / 修订：uploaded-pdf-course-v1 / SHA256：" + "a"*64,
            "来源：source\n原文：x.pdf / 修订：good / SHA256：not-a-sha",
            "来源：source\n原文：x.pdf / 修订： / SHA256：" + "a"*64,
            "来源：source",
        ):
            with self.assertRaises(ProviderError):
                location(text)

    def test_legacy_unversioned_summary_behavior_is_unchanged(self):
        self.assertEqual(location("legacy text"), {"chapterId": "legacy-summary", "sourceLocation": "legacy contract summary"})

    def test_cached_older_bad_filename_is_rejected_without_immutable_index_rewrite(self):
        raw = b"%PDF-fixture"
        digest = hashlib.sha256(raw).hexdigest()
        _, target, _ = chunks("name\ninjected.pdf", digest)
        old = {"status": "READY", "document_hash": digest,
               "payload_json": json.dumps({"public": {"filename": "name\ninjected.pdf"}})}
        store = N(list_chunks=lambda *a: [N(content=target[0][0])])
        with patch("app.business.insurance_pdf._base_product", return_value={}), patch("app.business.insurance_pdf._row", return_value=old):
            with self.assertRaises(HTTPException) as error:
                import_pdf("TEACH-MED-01", "normal.pdf", raw, {"id": 1}, store)
        self.assertEqual(error.exception.status_code, 409)
        self.assertIn("维护流程", error.exception.detail)

    def test_cached_good_name_with_metadata_word_can_be_safely_reused(self):
        raw = b"%PDF-fixture"
        digest = hashlib.sha256(raw).hexdigest()
        filename = "SHA256：" + "0" * 64 + ".pdf"
        _, target, _ = chunks(filename, digest)
        old = {"status": "READY", "document_hash": digest,
               "payload_json": json.dumps({"public": {"filename": filename}})}
        store = N(list_chunks=lambda *a: [N(content=target[0][0])])
        with patch("app.business.insurance_pdf._base_product", return_value={}), patch("app.business.insurance_pdf._row", return_value=old):
            result = import_pdf("TEACH-MED-01", filename, raw, {"id": 1}, store)
        self.assertTrue(result["reused"])

    def test_upload_path_uses_account_hash_directory_and_clean_display_name(self):
        raw = b"%PDF-fixture"
        digest = hashlib.sha256(raw).hexdigest()
        parent = N(id="one", section_path=["PDF page 1"], content="Teaching rule.")
        child = N(metadata={"parent_id": "one"}, page_content="PDF page 1\nTeaching rule.")
        written = []
        with tempfile.TemporaryDirectory() as temp:
            storage = Path(temp)
            store = N(settings=N(storage_dir=storage), list_chunks=lambda *a: [],
                      index_chunks=lambda *args: written.append(args))
            with (patch("app.business.insurance_pdf._base_product", return_value={"versions": [{"claimTypes": ["inpatient"]}]}),
                  patch("app.business.insurance_pdf._row", return_value=None),
                  patch("app.business.insurance_pdf._save"),
                  patch("app.business.insurance_pdf._course_extract", return_value=("Teaching rule.", [parent], [child])),
                  patch("app.business.insurance_pdf.install_parent_child", return_value={})):
                result = import_pdf("TEACH-MED-01", "../../out\\SHA256：bad\nname.pdf", raw, {"id": 7}, store)
            self.assertEqual(result["filename"], "SHA256：bad name.pdf")
            actual = storage / "insurance-pdf" / "7" / digest / PARSER_FINGERPRINT / "source.pdf"
            self.assertEqual(actual.read_bytes(), raw)
            self.assertTrue(result["version"].endswith("-" + PARSER_FINGERPRINT))
            self.assertEqual(result["documentHash"], digest)
            self.assertEqual([p.name for p in storage.rglob("*.pdf")], ["source.pdf"])
            record = location(written[0][3][0][0])
            self.assertEqual(record["documentHash"], digest)
            self.assertNotIn("out", record["sourceLocation"])


if __name__ == "__main__":
    unittest.main()
