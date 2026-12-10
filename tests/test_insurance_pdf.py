"""Real text-PDF -> public parser/splitter -> SQL parents/index API tests."""

import json
import textwrap
import unittest
from unittest.mock import patch

from fastapi import HTTPException
from sqlalchemy import select
from test_business import BusinessTests

from app.business.database import Session, users
from app.business.insurance_parent_child import COURSE_STRATEGY, child_namespace
from app.business.insurance_pdf import (
    MAX_BYTES,
    import_pdf,
    list_versions,
    lookup_version,
)
from app.services.pdf_pipeline import PublicPDFPipeline as RAGPipeline
from app.services.providers import ProviderError


def text_pdf(text):
    """Small original ASCII PDF fixture, without external document dependencies."""
    escaped = [
        line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        for line in textwrap.wrap(text, 76)
    ]
    drawing = (
        "BT /F1 10 Tf 40 760 Td "
        + " 0 -12 Td ".join("(" + line + ") Tj" for line in escaped)
        + " ET"
    )
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length "
        + str(len(drawing.encode())).encode()
        + b" >>\nstream\n"
        + drawing.encode()
        + b"\nendstream",
    ]
    data = b"%PDF-1.4\n"
    offsets = [0]
    for index, obj in enumerate(objects, 1):
        offsets.append(len(data))
        data += str(index).encode() + b" 0 obj\n" + obj + b"\nendobj\n"
    xref = len(data)
    data += b"xref\n0 6\n0000000000 65535 f \n" + b"".join(
        f"{offset:010} 00000 n \n".encode() for offset in offsets[1:]
    )
    return (
        data
        + f"trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    )


class InsurancePDFTests(BusinessTests):
    def test_changed_parser_is_a_new_extraction_and_keeps_previous_ready_version(self):
        from app.business import insurance_pdf
        with patch.object(insurance_pdf, "PARSER_FINGERPRINT", "previous-parser-fixture"):
            previous = import_pdf("TEACH-MED-01", "same.pdf", self.raw, self.owner, self.store)
        old_chunks = {c.chunk_id:c.content for c in self.store.list_chunks(
            child_namespace("insurance_"+str(self.owner["id"])),previous["sourceId"])}
        current = import_pdf("TEACH-MED-01", "same.pdf", self.raw, self.owner, self.store)
        self.assertFalse(current["reused"])
        self.assertEqual(current["documentHash"],previous["documentHash"])
        self.assertNotEqual(current["version"],previous["version"])
        self.assertNotEqual(current["sourceId"],previous["sourceId"])
        self.assertEqual(current["extractorFingerprint"],insurance_pdf.PARSER_FINGERPRINT)
        self.assertEqual(current["parserVersion"],insurance_pdf.PDF_LAYOUT_VERSION)
        self.assertIsNotNone(lookup_version("TEACH-MED-01",previous["version"],self.owner))
        self.assertIsNotNone(lookup_version("TEACH-MED-01",current["version"],self.owner))
        self.assertEqual(old_chunks,{c.chunk_id:c.content for c in self.store.list_chunks(
            child_namespace("insurance_"+str(self.owner["id"])),previous["sourceId"])})

    def setUp(self):
        super().setUp()
        from app.business.routes import rag

        self.store = rag.index_store
        with Session() as db:
            self.owner = dict(
                db.execute(select(users).where(users.c.username == "alice"))
                .mappings()
                .one()
            )
        self.raw = text_pdf(
            "A waiting period is 30 days. Verify the event date and effective date. "
            * 18
            + "A complete submission is not approval. No automatic payout is allowed."
        )

    def test_actual_course_pdf_parser_and_children_are_published_and_consulted(self):
        original_parse = RAGPipeline._parse_and_optimize
        original_chunk = RAGPipeline._chunk
        with (
            patch.object(
                RAGPipeline,
                "_parse_and_optimize",
                autospec=True,
                side_effect=original_parse,
            ) as parse,
            patch.object(
                RAGPipeline, "_chunk", autospec=True, side_effect=original_chunk
            ) as chunk,
        ):
            info = import_pdf(
                "TEACH-MED-01", "original-test.pdf", self.raw, self.owner, self.store
            )
        self.assertEqual(parse.call_count, 1)
        self.assertEqual(chunk.call_count, 1)
        self.assertEqual(info["status"], "READY")
        self.assertEqual(info["chunkStrategy"], COURSE_STRATEGY)
        self.assertGreater(info["childCount"], info["parentCount"])
        self.assertFalse(info["sourceVerified"])
        self.assertTrue(info["version"].startswith("uploaded-"))
        self.assertTrue(
            self.store.list_chunks(
                child_namespace("insurance_" + str(self.owner["id"])), info["sourceId"]
            )
        )
        response = self.client.post(
            "/api/insurance/consult",
            headers=self.header,
            json={
                "productId": "TEACH-MED-01",
                "productVersion": info["version"],
                "claimType": "inpatient",
                "question": "waiting period",
                "live": False,
                "statements": {
                    "institution": "unverified",
                    "effectiveOn": "2026-11-01",
                    "eventOn": "2026-12-10",
                },
            },
        )
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertEqual(
            {e["sourceId"] for e in result["evidence"]}, {info["sourceId"]}
        )
        self.assertTrue(
            all("PDF page" in e["sourceLocation"] for e in result["evidence"])
        )
        self.assertTrue(any("30 days" in e["quote"] for e in result["evidence"]))

    def test_repeat_is_idempotent_owner_isolation_and_teaching_versions_untouched(self):
        self.assertEqual(
            self.client.post(
                "/api/insurance/knowledge/import", headers=self.header
            ).status_code,
            200,
        )
        teaching = {
            c.chunk_id: c.content
            for c in self.store.list_chunks("insurance_" + str(self.owner["id"]))
        }
        info = import_pdf(
            "TEACH-MED-01", "source.pdf", self.raw, self.owner, self.store
        )
        with patch.object(
            self.store, "index_chunks", side_effect=AssertionError("repeated embedding")
        ):
            repeated = import_pdf(
                "TEACH-MED-01", "source.pdf", self.raw, self.owner, self.store
            )
        self.assertTrue(repeated["reused"])
        version = lookup_version("TEACH-MED-01", info["version"], self.owner)
        self.assertEqual(version["sourceId"], info["sourceId"])
        self.assertTrue(version["requiresManualMaterialDefinition"])
        self.assertIsNone(
            lookup_version("TEACH-MED-01", info["version"], {"id": 99999})
        )
        self.assertEqual(list_versions({"id": 99999}), [])
        after = {
            c.chunk_id: c.content
            for c in self.store.list_chunks("insurance_" + str(self.owner["id"]))
        }
        self.assertEqual(teaching, {k: after[k] for k in teaching})

    def test_invalid_or_scanned_pdf_is_rejected_without_ready_version(self):
        with self.assertRaises(HTTPException) as wrong:
            import_pdf(
                "TEACH-MED-01", "source.pdf", b"%PDF-invalid", self.owner, self.store
            )
        self.assertEqual(wrong.exception.status_code, 422)
        with self.assertRaises(HTTPException) as suffix:
            import_pdf("TEACH-MED-01", "source.txt", self.raw, self.owner, self.store)
        self.assertEqual(suffix.exception.status_code, 422)
        with self.assertRaises(HTTPException) as scanned:
            import_pdf("TEACH-MED-01", "scan.pdf", text_pdf(""), self.owner, self.store)
        self.assertEqual(scanned.exception.status_code, 422)
        self.assertIn("OCR", scanned.exception.detail)
        versions = list_versions(self.owner)
        self.assertTrue(all(v["status"] == "FAILED" for v in versions))
        self.assertTrue(
            all(
                lookup_version(v["productId"], v["version"], self.owner) is None
                for v in versions
            )
        )

    def test_bounded_upload_and_unknown_product_are_rejected_before_parse(self):
        with patch(
            "app.business.insurance_pdf._course_extract",
            side_effect=AssertionError("parser should not run"),
        ):
            with self.assertRaises(HTTPException) as oversized:
                import_pdf(
                    "TEACH-MED-01",
                    "too-large.pdf",
                    b"%PDF-" + b"x" * MAX_BYTES,
                    self.owner,
                    self.store,
                )
            self.assertEqual(oversized.exception.status_code, 413)
            with self.assertRaises(HTTPException) as unknown:
                import_pdf(
                    "unknown-product", "source.pdf", self.raw, self.owner, self.store
                )
            self.assertEqual(unknown.exception.status_code, 422)

    def test_failed_index_retry_recovers_without_overwriting_older_sources(self):
        with (
            patch.object(
                self.store,
                "index_chunks",
                side_effect=ProviderError("injected index outage"),
            ),
            self.assertRaises(ProviderError),
        ):
            import_pdf("TEACH-MED-01", "source.pdf", self.raw, self.owner, self.store)
        self.assertEqual(list_versions(self.owner)[0]["status"], "FAILED")
        fixed = import_pdf(
            "TEACH-MED-01", "source.pdf", self.raw, self.owner, self.store
        )
        self.assertEqual(fixed["status"], "READY")

    def test_authenticated_upload_route_and_bad_media(self):
        path = "/api/insurance/knowledge/pdf/import?productId=TEACH-MED-01"
        self.assertEqual(
            self.client.post(
                path, files={"file": ("s.pdf", self.raw, "application/pdf")}
            ).status_code,
            401,
        )
        result = self.client.post(
            path,
            headers=self.header,
            files={"file": ("s.pdf", self.raw, "application/pdf")},
        )
        self.assertEqual(result.status_code, 200, result.text)
        listed = self.client.get(
            "/api/insurance/knowledge/pdf/versions", headers=self.header
        )
        self.assertEqual(listed.status_code, 200, listed.text)
        self.assertEqual(len(listed.json()["versions"]), 1)
        self.assertEqual(
            self.client.post(
                path,
                headers=self.header,
                files={"file": ("s.pdf", self.raw, "text/plain")},
            ).status_code,
            415,
        )

    def test_live_tool_graph_checks_exact_quotes_on_uploaded_pdf_without_cloud(self):
        from app.business.routes import rag

        info = import_pdf(
            "TEACH-MED-01", "source.pdf", self.raw, self.owner, self.store
        )
        rag.settings.mode = "live"
        rag.settings.insurance_rerank_enabled = False
        rag.settings.insurance_parent_child_enabled = True
        namespace = "insurance_" + str(self.owner["id"])
        invalid = False

        def chat_tools(messages, **_kwargs):
            if not any(message["role"] == "tool" for message in messages):
                return {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "pdf-tool-call",
                            "type": "function",
                            "function": {
                                "name": "retrieve_insurance_clause",
                                "arguments": json.dumps(
                                    {
                                        "query": "waiting period",
                                        "productId": "TEACH-MED-01",
                                        "productVersion": info["version"],
                                    }
                                ),
                            },
                        }
                    ],
                }
            quote = (
                "A waiting period is 30 days."
                if not invalid
                else "Guaranteed payout is 10000."
            )
            return {
                "role": "assistant",
                "content": json.dumps(
                    {
                        "decision": "answer",
                        "reason": "evidence",
                        "relation": "rule",
                        "evidence": [{"source": 1, "quote": quote}],
                    }
                ),
            }

        with (
            patch.object(
                self.store.client,
                "embed",
                side_effect=lambda texts: [[1.0, 0.0] for _ in texts],
            ),
            patch.object(rag.client, "chat_tools", side_effect=chat_tools) as model,
            patch.object(
                rag.client, "_post", side_effect=AssertionError("No cloud calls")
            ) as cloud,
        ):
            self.store.reindex(namespace)
            self.store.reindex(child_namespace(namespace))
            body = {
                "productId": "TEACH-MED-01",
                "productVersion": info["version"],
                "claimType": "inpatient",
                "question": "waiting period",
                "live": True,
                "statements": {
                    "institution": "unverified",
                    "effectiveOn": "2026-11-01",
                    "eventOn": "2026-12-10",
                },
            }
            accepted = self.client.post(
                "/api/insurance/consult", headers=self.header, json=body
            )
            self.assertEqual(accepted.status_code, 200, accepted.text)
            self.assertEqual(accepted.json()["modelResult"]["answerStatus"], "answered")
            self.assertIn("30 days", accepted.json()["answer"])
            invalid = True
            rejected = self.client.post(
                "/api/insurance/consult", headers=self.header, json=body
            )
            self.assertEqual(rejected.status_code, 200, rejected.text)
            self.assertEqual(
                rejected.json()["modelResult"]["answerStatus"],
                "evidence_contract_invalid",
            )
            self.assertEqual(rejected.json()["state"], "WAITING_HUMAN")
            self.assertEqual(model.call_count, 4)
            cloud.assert_not_called()


def load_tests(loader, tests, pattern):
    return unittest.TestSuite(
        InsurancePDFTests(name)
        for name in InsurancePDFTests.__dict__
        if name.startswith("test_")
    )
