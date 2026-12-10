"""Python API tests against persisted SQL state; no cloud requests."""

import os, tempfile, time, unittest, uuid
from pathlib import Path
from unittest.mock import patch
from sqlalchemy import select, update, text
from fastapi.testclient import TestClient
from app.business import database as dbm
from app.business import routes
from app.business import lifecycle
from app.core.config import Settings
from app.services.rag_engine import RagEngine
from app.services.providers import ProviderError
from app.web import app


class BusinessTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        url = os.getenv("TEST_DATABASE_URL", "")
        if url:
            from sqlalchemy.engine import make_url

            if not make_url(url).database.endswith("_test"):
                raise RuntimeError("Only *_test database is allowed")
            self.schema = "test_" + uuid.uuid4().hex
            self.base_engine = dbm.make_engine(url)
            with self.base_engine.begin() as c:
                c.execute(text("CREATE SCHEMA " + self.schema))
            engine = self.base_engine.execution_options(
                schema_translate_map={None: self.schema}
            )
        else:
            self.schema = None
            engine = dbm.make_engine(
                "sqlite:///" + str(Path(self.tmp.name) / "test.db")
            )
        self.original_engine = dbm.engine
        dbm.engine = engine
        dbm.Session.configure(bind=engine)
        dbm.metadata.create_all(engine)
        self.addCleanup(self.restore_database)
        self.env = patch.dict(
            os.environ,
            {
                "RAG_MODE": "offline",
                "RAG_STORAGE_DIR": str(Path(self.tmp.name) / "index"),
                "RAG_SOURCE_DIR": str(Path(self.tmp.name) / "documents"),
                "APP_JWT_SECRET": "test-only-python-jwt-secret-do-not-use-in-prod",
                "RAG_ANSWER_PROTOCOL": "legacy",
                "INSURANCE_COORDINATION_MODE": "single",
            },
        )
        self.env.start()
        self.addCleanup(self.env.stop)
        self.oldrag = routes.rag
        routes.rag = RagEngine(Settings())
        self.addCleanup(setattr, routes, "rag", self.oldrag)
        self.client = TestClient(app)
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)
        auth = self.client.post(
            "/api/auth/register",
            json={
                "username": "alice",
                "email": "alice@test.local",
                "password": "secret123",
            },
        )
        self.assertEqual(auth.status_code, 200)
        self.header = {"Authorization": "Bearer " + auth.json()["token"]}
        self.kb = self.client.post(
            "/api/kb",
            headers=self.header,
            json={"name": "test", "chunkSize": 220, "chunkOverlap": 30, "topK": 8},
        ).json()["id"]

    def restore_database(self):
        from sqlalchemy.orm import close_all_sessions

        close_all_sessions()
        dbm.engine.dispose()
        if self.schema:
            with self.base_engine.begin() as c:
                c.execute(text("DROP SCHEMA " + self.schema + " CASCADE"))
            self.base_engine.dispose()
        dbm.engine = self.original_engine
        dbm.Session.configure(bind=self.original_engine)

    def upload(self, text="发票必须原始PDF，不接受截图。"):
        r = self.client.post(
            f"/api/kb/{self.kb}/documents",
            headers=self.header,
            files={"file": ("policy.txt", text.encode(), "text/plain")},
        )
        self.assertEqual(r.status_code, 200, r.text)
        return r.json()["id"]

    def question(self, kb=None, session=None):
        return self.client.post(
            "/api/chat/completions",
            headers=self.header,
            json={
                "kbId": kb or self.kb,
                "sessionId": session,
                "question": "发票要求是什么？",
                "searchMode": "keyword",
            },
        )

    def test_auth_ownership_internal_routes_and_input(self):
        self.assertEqual(self.client.get("/api/kb").status_code, 401)
        for path in ["/api/v1/model/status", f"/api/v1/kb/{self.kb}/chunks"]:
            self.assertEqual(self.client.get(path).status_code, 404)
        self.assertEqual(
            self.client.post(
                "/api/auth/login", json={"username": "alice", "password": "bad"}
            ).status_code,
            401,
        )
        other = self.client.post(
            "/api/auth/register",
            json={
                "username": "other",
                "email": "other@test.local",
                "password": "secret123",
            },
        ).json()
        h = {"Authorization": "Bearer " + other["token"]}
        for suffix in [
            "",
            "/documents",
            "/ops/query-logs",
            "/ops/evaluation",
            "/ops/model-status",
            "/documents/reconcile",
        ]:
            self.assertEqual(
                self.client.get(f"/api/kb/{self.kb}" + suffix, headers=h).status_code,
                403,
            )
        self.assertEqual(
            self.client.post(
                "/api/chat/explain", headers=h, json={"kbId": self.kb, "question": "x"}
            ).status_code,
            403,
        )
        self.assertEqual(
            self.client.post(
                "/api/kb",
                headers=self.header,
                json={"name": "x", "chunkSize": 220, "chunkOverlap": 250},
            ).status_code,
            422,
        )
        self.assertEqual(
            self.client.post(
                "/api/chat/explain",
                headers=self.header,
                json={"kbId": self.kb, "question": "   "},
            ).status_code,
            422,
        )

    def test_update_failure_commits_and_retained_retry(self):
        doc = self.upload()
        other = self.upload("另一个政策文件有效。")
        with patch.object(
            routes.rag,
            "index_document",
            side_effect=ProviderError("injected update fault"),
        ):
            r = self.client.put(
                f"/api/kb/{self.kb}/documents/{doc}",
                headers=self.header,
                files={
                    "file": (
                        "new.txt",
                        "新规则：电子发票须PDF。".encode(),
                        "text/plain",
                    )
                },
            )
            self.assertEqual(r.status_code, 502)
        with dbm.Session() as db:
            row = (
                db.execute(select(dbm.documents).where(dbm.documents.c.id == doc))
                .mappings()
                .one()
            )
            self.assertEqual(row["status"], "UPDATE_FAILED")
            self.assertTrue(Path(row["file_path"]).exists())
        self.assertEqual(self.question().status_code, 409)
        retry = self.client.post(
            f"/api/kb/{self.kb}/documents/{doc}/rebuild", headers=self.header, json={}
        )
        self.assertEqual(retry.status_code, 200, retry.text)
        self.assertTrue(
            self.client.get(
                f"/api/kb/{self.kb}/documents/reconcile", headers=self.header
            ).json()["queryAllowed"]
        )
        self.assertTrue(routes.rag.chunks(self.kb, other))

    def test_delete_failure_commits_retry_and_history_gate(self):
        doc = self.upload()
        sid = self.question().json()["sessionId"]
        with patch.object(
            routes.rag, "delete_document", side_effect=OSError("injected delete fault")
        ):
            self.assertEqual(
                self.client.delete(
                    f"/api/kb/{self.kb}/documents/{doc}", headers=self.header
                ).status_code,
                502,
            )
        with dbm.Session() as db:
            self.assertEqual(
                db.execute(
                    select(dbm.documents.c.status).where(dbm.documents.c.id == doc)
                ).scalar_one(),
                "DELETE_FAILED",
            )
        self.assertEqual(
            self.client.get(
                f"/api/chat/sessions/{sid}/messages", headers=self.header
            ).status_code,
            409,
        )
        self.assertEqual(
            self.client.post(
                f"/api/kb/{self.kb}/documents/{doc}/rebuild",
                headers=self.header,
                json={},
            ).json()["status"],
            "DELETED",
        )
        self.assertTrue(
            self.client.get(
                f"/api/kb/{self.kb}/documents/reconcile", headers=self.header
            ).json()["queryAllowed"]
        )

    def test_cross_kb_session_and_persisted_messages_feedback(self):
        self.upload()
        r = self.question()
        self.assertEqual(r.status_code, 200, r.text)
        sid = r.json()["sessionId"]
        qid = r.json()["queryId"]
        another = self.client.post(
            "/api/kb", headers=self.header, json={"name": "another"}
        ).json()["id"]
        self.assertEqual(self.question(another, sid).status_code, 403)
        logs = self.client.get(
            f"/api/chat/sessions/{sid}/messages", headers=self.header
        ).json()
        self.assertEqual([x["role"] for x in logs], ["user", "assistant"])
        self.assertTrue(
            self.client.post(
                f"/api/kb/{self.kb}/ops/query/{qid}/feedback",
                headers=self.header,
                json={"rating": "good", "comment": "test"},
            ).json()["saved"]
        )
        self.assertEqual(
            self.client.post(
                f"/api/kb/{self.kb}/ops/query/not-owned/feedback",
                headers=self.header,
                json={"rating": "good"},
            ).status_code,
            404,
        )

    def test_database_and_os_lock_no_overlapping_same_kb(self):
        with lifecycle.kb_operation(self.kb):
            with self.assertRaises(lifecycle.BusinessError):
                with lifecycle.kb_operation(self.kb):
                    pass
        with lifecycle.kb_operation(self.kb):
            pass

    def test_lease_renewal_failure_blocks_qa_and_retry_recovers(self):
        doc = self.upload()
        with patch.object(lifecycle, "renew_lease", return_value=False):
            with self.assertRaisesRegex(lifecycle.BusinessError, "lease lost"):
                with (
                    lifecycle.operation_guard(self.kb),
                    lifecycle.lease_operation(self.kb, heartbeat_seconds=0.005),
                ):
                    time.sleep(0.04)
                    with self.assertRaises(lifecycle.BusinessError):
                        with lifecycle.kb_operation(self.kb):pass
                    lifecycle.change(
                        doc, status="READY"
                    )  # simulated late completion under still-held OS/advisory lock
        self.assertFalse(lifecycle.reconcile(self.kb, routes.rag)["queryAllowed"])
        self.assertTrue(lifecycle.reconcile(self.kb, routes.rag)["recoveryRequired"])
        self.assertEqual(self.question().status_code, 409)
        self.assertEqual(
            self.client.post(
                f"/api/kb/{self.kb}/documents/{doc}/rebuild",
                headers=self.header,
                json={},
            ).status_code,
            200,
        )
        self.assertTrue(lifecycle.reconcile(self.kb, routes.rag)["queryAllowed"])

    def test_stale_crashed_lease_can_retry_under_authoritative_lock(self):
        doc = self.upload()
        with dbm.Session.begin() as db:
            db.execute(
                update(dbm.leases)
                .where(dbm.leases.c.kb_id == self.kb)
                .values(token="dead-worker", expires_at=time.time() + 100)
            )
        lifecycle.change(doc, status="UPDATE_PENDING")
        self.assertEqual(self.question().status_code, 409)
        self.assertEqual(
            self.client.post(
                f"/api/kb/{self.kb}/documents/{doc}/rebuild",
                headers=self.header,
                json={},
            ).status_code,
            200,
        )

    def test_bcrypt_hash_and_disabled_account(self):
        from app.business.security import verify_password

        with dbm.Session.begin() as db:
            row = (
                db.execute(select(dbm.users).where(dbm.users.c.username == "alice"))
                .mappings()
                .one()
            )
            self.assertTrue(verify_password("secret123", row["password_hash"]))
            db.execute(
                update(dbm.users)
                .where(dbm.users.c.id == row["id"])
                .values(enabled=False)
            )
        self.assertEqual(
            self.client.get("/api/kb", headers=self.header).status_code, 401
        )

    def test_url_import_rejects_local_files_and_private_hosts_without_mutating_docs(self):
        for url in ['file:///C:/synthetic-fixture.txt','http://127.0.0.1/private','http://localhost/private']:
            response=self.client.post(f'/api/kb/{self.kb}/documents/url',headers=self.header,json={'url':url})
            self.assertEqual(response.status_code,422,response.text)
        self.assertEqual(self.client.get(f'/api/kb/{self.kb}/documents',headers=self.header).json(),[])

    def test_evaluation_support_and_model_fingerprint(self):
        self.upload()
        body = {
            "cases": [
                {
                    "question": "发票要求",
                    "answer": "PDF",
                    "evidence": [{"filename": "policy.txt", "quote": "PDF"}],
                }
            ],
            "generate": True,
            "topK": 8,
        }
        result = self.client.post(
            f"/api/kb/{self.kb}/ops/evaluate", headers=self.header, json=body
        )
        self.assertEqual(result.status_code, 200, result.text)
        report = result.json()
        row = report["generationCases"][0]
        payload = {
            "annotations": [
                {
                    "caseIndex": 0,
                    "outputHash": row["outputHash"],
                    "support": "supported",
                    "failureStage": "none",
                    "reviewer": "test fixture",
                    "note": "synthetic test only",
                }
            ]
        }
        saved = self.client.post(
            f"/api/kb/{self.kb}/ops/evaluation/{report['runId']}/support",
            headers=self.header,
            json=payload,
        )
        self.assertEqual(saved.status_code, 200, saved.text)
        payload["annotations"][0]["outputHash"] = "mismatch"
        self.assertEqual(
            self.client.post(
                f"/api/kb/{self.kb}/ops/evaluation/{report['runId']}/support",
                headers=self.header,
                json=payload,
            ).status_code,
            422,
        )
        routes.rag.index_store.settings.mode = "live"
        with self.assertRaises(ProviderError):
            routes.rag.index_store.search(str(self.kb), "发票", "vector", 8, 5)




    def test_policy_metadata_api_filter_clarification_update_delete(self):
        old=self.upload('住宿每人每晚300元，超额需事前审批。')
        new=self.upload('住宿每人每晚350元，超额需事前书面审批。')
        base={'policyKey':'lodging','version':'old','validFrom':'2024-01-01','validUntil':'2025-12-31','identities':['staff'],'source':'教学旧制度'}
        self.assertEqual(self.client.put(f'/api/kb/{self.kb}/documents/{old}/policy',headers=self.header,json=base).status_code,200)
        data={**base,'version':'new','validFrom':'2026-01-01','validUntil':None,'source':'教学新制度','supersedes':[old]}
        self.assertEqual(self.client.put(f'/api/kb/{self.kb}/documents/{new}/policy',headers=self.header,json=data).status_code,200)
        def ask(**kw):return self.client.post('/api/chat/explain',headers=self.header,json={'kbId':self.kb,'question':'住宿额度','searchMode':'keyword',**kw})
        self.assertEqual(ask().json()['answerStatus'],'clarification_required')
        result=ask(policyDate='2026-02-01',identity='staff').json()
        self.assertEqual({r['docId'] for r in result['references']},{str(new)})
        self.assertEqual(result['policyDecision']['trace']['selectedDocumentIds'],[new])
        self.assertEqual(ask(policyDate='2025-02-01',identity='staff').json()['policyDecision']['trace']['selectedDocumentIds'],[old])
        invalid={**data,'validUntil':'2020-01-01'}
        self.assertEqual(self.client.put(f'/api/kb/{self.kb}/documents/{new}/policy',headers=self.header,json=invalid).status_code,422)
        self.assertEqual(self.client.get(f'/api/kb/{self.kb}/documents/{new}/policy',headers=self.header).json()['revision'],1)
        delayed={**data,'validFrom':'2027-01-01'}
        self.assertEqual(self.client.put(f'/api/kb/{self.kb}/documents/{new}/policy',headers=self.header,json=delayed).status_code,200)
        self.assertEqual(ask(policyDate='2026-02-01',identity='staff').json()['answerStatus'],'not_applicable')
        self.client.put(f'/api/kb/{self.kb}/documents/{new}/policy',headers=self.header,json=data)
        from sqlalchemy.orm import Session as SQLSession
        from sqlalchemy.exc import SQLAlchemyError
        execute=SQLSession.execute
        def fail_policy_update(session,statement,*a,**kw):
            if getattr(statement,'is_update',False) and getattr(getattr(statement,'table',None),'name',None)=='policy_metadata':raise SQLAlchemyError('isolated metadata commit fault')
            return execute(session,statement,*a,**kw)
        with patch.object(SQLSession,'execute',fail_policy_update):
            self.assertEqual(self.client.put(f'/api/kb/{self.kb}/documents/{new}/policy',headers=self.header,json=delayed).status_code,503)
        self.assertEqual(ask(policyDate='2026-02-01',identity='staff').json()['policyDecision']['trace']['selectedDocumentIds'],[new])
        legacy=self.upload('未标注旧资料住宿说明。')
        self.assertEqual({r['docId'] for r in ask(policyKey='__legacy__').json()['references']},{str(legacy)})
        self.client.delete(f'/api/kb/{self.kb}/documents/{new}',headers=self.header)
        self.assertEqual(ask(policyDate='2026-02-01',identity='staff').json()['answerStatus'],'not_applicable')

    def test_policy_conflict_cycles_and_permissions(self):
        first=self.upload('住宿300元。');second=self.upload('住宿400元。')
        body={'policyKey':'x','version':'1','source':'教学','identities':[]}
        for doc in [first,second]:self.client.put(f'/api/kb/{self.kb}/documents/{doc}/policy',headers=self.header,json=body)
        result=self.client.post('/api/chat/completions',headers=self.header,json={'kbId':self.kb,'question':'住宿多少钱','searchMode':'keyword'})
        self.assertEqual(result.status_code,200,result.text);self.assertEqual(result.json()['answerStatus'],'policy_conflict')
        self.client.put(f'/api/kb/{self.kb}/documents/{second}/policy',headers=self.header,json={**body,'supersedes':[first]})
        self.assertEqual(self.client.put(f'/api/kb/{self.kb}/documents/{first}/policy',headers=self.header,json={**body,'supersedes':[second]}).status_code,422)
        other=self.client.post('/api/auth/register',json={'username':'policy_other','email':'policy@test.local','password':'fixture123'}).json()
        h={'Authorization':'Bearer '+other['token']}
        self.assertEqual(self.client.get(f'/api/kb/{self.kb}/documents/{first}/policy',headers=h).status_code,403)
        self.assertEqual(self.client.put(f'/api/kb/{self.kb}/documents/{first}/policy',headers=h,json=body).status_code,403)


    def test_digital_contract_import_compatibility_and_source_mismatch(self):
        response=self.client.post('/api/demo/digital-after-sales',headers=self.header,json={});self.assertEqual(response.status_code,200,response.text)
        data=response.json();kb=data['kbId'];old=data['documents'][0];new=data['documents'][1]
        context={'kbId':kb,'question':'受理窗口和材料是什么','searchMode':'keyword','purchasedOn':'2026-10-31','deliveredOn':'2026-11-05','applicationOn':'2026-11-12','channel':'direct','category':'standard_accessory','action':'return','policyDate':'2099-01-01','identity':'staff'}
        answer=self.client.post('/api/chat/explain',headers=self.header,json=context).json()
        self.assertEqual(answer['policyDecision']['trace']['windowDays'],7)
        prompt=routes.rag.prompt_preview(kb,answer['queryId']).finalPrompt
        self.assertIn('2026-10-31',prompt);self.assertIn('未核验',prompt);self.assertNotIn('2099-01-01',prompt)
        self.assertEqual(answer['policyDecision']['trace']['selectedDocumentIds'],[old['documentId']])
        meta=old['metadata'];body={k:v for k,v in meta.items() if k not in ['documentId','revision','updatedAt']};body['version']='owner-edited-label'
        self.assertEqual(self.client.put(f'/api/kb/{kb}/documents/{old["documentId"]}/policy',headers=self.header,json=body).status_code,200)
        with patch.object(routes.rag,'index_document',side_effect=ProviderError('isolated failure')):
            r=self.client.put(f'/api/kb/{kb}/documents/{old["documentId"]}',headers=self.header,files={'file':('bad.txt','商业窗口30日。'.encode())});self.assertEqual(r.status_code,502)
        self.assertEqual(self.client.post('/api/chat/explain',headers=self.header,json=context).status_code,409)
        self.assertEqual(self.client.post(f'/api/kb/{kb}/documents/{old["documentId"]}/rebuild',headers=self.header,json={}).status_code,200)
        result=self.client.post('/api/chat/explain',headers=self.header,json=context).json();self.assertEqual(result['answerStatus'],'policy_conflict');self.assertFalse(result['modelCalled'])
        self.assertEqual(self.client.delete(f'/api/kb/{kb}/documents/{old["documentId"]}',headers=self.header).status_code,204)
        self.assertEqual(self.client.post('/api/chat/explain',headers=self.header,json=context).json()['answerStatus'],'not_applicable')
        other=self.client.post('/api/auth/register',json={'username':'digital_other','email':'digital@test.local','password':'fixture123'}).json();h={'Authorization':'Bearer '+other['token']}
        self.assertEqual(self.client.get(f'/api/kb/{kb}/documents/{new["documentId"]}/policy',headers=h).status_code,403)
        self.assertEqual(self.client.post('/api/chat/explain',headers=h,json=context).status_code,403)

if __name__ == "__main__":
    unittest.main()
