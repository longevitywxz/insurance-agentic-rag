"""JWT-owned durable chat adapter with bounded SSE execution events."""

import json, time, uuid, hashlib
from dataclasses import dataclass
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field, ConfigDict
from sqlalchemy import select, update, delete
from app.business.database import Session, insurance_threads
from app.business.security import current_user
from app.business import insurance
from app.business import insurance_stream

router = APIRouter(prefix="/api/insurance")
BOOT_ID = uuid.uuid4().hex
LEASE_SECONDS = 600


def public_agent(agent):
    """Expose collaboration metadata, never raw candidates or either model prompt."""
    if not isinstance(agent, dict):
        return None
    result = {k: agent[k] for k in ('checkpointThread', 'resumed', 'modelCalls', 'toolCalls') if k in agent}
    collaboration = agent.get('collaboration')
    if isinstance(collaboration, dict):
        result['collaboration'] = {k: collaboration[k] for k in (
            'mode', 'protocol', 'roles', 'review', 'returnCount', 'handoffs', 'budget') if k in collaboration}
    return result


def compact_run(run):
    result = {
        k: run[k]
        for k in [
            "runId",
            "revision",
            "context",
            "evidence",
            "state",
            "clarifications",
            "nextAction",
            "contextChanges",
            "candidates",
        ]
        if k in run
    }
    if run.get('agent'):
        result['agent'] = public_agent(run['agent'])
    return result


class Title(BaseModel):
    title: str = Field(default="保险咨询", min_length=1, max_length=100)


class Message(BaseModel):
    model_config = ConfigDict(extra="forbid")
    requestId: str = Field(min_length=1, max_length=100)
    revision: int = Field(ge=1)
    context: insurance.Ask


class Resume(BaseModel):
    model_config = ConfigDict(extra="forbid")
    revision: int = Field(ge=1)
    confirm: bool


@dataclass
class Claimed:
    ident: str
    body: Message
    user: dict
    payload: dict
    claim_revision: int


def agent_context(ident, request_id, user, base_run=None):
    # These values originate from authenticated ownership and our route, never
    # model-generated tool arguments or a caller supplied x-user-id header.
    context = {"owner_id": user["id"], "thread_id": ident, "request_id": request_id}
    if base_run:
        context.update(run_id=base_run["runId"], run_revision=base_run["revision"])
    return context


def owned(ident, user):
    with Session() as db:
        r = (
            db.execute(
                select(insurance_threads).where(
                    insurance_threads.c.id == ident,
                    insurance_threads.c.user_id == user["id"],
                )
            )
            .mappings()
            .first()
        )
    if not r:
        raise HTTPException(404, "Conversation not found")
    r = dict(r)
    p = json.loads(r["payload_json"])
    if r["busy"] and (
        p.get("claimBoot") != BOOT_ID
        or time.time() - p.get("claimAt", 0) > LEASE_SECONDS
    ):
        p["blocked"] = True
        p["lastError"] = (
            "上次请求中断。可检查是否有安全续接的检查点；未确认前不会自动重跑。没有可续接检查点时请新建咨询。"
        )
        for item in p["requests"].values():
            if item["state"] == "running":
                item["state"] = "interrupted"
        with Session.begin() as db:
            changed = db.execute(
                update(insurance_threads)
                .where(
                    insurance_threads.c.id == ident,
                    insurance_threads.c.revision == r["revision"],
                    insurance_threads.c.busy == True,
                )
                .values(
                    busy=False,
                    revision=r["revision"] + 1,
                    payload_json=json.dumps(p, ensure_ascii=False),
                )
            )
            if changed.rowcount == 1:
                r.update(
                    busy=False,
                    revision=r["revision"] + 1,
                    payload_json=json.dumps(p, ensure_ascii=False),
                )
    return r


def view(r):
    return {
        "id": r["id"],
        "title": r["title"],
        "revision": r["revision"],
        "busy": r["busy"],
        "created_at": r["created_at"],
        "updated_at": r["updated_at"],
    }


def history(r):
    p = json.loads(r["payload_json"])
    return {
        **view(r),
        "messages": p["messages"],
        "run": compact_run(p["run"]) if p["run"] else None,
        "lastError": p.get("lastError"),
        "blocked": p.get("blocked", False),
        "interruptedRequestId": next((key for key, item in reversed(list(p["requests"].items()))
                                      if item["state"] == "interrupted" and item.get("context")), None),
    }


@router.get("/threads")
def list_threads(user=Depends(current_user)):
    with Session() as db:
        return [
            view(r)
            for r in db.execute(
                select(insurance_threads)
                .where(insurance_threads.c.user_id == user["id"])
                .order_by(insurance_threads.c.updated_at.desc())
            ).mappings()
        ]


@router.post("/threads")
def create(body: Title, user=Depends(current_user)):
    ident = uuid.uuid4().hex
    now = time.time()
    with Session.begin() as db:
        db.execute(
            insurance_threads.insert().values(
                id=ident,
                user_id=user["id"],
                title=body.title,
                payload_json=json.dumps({"messages": [], "requests": {}, "run": None}),
                created_at=now,
                updated_at=now,
            )
        )
    return history(owned(ident, user))


@router.get("/threads/{ident}")
def get(ident: str, user=Depends(current_user)):
    return history(owned(ident, user))


@router.patch("/threads/{ident}")
def rename(ident: str, body: Title, user=Depends(current_user)):
    r = owned(ident, user)
    with Session.begin() as db:
        if (
            db.execute(
                update(insurance_threads)
                .where(
                    insurance_threads.c.id == ident,
                    insurance_threads.c.revision == r["revision"],
                    insurance_threads.c.busy == False,
                )
                .values(
                    title=body.title, revision=r["revision"] + 1, updated_at=time.time()
                )
            ).rowcount
            != 1
        ):
            raise HTTPException(409, "Conversation changed or busy")
    return history(owned(ident, user))


@router.delete("/threads/{ident}")
def remove(ident: str, user=Depends(current_user)):
    r = owned(ident, user)
    with Session.begin() as db:
        if (
            db.execute(
                delete(insurance_threads).where(
                    insurance_threads.c.id == ident,
                    insurance_threads.c.revision == r["revision"],
                    insurance_threads.c.busy == False,
                )
            ).rowcount
            != 1
        ):
            raise HTTPException(409, "Conversation changed or busy")
    return {"deleted": True}


def claim_message(ident, body, user):
    r = owned(ident, user)
    p = json.loads(r["payload_json"])
    if p.get("blocked"):
        raise HTTPException(409, p["lastError"])
    digest = hashlib.sha256(body.context.model_dump_json().encode()).hexdigest()
    previous = p["requests"].get(body.requestId)
    if previous:
        if previous["hash"] != digest:
            raise HTTPException(409, "Request ID used for different input")
        if previous["state"] != "completed":
            raise HTTPException(
                409,
                "Previous attempt failed or interrupted; inspect history before a new request",
            )
        return history(r)
    if r["busy"] or r["revision"] != body.revision:
        raise HTTPException(409, "Conversation busy or changed; reload")
    p["requests"][body.requestId] = {
        "hash": digest, "state": "running", "context": body.context.model_dump(),
        "baseRun": p["run"],
    }
    p.update(claimBoot=BOOT_ID, claimAt=time.time(), lastError=None)
    with Session.begin() as db:
        if (
            db.execute(
                update(insurance_threads)
                .where(
                    insurance_threads.c.id == ident,
                    insurance_threads.c.revision == body.revision,
                    insurance_threads.c.busy == False,
                )
                .values(
                    busy=True,
                    revision=body.revision + 1,
                    payload_json=json.dumps(p, ensure_ascii=False),
                )
            ).rowcount
            != 1
        ):
            raise HTTPException(409, "Concurrent message; reload")
    return Claimed(ident, body, user, p, body.revision + 1)


def finish_message(claim, event_callback=None):
    ident, body, user, p = claim.ident, claim.body, claim.user, claim.payload
    emit = event_callback or (lambda name, data: None)
    context = agent_context(ident, body.requestId, user, p["requests"][body.requestId].get("baseRun"))
    try:
        emit("progress", {"stage": "consultation", "status": "started"})
        if p["run"]:
            ctx = body.context.model_copy(update={"revision": p["run"]["revision"]})
            run = insurance.turn(p["run"]["runId"], ctx, user,
                                 event_callback=emit, agent_context=context)
        else:
            run = insurance.consult(body.context, user,
                                    event_callback=emit, agent_context=context)
        p["run"] = compact_run(run)
        p["messages"] += [
            {"role": "user", "content": body.context.question},
            {
                "role": "assistant",
                "content": run["answer"],
                "evidence": run["evidence"],
                "state": run["state"],
                "clarifications": run["clarifications"],
                "nextAction": run.get("nextAction"),
                "contextChanges": run.get("contextChanges", []),
                "candidates": run.get("candidates", []),
                **({'agent': public_agent(run['agent'])} if run.get('agent') else {}),
            },
        ]
        p["requests"][body.requestId]["state"] = "completed"
    except Exception:
        p["requests"][body.requestId]["state"] = "failed"
        p["lastError"] = (
            "本次请求失败，未显示新答复。请检查资料/服务后重新发送；重复requestId不会自动重跑。"
        )
        with Session.begin() as db:
            db.execute(
                update(insurance_threads)
                .where(
                    insurance_threads.c.id == ident,
                    insurance_threads.c.revision == claim.claim_revision,
                    insurance_threads.c.busy == True,
                )
                .values(
                    busy=False,
                    payload_json=json.dumps(p, ensure_ascii=False),
                    updated_at=time.time(),
                )
            )
        raise
    with Session.begin() as db:
        if (
            db.execute(
                update(insurance_threads)
                .where(
                    insurance_threads.c.id == ident,
                    insurance_threads.c.revision == claim.claim_revision,
                    insurance_threads.c.busy == True,
                )
                .values(
                    payload_json=json.dumps(p, ensure_ascii=False),
                    busy=False,
                    revision=claim.claim_revision + 1,
                    updated_at=time.time(),
                )
            ).rowcount
            != 1
        ):
            raise HTTPException(409, "Conversation changed before completion")
    emit("progress", {"stage": "validated_result", "status": "persisted"})
    return history(owned(ident, user))


@router.post("/threads/{ident}/messages")
def send(ident: str, body: Message, user=Depends(current_user)):
    # The JSON compatibility route shares the same admission bound, so choosing
    # a different response format cannot bypass overload protection.
    insurance_stream.reserve_worker()
    try:
        claim = claim_message(ident, body, user)
        return finish_message(claim) if isinstance(claim, Claimed) else claim
    finally:
        insurance_stream.release_worker()


@router.post("/threads/{ident}/messages/stream")
def send_stream(ident: str, body: Message, user=Depends(current_user)):
    insurance_stream.reserve_worker()
    try:
        claim = claim_message(ident, body, user)
    except BaseException:
        insurance_stream.release_worker()
        raise
    if not isinstance(claim, Claimed):
        insurance_stream.release_worker()
        return insurance_stream.response(cached=claim)
    return insurance_stream.response(lambda emit: finish_message(claim, emit))


def claim_resume(ident, request_id, body, user):
    r = owned(ident, user)
    p = json.loads(r["payload_json"])
    item = p["requests"].get(request_id)
    if not body.confirm:
        raise HTTPException(422, "请确认后再续接；不会自动重新调用模型")
    if r["busy"] or r["revision"] != body.revision:
        raise HTTPException(409, "Conversation busy or changed; reload")
    if not item or item["state"] not in {"interrupted", "failed"} or not item.get("context"):
        raise HTTPException(409, "没有可续接的请求")
    original = insurance.Ask.model_validate(item["context"])
    digest = hashlib.sha256(original.model_dump_json().encode()).hexdigest()
    if digest != item["hash"]:
        raise HTTPException(409, "Stored request digest mismatch")
    status = insurance.agent_resume_status(original, user, agent_context(ident, request_id, user, item.get("baseRun")))
    if not status.get("resumable"):
        raise HTTPException(409, "检查点不能安全续接：" + status.get("reason", "unavailable"))
    item["state"] = "running"
    p.update(run=item.get("baseRun"), blocked=False, claimBoot=BOOT_ID, claimAt=time.time(), lastError=None)
    with Session.begin() as db:
        if db.execute(update(insurance_threads).where(
            insurance_threads.c.id == ident,
            insurance_threads.c.user_id == user["id"],
            insurance_threads.c.revision == body.revision,
            insurance_threads.c.busy == False,
        ).values(busy=True, revision=body.revision + 1,
                 payload_json=json.dumps(p, ensure_ascii=False))).rowcount != 1:
            raise HTTPException(409, "Conversation changed before resume")
    message = Message(requestId=request_id, revision=body.revision, context=original)
    return Claimed(ident, message, user, p, body.revision + 1)


@router.post("/threads/{ident}/messages/{request_id}/resume")
def resume_stream(ident: str, request_id: str, body: Resume, user=Depends(current_user)):
    insurance_stream.reserve_worker()
    try:
        claim = claim_resume(ident, request_id, body, user)
    except BaseException:
        insurance_stream.release_worker()
        raise
    return insurance_stream.response(lambda emit: finish_message(claim, emit))


@router.get("/current-user")
def me(user=Depends(current_user)):
    return {
        "id": user["id"],
        "username": user["username"],
        "email": user["email"],
        "displayName": None,
    }


@router.get("/public-products")
def public_products():
    from app.business.insurance_course_catalog import query_course_candidates
    catalog = query_course_candidates({})
    return {
        "notice": catalog["notice"],
        "products": [
            {
                "id": p["id"],
                "productId": p["productId"],
                "name": p["name"],
                "category": p["category"],
                "versions": p["versions"],
                "clause_name": p["clauseName"],
                "insurer": p["insurer"],
                "image_url": None,
                "description": p["description"],
                "min_premium": float(p["premiumFrom"]) if p["premiumFrom"] is not None else None,
                "max_premium": float(p["premiumTo"]) if p["premiumTo"] is not None else None,
                "target_group": p["targetGroup"],
                "sourceKind": p["sourceKind"],
                "priceNotice": p["priceNotice"],
                "importRequired": p["sourceKind"] == "course_historical_demo",
                "highlights": [
                    "课程历史演示目录，非真实报价" if p["sourceKind"] == "course_historical_demo" else "构造教学产品，暂无真实报价",
                    "咨询前请上传并确认对应PDF条款" if p["sourceKind"] == "course_historical_demo" else "确认版本并导入教学条款后咨询",
                    "不认定保障适用、承保或赔付",
                ],
                "status": "course_demo" if p["sourceKind"] == "course_historical_demo" else "teaching",
            }
            for p in catalog["products"]
        ]
    }
