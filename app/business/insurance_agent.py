"""Bounded autonomous insurance tool agent with durable LangGraph state.

The model chooses tools; server code binds identity/product/version and validates
arguments. Final text remains untrusted until the caller's evidence validator.
Completed nodes resume from checkpoints. An uncertain in-flight paid model call
is never silently repeated; read-only tools may be retried after interruption.
"""

import copy
import hashlib
import json
import math
import time
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph
from app.services.providers import ProviderError
from app.business.insurance_model_view import model_tool_view
from app.business.insurance_question import is_personal_claim_status_question


class AgentExecutionError(RuntimeError):
    pass


class AgentLimitExceeded(AgentExecutionError):
    pass


class AgentRecoveryRequired(AgentExecutionError):
    pass


class AgentModelUnavailable(AgentExecutionError):
    pass


class AgentProtocolError(AgentExecutionError):
    def __init__(self, message, *, raw=None, trace=None):
        super().__init__(message)
        self.raw = raw
        self.trace = trace or []


TOOL_SCHEMAS = [
    {"type": "function", "function": {
        "name": "query_candidate_products",
        "description": "查询课程历史演示及自有教学产品目录、类别和可用版本。没有明确预算时premium_min传null或不传。演示起始价不代表客户实际保费或适用性。",
        "parameters": {"type": "object", "properties": {
            "categories": {"type": "array", "items": {"type": "string", "enum": ["medical", "critical_illness", "life", "accident"]}, "minItems": 1, "maxItems": 4},
            "premium_min": {"type": ["number", "null"], "minimum": 0, "maximum": 100000000,
                "description": "没有明确预算时必须用null或省略，不要填0。课程参数名：产品起始保费必须严格小于此上限，不是个人实际报价；有上限时未知价格被排除。"},
            "limit_per_category": {"type": "integer", "minimum": 1, "maximum": 5},
        }, "required": ["categories"], "additionalProperties": False},
    }},
    {"type": "function", "function": {
        "name": "retrieve_insurance_clause",
        "description": "检索当前绑定保险产品和版本的条款。回答具体条款前必须调用；不能自行更改绑定或借用其他版本。返回编号原文及最终证据JSON写法。",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "minLength": 1, "maxLength": 2000},
            "productId": {"type": "string", "minLength": 1, "maxLength": 128},
            "productVersion": {"type": "string", "minLength": 1, "maxLength": 128},
        }, "required": ["query", "productId", "productVersion"],
            "additionalProperties": False},
    }},
]


class AgentState(TypedDict, total=False):
    scope: dict
    messages: list[dict]
    pending: list[dict]
    active_tool: dict | None
    model_calls: int
    tool_calls: int
    model_inflight: bool
    started_at: float
    expires_at: float
    raw: str | None
    trace: list[dict]
    tool_results: list[dict]
    last_retrieval: dict | None


def _scope(owner_id, thread_id, request_id, input_digest, product_id, product_version,
           coordination="single", allowed_source_id=None):
    for name, value in (("owner", owner_id), ("thread", thread_id), ("request", request_id)):
        if not str(value).strip() or len(str(value)) > 256:
            raise ValueError("Invalid agent " + name)
    if len(str(input_digest)) != 64 or any(c not in "0123456789abcdef" for c in str(input_digest)):
        raise ValueError("Agent input_digest must be a SHA-256 hex digest")
    for value in (product_id, product_version):
        if value is not None and (not isinstance(value, str) or not value or len(value) > 128):
            raise ValueError("Invalid bound product/version")
    scope = {"owner": str(owner_id), "thread": str(thread_id), "request": str(request_id),
            "digest": input_digest, "productId": product_id, "productVersion": product_version}
    if coordination not in {"single", "collaborative"}:
        raise ValueError("Invalid insurance coordination mode")
    if coordination == "collaborative":
        if not product_id or not product_version or not isinstance(allowed_source_id, str) or not allowed_source_id:
            raise ValueError("Collaboration requires a trusted product/version/source binding")
        scope.update(coordination=coordination, allowedSourceId=allowed_source_id)
    return scope


def agent_checkpoint_key(owner_id, thread_id, request_id, input_digest,
                         product_id=None, product_version=None, coordination="single", allowed_source_id=None):
    scope = _scope(owner_id, thread_id, request_id, input_digest, product_id, product_version, coordination, allowed_source_id)
    encoded = json.dumps(scope, sort_keys=True, separators=(",", ":")).encode()
    return ("insurance-collaboration-v1:" if coordination == "collaborative" else "insurance-agent-v1:") + hashlib.sha256(encoded).hexdigest()


def _config(scope):
    key = agent_checkpoint_key(scope["owner"], scope["thread"], scope["request"],
                               scope["digest"], scope["productId"], scope["productVersion"],
                               scope.get("coordination", "single"), scope.get("allowedSourceId"))
    return {"configurable": {"thread_id": key}, "recursion_limit": 48}


def _emit(emit, kind, data):
    if emit is not None:
        # Observers cannot change persisted execution or trigger paid retries.
        try:
            emit(kind, data)
        except Exception:
            pass


def _arguments(call, scope):
    function = call.get("function", {})
    name = function.get("name")
    if name not in {"query_candidate_products", "retrieve_insurance_clause"}:
        raise ValueError("unknown_tool")
    arguments = function.get("arguments", "{}")
    if not isinstance(arguments, str) or len(arguments) > 4096:
        raise ValueError("invalid_arguments")
    args = json.loads(arguments)
    if not isinstance(args, dict):
        raise ValueError("arguments_must_be_object")
    if name == "query_candidate_products":
        if set(args) - {"category", "categories", "premium_min", "limit", "limit_per_category"}:
            raise ValueError("unexpected_product_query_argument")
        categories = ("medical", "critical_illness", "life", "accident")
        if "category" in args and args["category"] not in categories:
            raise ValueError("unknown_category")
        if "category" in args and "categories" in args:
            raise ValueError("ambiguous_categories")
        if "categories" in args and (not isinstance(args["categories"], list)
                or not 1 <= len(args["categories"]) <= 4
                or any(not isinstance(c, str) or c not in categories for c in args["categories"])):
            raise ValueError("invalid_categories")
        if "limit" in args and (type(args["limit"]) is not int or not 1 <= args["limit"] <= 5):
            raise ValueError("invalid_limit")
        if "limit_per_category" in args and (type(args["limit_per_category"]) is not int or not 1 <= args["limit_per_category"] <= 5):
            raise ValueError("invalid_limit")
        if "premium_min" in args and args["premium_min"] is not None and (
                type(args["premium_min"]) not in (int, float)
                or not math.isfinite(args["premium_min"]) or not 0 <= args["premium_min"] <= 100000000):
            raise ValueError("invalid_premium_threshold")
    else:
        if set(args) != {"query", "productId", "productVersion"}:
            raise ValueError("invalid_retrieval_arguments")
        if not isinstance(args["query"], str) or not 1 <= len(args["query"].strip()) <= 2000:
            raise ValueError("invalid_query")
        if not scope["productId"] or not scope["productVersion"]:
            raise ValueError("binding_required_ask_user_to_select_product_version")
        if args["productId"] != scope["productId"] or args["productVersion"] != scope["productVersion"]:
            raise ValueError("bound_product_version_mismatch")
    return name, args


def _build_graph(client, tools, checkpointer, emit, max_model_calls, max_tool_calls, max_seconds,
                 *, coordination="single", review_client=None, usage=None, actual_question=None):
    if coordination == "collaborative":
        from app.business.insurance_collaboration_graph import build_graph
        return build_graph(client, review_client, tools, checkpointer, emit, usage,
                           max_model_calls, max_tool_calls, max_seconds)
    def check_deadline(state):
        if time.time() > state.get("expires_at", state["started_at"] + max_seconds):
            raise AgentLimitExceeded("保险顾问执行超时，请检查历史后重新发起请求。")

    def prepare_model(state):
        check_deadline(state)
        if state["model_calls"] >= max_model_calls:
            raise AgentLimitExceeded("保险顾问已达到本轮模型调用上限。")
        count = state["model_calls"] + 1
        _emit(emit, "model_start", {"call": count})
        return {"model_calls": count, "model_inflight": True,
                "trace": [*state["trace"], {"event": "model_reserved", "call": count}]}

    def model(state):
        check_deadline(state)
        if sum(len(json.dumps(m, ensure_ascii=False)) for m in state["messages"]) > 120000:
            raise AgentLimitExceeded("保险顾问上下文超过本轮预算。")
        try:
            message = client.chat_tools(copy.deepcopy(state["messages"]), tools=TOOL_SCHEMAS, tool_choice="auto")
        except ProviderError:
            raise AgentModelUnavailable("保险顾问模型调用失败；未自动重试，请检查历史后明确重发。") from None
        if not isinstance(message, dict) or message.get("role", "assistant") != "assistant":
            raise AgentExecutionError("模型返回不兼容的工具消息。")
        calls = message.get("tool_calls") or []
        if not isinstance(calls, list) or len(calls) > max_tool_calls:
            raise AgentExecutionError("模型返回过多或无效工具调用。")
        if calls:
            ids = [call.get("id") for call in calls if isinstance(call, dict)]
            if len(ids) != len(calls) or any(not isinstance(i, str) or not i or len(i) > 256 for i in ids) or len(set(ids)) != len(ids):
                raise AgentExecutionError("模型返回无效工具调用标识。")
            if any(not isinstance(c.get("function"), dict) for c in calls):
                raise AgentExecutionError("模型返回无效工具函数。")
            if any(not isinstance(c["function"].get("name"), str)
                   or len(c["function"]["name"]) > 128 for c in calls):
                raise AgentExecutionError("模型返回无效工具名称。")
            if len(json.dumps(calls, ensure_ascii=False)) > 20000:
                raise AgentLimitExceeded("模型工具调用参数超过预算。")
            if message.get("content") is not None and not isinstance(message["content"], str):
                raise AgentExecutionError("模型返回无效工具说明。")
            normalized = {"role": "assistant", "content": message.get("content") or None,
                          "tool_calls": calls}
            raw = None
        else:
            raw = message.get("content")
            if not isinstance(raw, str) or not raw.strip() or len(raw) > 24000:
                raise AgentExecutionError("模型未返回有效的最终证据解释。")
            normalized = {"role": "assistant", "content": raw}
        _emit(emit, "model_done", {"call": state["model_calls"],
                                   "toolCount": len(calls), "finalCandidate": not bool(calls)})
        return {"messages": [*state["messages"], normalized], "pending": calls,
                "raw": raw, "model_inflight": False,
                "trace": [*state["trace"], {"event": "model_completed", "call": state["model_calls"],
                                           "tools": [c.get("function", {}).get("name", "unknown") for c in calls]}]}

    def prepare_tool(state):
        check_deadline(state)
        if state["tool_calls"] >= max_tool_calls:
            raise AgentLimitExceeded("保险顾问已达到本轮工具调用上限。")
        return {"active_tool": state["pending"][0], "pending": state["pending"][1:],
                "tool_calls": state["tool_calls"] + 1}

    def tool(state):
        check_deadline(state)
        call = state["active_tool"]
        name = call.get("function", {}).get("name", "unknown")
        _emit(emit, "tool_start", {"tool": name, "call": state["tool_calls"]})
        try:
            name, args = _arguments(call, state["scope"])
        except (ValueError, TypeError, KeyError):
            # Never execute invalid arguments. The model can correct its own call.
            output = {"error": "invalid_or_out_of_scope_arguments",
                      "instruction": "请遵守工具参数和当前绑定产品/版本，必要时请用户补充。"}
        else:
            if name not in tools:
                raise AgentExecutionError("保险顾问工具尚未配置。")
            # Only read-only, server-bound callbacks are registered here.
            output = tools[name](args)
        if not isinstance(output, dict):
            raise AgentExecutionError("保险顾问工具返回格式无效。")
        encoded = json.dumps(output, ensure_ascii=False)
        if len(encoded) > 48000:
            raise AgentLimitExceeded("保险顾问工具结果超出上下文预算。")
        success = "error" not in output
        receipt = {"tool": name, "call": state["tool_calls"], "ok": success,
                   "outputHash": hashlib.sha256(encoded.encode()).hexdigest()}
        model_encoded = json.dumps(model_tool_view(name, output, question=actual_question), ensure_ascii=False)
        _emit(emit, "tool_done", receipt)
        updates = {"messages": [*state["messages"], {"role": "tool", "tool_call_id": call["id"],
                    "name": name, "content": model_encoded}], "active_tool": None,
                   "tool_results": [*state["tool_results"], {**receipt, "output": output}],
                   "trace": [*state["trace"], {"event": "tool_completed", **receipt}]}
        if name == "retrieve_insurance_clause" and success:
            # Each result owns a fresh source directory; never union stale numbers.
            updates["last_retrieval"] = output
        return updates

    def after_tool(state):
        # This node starts only after the tool result was durably committed.
        # A disconnect/crash here can resume without repeating paid retrieval.
        _emit(emit, "tool_checkpointed", {"call": state["tool_calls"], "saved": True})
        return {}

    builder = StateGraph(AgentState)
    builder.add_node("prepare_model", prepare_model)
    builder.add_node("model", model)
    builder.add_node("prepare_tool", prepare_tool)
    builder.add_node("tool", tool)
    builder.add_node("after_tool", after_tool)
    builder.add_edge(START, "prepare_model")
    builder.add_edge("prepare_model", "model")
    builder.add_conditional_edges("model", lambda s: "prepare_tool" if s["pending"] else END)
    builder.add_edge("prepare_tool", "tool")
    builder.add_edge("tool", "after_tool")
    builder.add_conditional_edges("after_tool", lambda s: "prepare_tool" if s["pending"] else "prepare_model")
    return builder.compile(checkpointer=checkpointer)


def inspect_agent_checkpoint(checkpointer, *, owner_id, thread_id, request_id, input_digest,
                             product_id=None, product_version=None, coordination="single", allowed_source_id=None):
    scope = _scope(owner_id, thread_id, request_id, input_digest, product_id, product_version, coordination, allowed_source_id)
    graph = _build_graph(None, {}, checkpointer, None, 4, 4, 180, coordination=coordination)
    snapshot = graph.get_state(_config(scope))
    exists = bool(snapshot.values)
    if exists and snapshot.values.get("scope") != scope:
        raise AgentExecutionError("检查点身份或请求范围不匹配。")
    uncertain_model = exists and "model" in snapshot.next and snapshot.values.get("model_inflight", False)
    active = snapshot.values.get("active_tool") or {}
    uncertain_retrieval = (exists and "tool" in snapshot.next
                           and active.get("function", {}).get("name") == "retrieve_insurance_clause")
    expired = exists and bool(snapshot.next) and time.time() > snapshot.values.get("expires_at", float("inf"))
    reason = ("execution_expired" if expired else "uncertain_model_outcome" if uncertain_model
              else "uncertain_retrieval_outcome" if uncertain_retrieval else "saved" if exists else "not_found")
    return {"exists": exists, "completed": exists and not snapshot.next,
            "next": list(snapshot.next), "resumable": exists and not (uncertain_model or uncertain_retrieval or expired),
            "reason": reason}


def run_insurance_agent(client, *, owner_id, thread_id, request_id, input_digest,
                        system_prompt, user_prompt, tools, checkpointer, product_id=None,
                        product_version=None, emit=None, max_model_calls=4,
                        max_tool_calls=4, max_seconds=180, coordination="single", allowed_source_id=None,
                        review_client=None, usage=None, review_question=None, review_statements=None):
    if not 1 <= max_model_calls <= 8 or not 1 <= max_tool_calls <= 8 or not 1 <= max_seconds <= 600:
        raise ValueError("Invalid agent execution budget")
    if checkpointer is None:
        raise ValueError("Insurance agent requires a persistent checkpointer")
    if coordination == "collaborative" and usage is None:
        raise ValueError("Collaboration requires a durable shared usage ledger")
    scope = _scope(owner_id, thread_id, request_id, input_digest, product_id, product_version, coordination, allowed_source_id)
    question = review_question if review_question is not None else user_prompt
    if product_id and product_version and is_personal_claim_status_question(question):
        event = {"event": "scope_refusal", "reason": "personal_claim_status_unavailable"}
        _emit(emit, "scope_refusal", {"reason": event["reason"]})
        return {
            "raw": json.dumps({"decision": "refuse", "reason": "insufficient", "evidence": []}),
            "trace": [event], "toolResults": [], "lastRetrieval": None,
            "checkpointThread": None, "resumed": False, "modelCalls": 0, "toolCalls": 0,
            "collaboration": {"mode": coordination, "roles": [], "returnCount": 0, "handoffs": [],
                              "review": {"verdict": "SKIPPED", "reason": event["reason"], "issues": [], "rounds": 0},
                              "budget": {"chatCalls": 0, "toolCalls": 0}},
        }
    config = _config(scope)
    graph = _build_graph(client, tools, checkpointer, emit, max_model_calls, max_tool_calls, max_seconds,
                         coordination=coordination, review_client=review_client, usage=usage, actual_question=review_question)
    status = inspect_agent_checkpoint(checkpointer, owner_id=owner_id, thread_id=thread_id,
                                      request_id=request_id, input_digest=input_digest,
                                      product_id=product_id, product_version=product_version,
                                      coordination=coordination, allowed_source_id=allowed_source_id)
    resumed = status["exists"]
    if resumed:
        if not status["resumable"]:
            if status["reason"] == "execution_expired":
                raise AgentLimitExceeded("上次执行已超过恢复期限，请检查历史后用新请求重试。")
            raise AgentRecoveryRequired("上次模型或检索调用的完成状态不确定，不能自动重复扣费。请检查历史后用新请求重试。")
        _emit(emit, "checkpoint_resumed", {"completed": status["completed"], "next": status["next"]})
        initial = None
    else:
        initial = {"scope": scope, "messages": [{"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}], "pending": [], "active_tool": None,
                   "model_calls": 0, "tool_calls": 0, "model_inflight": False,
                   "started_at": time.time(), "expires_at": time.time() + max_seconds,
                   "raw": None, "trace": [], "tool_results": [],
                   "last_retrieval": None}
        if coordination == "collaborative":
            initial.update(role="advisor", review_messages=[], review=None, review_rounds=0,
                           return_count=0, local_model_calls=0, handoffs=[], candidate_valid=False,
                           revised_retrieval=False, review_retrievals=[], candidate_history=[],
                           review_question=review_question or user_prompt, review_statements=review_statements or {})
    state = graph.invoke(initial, config, durability="sync")
    if product_id and product_version and state["last_retrieval"] is None:
        raise AgentProtocolError("retrieval_required: 模型未检索指定版本条款，最终解释已拦截。",
                                 raw=state["raw"], trace=state["trace"])
    if coordination == "collaborative":
        from app.business.insurance_collaboration_graph import public_collaboration
        collaboration = public_collaboration(state, usage)
    else:
        collaboration = {"mode": "single", "protocol": "insurance-agent-v1",
                         "roles": [{"id": "advisor", "label": "保险顾问", "status": "COMPLETED",
                                    "modelCalls": state["model_calls"], "toolCalls": state["tool_calls"]}],
                         "review": {"verdict": "SKIPPED", "reason": "显式单Agent或目录咨询路径。", "issues": [], "rounds": 0},
                         "returnCount": 0, "handoffs": [], "budget": {"chatCalls": state["model_calls"], "toolCalls": state["tool_calls"]}}
    return {"raw": state["raw"], "trace": state["trace"], "toolResults": state["tool_results"],
            "lastRetrieval": state["last_retrieval"], "checkpointThread": config["configurable"]["thread_id"],
            "resumed": resumed, "modelCalls": state["model_calls"], "toolCalls": state["tool_calls"],
            "collaboration": collaboration}
