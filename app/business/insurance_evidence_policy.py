"""A question-scoped view of source-derived insurance evidence.

This is an eligibility boundary, not a semantic judge. It never creates facts:
every displayed component is an interval in the supplied, hash-bound source.
Unknown or ambiguous wording keeps the original scope instead of guessing an
answer. Workflow boundaries come from the parsed original section headings.
"""

import hashlib
import json
import re


VERSION = "insurance-question-scope-v1"
STRUCTURE_VERSION = "insurance-evidence-structure-v1"


def _benefit_name(text):
    plain = "".join(text.split())
    plain = re.sub(r"^[\d.．、]+", "", plain)
    match = re.search(r"(?:申请|领取)([^，,。；;？?]{2,50}?(?:保险金|津贴))", plain)
    if match:
        name = match.group(1)
    else:
        match = re.search(r"^(.{2,50}?(?:保险金|津贴))(?:申请|所需)", plain)
        name = match.group(1) if match else None
    if name:
        name = name.removesuffix("保险金")
    return name


def _title_benefit_names(title):
    """A shared list title can explicitly name several eligible benefits."""
    plain = "".join(title.split())
    plain = re.sub(r"^[\d.．、]+", "", plain)
    before_application = re.split(r"申请|所需", plain, maxsplit=1)[0]
    if re.search(r"(?:保险金|津贴)$", before_application):
        names = [piece.removesuffix("保险金")
                 for piece in re.split(r"、|以及|及", before_application)
                 if re.search(r"(?:保险金|津贴)$", piece)]
        if names:
            return names
    name = _benefit_name(title)
    return [name] if name else []


def question_policy(question):
    if not isinstance(question, str) or not question.strip():
        raise ValueError("structured_evidence_requires_actual_question")
    plain = "".join(question.split())
    material = bool(re.search(r"材料|资料|证明|凭证|票据|收据|清单", plain))
    specific_item = bool(re.search(r"除.{0,24}(?:一般|常规|普通).{0,12}(?:外|以外)|哪(?:一)?张|哪(?:一)?份|特别(?:的)?(?:收据|凭证)|只(?:问|要|说).{0,12}(?:这|该|某)(?:一)?(?:份|项|张)", plain))
    # Merely mentioning reinstatement as the waiting-period starting point does
    # not request the reinstatement application procedure.
    waiting = bool(re.search(r"等待期|观察期", plain))
    waiting_only = waiting and not material and not re.search(r"如何(?:办理|申请)复效|复效(?:如何|怎么)(?:办理|申请)", plain)
    explicit_flows = []
    if re.search(r"就医资格|资格评估|治疗资格|医疗资格", plain):
        explicit_flows.append("treatment_qualification")
    if re.search(r"(?:申请|办理|领取|理赔).{0,30}(?:保险金|津贴|赔付)|理赔|索赔", plain):
        explicit_flows.append("claim_application")
    if re.search(r"(?:申请|办理).{0,16}(?:豁免|免交保费)", plain):
        explicit_flows.append("premium_waiver")
    if re.search(r"(?:申请|办理|手续|材料).{0,12}复效|复效.{0,12}(?:申请|办理|手续|材料)", plain) and not waiting_only:
        explicit_flows.append("reinstatement")
    provided = set()
    excluded = set()
    # The affirmative completion predicate must apply to the same short clause.
    # A question about whether a document is sufficient is not a completion.
    for clause in re.split(r"[，,。；;！？?]", plain):
        exclusion = re.fullmatch(r"(?:除了?|除去)(.+?)(?:以外|之外|外)?", clause)
        if exclusion and re.fullmatch(
            r"(?:保险合同|合同|保单|身份证明|身份证件|身份证|身份认定证明|和|、|及|与|有效)+",
            exclusion.group(1)):
            fields = exclusion.group(1)
            if re.search(r"合同|保单", fields):
                excluded.add("contract")
            if re.search(r"身份证|身份认定证明", fields):
                excluded.add("identity")
        if re.search(r"(?:未|没|不|尚未|还没)(?:经|有|已|经)?(?:准备|提供|提交|备齐|带)", clause):
            continue
        if re.search(r"(?:已|已经|都已|均已).{0,6}(?:准备|提供|提交|备齐|带齐)|(?:准备|提供|提交|备齐|带齐).{0,3}(?:好了|完毕|齐全|了)", clause):
            if re.search(r"(?:保险)?合同|保单", clause):
                provided.add("contract")
            if re.search(r"身份证|身份(?:证明|证件)", clause):
                provided.add("identity")
    no_list = bool(re.search(r"(?:不(?:用|需要|必|要)|无需).{0,8}(?:清单|列表|逐项|列举)|不问.{0,6}(?:材料|资料)", plain))
    requests_list = material and not no_list and bool(re.search(
        r"(?:哪些|哪几|什么).{0,6}(?:材料|资料|证明|票据|凭证)|(?:材料|资料)(?:清单|列表)|(?:材料|资料|证明|票据|凭证).{0,5}(?:有哪些|哪几项)", plain))
    requests_supplement = material and bool(re.search(r"(?:不全|不完整|不齐|缺项).{0,12}(?:怎么办|怎么|如何|补)|(?:怎么|如何).{0,8}(?:补齐|补件|补充)", plain))
    named_benefit = _benefit_name(plain)
    if named_benefit:
        # A user can refer to the already-bound policy as "this policy's X".
        # Demonstratives identify the policy; they are not part of a benefit
        # name in the original material-list heading.
        named_benefit = re.sub(
            r"^(?:(?:这|那|该|本)(?:一)?(?:份|款|个|项)(?:产品|合同)?(?:的)?)+", "", named_benefit)
    if named_benefit and (len(named_benefit) < 4 or re.search(r"什么|哪|这个|该项|相应|有关|本合同", named_benefit)):
        named_benefit = None
    return {"version": VERSION, "material": material,
            "specificItem": specific_item, "waitingOnly": waiting_only,
            "requestsList": requests_list, "requestsSupplement": requests_supplement,
            "namedBenefit": named_benefit,
            "flows": sorted(set(explicit_flows)), "providedKinds": sorted(provided),
            "excludedKinds": sorted(excluded),
            "questionSha256": hashlib.sha256(question.encode("utf-8")).hexdigest()}


def _validated_structure(text, structure, doc_id=None):
    if not isinstance(structure, dict) or structure.get("version") != STRUCTURE_VERSION:
        raise ValueError("unsupported_evidence_structure")
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    if structure.get("contentSha256") != digest:
        raise ValueError("structured_source_hash_mismatch")
    if structure.get("complete") is False:
        raise ValueError("incomplete_structured_rule")
    spans = structure.get("spans")
    if not isinstance(spans, list) or not spans:
        raise ValueError("structured_provenance_missing")
    covered = []
    for span in spans:
        a, b = span.get("outputStart"), span.get("outputEnd")
        pa, pb = span.get("part_start"), span.get("part_end")
        if any(type(v) is not int for v in (a, b, pa, pb)) or not 0 <= a < b <= len(text) or pb - pa != b - a or pa < 0:
            raise ValueError("structured_provenance_invalid")
        if doc_id is not None and str(span.get("doc_id")) != str(doc_id):
            raise ValueError("structured_provenance_wrong_document")
        covered.append((a, b))
    cursor = 0
    for a, b in sorted(covered):
        if a < cursor or text[cursor:a].strip():
            raise ValueError("structured_provenance_gap_or_overlap")
        cursor = b
    if text[cursor:].strip():
        raise ValueError("structured_provenance_gap_or_overlap")
    return digest


def scoped_units(text, structure, question, *, doc_id=None):
    """Return complete selectable groups plus an auditable exclusion reason.

    ``sourceSpans`` use offsets in this reference's unmodified ``content``.
    Multiple intervals are explicitly disjoint and joined only for display.
    They must never be interpreted as the enclosing continuous interval.
    """
    source_hash = _validated_structure(text, structure, doc_id)
    policy = question_policy(question)
    role = structure.get("role", "rule")
    workflow = structure.get("workflow") or {}
    kind = workflow.get("kind", "other")
    restricted_roles = {"material_list", "material_item", "supplement_notice", "process_rule"}
    flows = policy["flows"]
    reason = None
    if role in restricted_roles and flows and kind not in flows:
        reason = "different_or_unresolved_workflow"
    elif policy["waitingOnly"] and kind in {"reinstatement", "claim_application", "treatment_qualification", "premium_waiver"}:
        reason = "unasked_application_procedure"
    elif policy["material"] and policy["specificItem"] and role == "material_list":
        reason = "general_materials_explicitly_outside_focus"
    elif policy["material"] and not policy["specificItem"] and role == "material_item":
        reason = "remaining_materials_require_complete_list_group"
    # Sibling claims can share a parent application workflow. A named benefit
    # is therefore also bound to its own original subclause/list title. Shared
    # parent notices have no named benefit and remain available to both.
    if reason is None and policy["namedBenefit"] and kind == "claim_application":
        titles = [p.get("title", "") for p in structure.get("clausePath", [])]
        titles.append(structure.get("listTitle", ""))
        # A self-contained list item states its own applicable benefit. The
        # parent table can cover multiple benefits and must not override it.
        own_name = _benefit_name(text) if role == "material_item" and structure.get("selfContained") else None
        names = [own_name] if own_name else next(
            (names for title in reversed(titles) if (names := _title_benefit_names(title))), [])
        if not names and role in {"rule", "process_rule", "material_item"}:
            name = _benefit_name(text)
            names = [name] if name else []
        target = policy["namedBenefit"]
        explicit_names = [name for name in names if len(name) >= 4]
        if explicit_names and not any(name in target or target in name for name in explicit_names):
            reason = "different_explicit_benefit_subclause"
    if reason:
        return [], {"policy": policy, "eligible": False, "reason": reason}

    spans = [{"sourceStart": 0, "sourceEnd": len(text)}]
    omitted_kinds = set(policy["providedKinds"]) | set(policy["excludedKinds"])
    if role == "material_list" and policy["material"] and omitted_kinds:
        items = structure.get("items") or []
        if items:
            intervals = []
            cursor = 0
            for item in sorted(items, key=lambda i: i.get("start", -1)):
                a, b = item.get("start"), item.get("end")
                if type(a) is not int or type(b) is not int or not cursor <= a < b <= len(text):
                    raise ValueError("structured_material_item_invalid")
                cursor = b
                if item.get("kind") in omitted_kinds:
                    intervals.append((a, b))
            if intervals:
                spans, cursor = [], 0
                for a, b in intervals:
                    if text[cursor:a].strip():
                        spans.append({"sourceStart": cursor, "sourceEnd": a})
                    cursor = b
                if text[cursor:].strip():
                    spans.append({"sourceStart": cursor, "sourceEnd": len(text)})
    if not spans:
        return [], {"policy": policy, "eligible": False, "reason": "all_material_items_already_provided"}
    display = "\n".join(text[s["sourceStart"]:s["sourceEnd"]].strip() for s in spans)
    identity = json.dumps({"version": VERSION, "source": source_hash,
                           "policy": policy, "spans": spans}, sort_keys=True)
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:12]
    unit = {"unit": f"u1-{digest}", "text": display,
            "sourceSpans": spans, "sourceStart": spans[0]["sourceStart"],
            "sourceEnd": spans[-1]["sourceEnd"], "structured": True,
            "workflow": workflow, "role": role}
    supported = _displayed_supported_roles(text, structure, spans)
    if supported:
        unit["supportedRoles"] = supported
    return [unit], {"policy": policy, "eligible": True, "role": role, "workflow": workflow}


def _displayed_supported_roles(text, structure, displayed_spans):
    """Verify source annotation, ownership and actual displayed coverage."""
    from app.business.insurance_evidence_structure import source_supported_roles

    workflow = structure.get("workflow") or {}
    annotations = structure.get("supportedRoles", [])
    if not isinstance(annotations, list):
        raise ValueError("structured_supported_roles_invalid")
    # Recompute only the annotation proof over immutable source, not a question
    # answer. It prevents a metadata role/hash from asserting nonexistent text.
    source_proofs = source_supported_roles(text, workflow)
    supported = []
    for annotation in annotations:
        if not isinstance(annotation, dict) or annotation not in source_proofs:
            raise ValueError("structured_supported_role_proof_invalid")
        if annotation.get("workflowId") != workflow.get("id"):
            raise ValueError("structured_supported_role_workflow_mismatch")
        if all(any(d["sourceStart"] <= s["sourceStart"] < s["sourceEnd"] <= d["sourceEnd"]
                   for d in displayed_spans) for s in annotation["sourceSpans"]):
            supported.append(annotation)
    return supported


def validate_selected_roles(question, selections):
    """Enforce only explicit structural facets, not factual answer correctness.

    This check cannot certify that a selected rule answers a question. It stops
    a purported complete answer from dropping an explicitly requested whole
    material group or same-flow supplementation procedure.
    """
    policy = question_policy(question)
    roles = {s["role"] for s in selections}
    supporting = []
    for selection in selections:
        workflow_id = (selection.get("workflow") or {}).get("id")
        for proof in selection.get("supportedRoles", []):
            if workflow_id and proof.get("workflowId") == workflow_id and proof.get("role") == "supplement_notice":
                roles.add(proof["role"])
                supporting.append({"source": selection.get("source"), **proof})
    required = set()
    if policy["specificItem"] and policy["material"]:
        required.add("material_item")
    elif policy["requestsList"]:
        required.add("material_list")
    if policy["requestsSupplement"]:
        required.add("supplement_notice")
    missing = sorted(required - roles)
    return {"policyVersion": VERSION, "requiredRoles": sorted(required),
            "selectedRoles": sorted(roles), "missingRoles": missing,
            **({"supportingRoleEvidence": supporting} if supporting else {})}
