"""Bounded, inspectable question planning for the teaching insurance workflow.

The plan is made from the current question, never evaluation IDs or gold. It is
an aid to evidence selection, not a semantic judge. A topic mentioned as patient
background is not automatically a request to explain that topic's rules.
"""

import re


FACET_LABELS = {
    "scope": "责任范围（实际约定的就诊或事件范围，不只是提醒核对类型）",
    "conditions": "机构及适用条件（名称已填不等于资格已核实）",
    "verification": "提交、真实性核验与批准权限的区别",
}

# These are the workflow's three chapter roles, not product facts or answers.
# Normative phrases distinguish "合同内住院是否仍要确认" from background
# such as "昨天去住院，只想问发票". Institution synonyms are normalized into
# one role so the planner and the post-generation guard cannot silently disagree.
_SCOPE_REQUEST = re.compile(
    r"范围|责任|约定住院|"
    r"(?:合同|条款|保单)(?:内|中|约定|规定)(?:的)?(?:住院|门诊|医疗|意外)|"
    r"(?:住院|门诊|医疗|意外).{0,8}(?:是否属于|算不算|是否覆盖|能否报销)"
)
_INSTITUTION = re.compile(r"机构|医院|医疗单位|医疗点|诊所|卫生院")
_VERIFICATION = re.compile(r"提交|交完|交齐|递交|递过|获批|批准|审批|赔钱|赔款|到账")
_FOCUS = re.compile(r"只想问|只问|仅想问|仅问|只关心")
_PARTS = re.compile(r"[，,。；;？！?!]|以及|并且|还是|(?<!以)及|与|和|、")

PERSONAL_CLAIM_STATUS_REPLY = "当前只能解释公开保险条款，无法查询您的个人理赔收件、审核或到账状态。请使用保险公司官方渠道核实。"
_PERSONAL_CLAIM_STATUS = re.compile(
    r"(?:我已(?:经)?选好产品和版本(?:了)?[，,。])?"
    r"(?:请问|想问(?:一下)?|麻烦(?:帮我)?查一下|帮我(?:查一下|查询))?"
    r"(?:我(?:本人|这次|这笔)?|本人)(?:的)?(?:个人)?(?:这次|这笔|这单|这份)?"
    r"(?:理赔(?:申请|案件|工单)?(?:材料|资料|进度|状态|款项|款)?|赔款)"
    r"(?:今天|现在|目前|已经|是否|有没有|是不是|到底|还|都|已|有|被)*"
    r"(?:收齐|收到|齐全|通过审核|通过审批|审核通过|审批通过|获批|通过|到账|打款|"
    r"到哪一步|进行到哪一步|处理到哪一步|处理完毕|结束|怎么样|如何)"
    r"(?:了)?(?:吗|没有|没)?"
)


def is_personal_claim_status_question(question):
    """Match a standalone request for unavailable individual claim state."""
    text = re.sub(r"[ \t\u3000]+", "", question.strip()).rstrip("？?。！!")
    return _PERSONAL_CLAIM_STATUS.fullmatch(text) is not None


def question_plan(question):
    """Share the same explicit focus and requested topics with prompt and guard.

    The full question still reaches the model. Only an explicit final focus
    marker limits the rule checklist, so background mentions do not force every
    retrieved chapter into an otherwise narrow answer. The planner never chooses
    a quote, fills an answer, or changes an answer/refusal decision.
    """
    focused = question
    markers = list(_FOCUS.finditer(question))
    if markers and question[markers[-1].end():].strip():
        focused = question[markers[-1].end():].strip()
    parts = [part.strip() for part in _PARTS.split(focused) if part.strip()]
    requested = {
        "scope": bool(_SCOPE_REQUEST.search(focused)),
        "conditions": bool(_INSTITUTION.search(focused)),
        "verification": bool(_VERIFICATION.search(focused)),
    }
    return {
        "kind": "bounded_question_plan_not_semantic_gold",
        "focusedQuestion": focused,
        "explicitQuestionFocusUsed": focused != question,
        "questionParts": parts,
        "requiredFacets": [name for name, needed in requested.items() if needed],
    }


def prompt_checklist(question):
    plan = question_plan(question)
    return {
        "focus": plan["focusedQuestion"],
        "partsToCheck": plan["questionParts"],
        "ruleTopicsToCheck": [
            {"topic": name, "meaning": FACET_LABELS[name]}
            for name in plan["requiredFacets"]
        ],
        "notice": "这是按当前问法生成的核对提示，不是答案；仍须从给定原文选直接依据。",
    }
