"""Pure projections for model messages; full tool receipts stay server-side.

The source-bound structure's internal identifiers are not selectable answer
units. Successful clause retrieval exposes exactly one eligible catalogue from
the existing renderer and the real server-bound question. Nothing changes unit
validation, source binding, full-output hashing, or durable execution state.
"""

from copy import deepcopy


def model_tool_view(name, output, *, question=None):
    """Project successful clause retrieval only; other tool/error shapes stay.

    Full answerInstructions can contain raw chapter headings before its filtered
    catalogue. Do not parse or forward that wrapper. Reuse the existing renderer
    on evidence and the real question, not a tool query or text instructions.
    Structured evidence without the real question fails closed. Generic legacy
    evidence can use the existing unscoped renderer without a question.
    """
    if name != "retrieve_insurance_clause" or "error" in output:
        return deepcopy(output)
    view = {key: output[key] for key in ("allowedSourceId", "productVersion") if key in output}
    from app.services.answer_contract import render_evidence_catalog

    entries = output.get("evidence", [])
    entries = [{"quote": entry} if isinstance(entry, str) else entry for entry in entries]
    structured = any(isinstance(entry, dict) and any(entry.get(key) is not None for key in
                                                      ("evidenceStructure", "structure")) for entry in entries)
    if structured and (not isinstance(question, str) or not question.strip()):
        instructions = ""
    else:
        try:
            instructions = render_evidence_catalog(entries, question=question)
        except (ValueError, TypeError, KeyError):
            instructions = ""
    view["answerInstructions"] = instructions
    return view


def model_candidate_validation(validation):
    """Keep verified displayed facts, excluding offsets and server audit IDs."""
    view = {key: deepcopy(validation[key]) for key in ("computedBy", "status") if key in validation}
    parsed = validation.get("parsedCandidate")
    if parsed is None:
        view["parsedCandidate"] = None
        return view
    candidate = {key: deepcopy(parsed[key]) for key in ("decision", "reason", "relation") if key in parsed}
    candidate["evidence"] = [{key: deepcopy(item[key]) for key in ("source", "quote") if key in item}
                             for item in parsed.get("evidence", [])]
    if "renderedUnits" in parsed:
        candidate["renderedUnits"] = [{key: deepcopy(item[key]) for key in ("source", "text") if key in item}
                                      for item in parsed["renderedUnits"]]
    view["parsedCandidate"] = candidate
    return view
