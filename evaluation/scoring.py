"""Small scoring helpers; lexical hints never stand in for business judgment."""


def literal_point_hints(points, result):
    raw = result.get('modelResult') or {}
    answer = raw.get('answer', '') if isinstance(raw, dict) else ''
    final = result.get('answer', '')
    return [{'point': point, 'literalInModelAnswer': point in answer,
             'literalInFinal': point in final} for point in points]


def initial_payload(case):
    import copy
    if 'initialPayload' in case:
        return copy.deepcopy(case['initialPayload'])
    return {'turns':[{'input':copy.deepcopy(case['previousInput'])}]} if 'previousInput' in case else {}
