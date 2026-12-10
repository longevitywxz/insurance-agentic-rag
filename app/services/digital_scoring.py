"""Independent literal evidence checks, not an LLM judge or policy selection oracle."""
import re
def check_answer(answer,window,policy_id,references,trace):
    cited=[int(n) for n in re.findall(r'\[(\d+)\]',answer)]
    mapping={e['documentId']:e.get('contractPolicyId') for e in trace.get('evidenceDocuments',[])}
    bound=bool(cited) and all(1<=n<=len(references) and mapping.get(int(references[n-1]['docId']))==policy_id for n in cited)
    compact=re.sub(r'\s+','',answer)
    return {'explicitWindowUnit':bool(re.search(r'(?<![\d-])'+str(window)+r'\s*(?:个自然日|自然日|日|天)',answer)),
        'receiptPhotos':all(x in compact for x in ['凭证','照片']), 'humanReview':'人工审核' in compact,
        'quantityDeductions':all(x in compact for x in ['已退','处理中','数量']),
        'paidAmountNotListPrice':all(x in compact for x in ['单位实付','分','数量']),
        'citedContractBinding':bound}
