"""Conservative, deterministic requested-value checks, not a semantic truth oracle."""
import re
from app.services.providers import REFUSAL

NUMBER = r'(?:\d+(?:\.\d+)?|[零一二三四五六七八九十百千万两]+)'
def requested_dimension_gap(question,evidence):
    # Inspect only selected rule units, never unrelated numbers elsewhere in context.
    if re.search(r'(?:几|多少)(?:个)?(?:工作日|自然日|天|日)',question):
        if not re.search(NUMBER+r'\s*(?:个)?(?:工作日|自然日|天|日)',evidence):return 'duration_days_missing'
    if '多久' in question or '多长时间' in question:
        if not re.search(NUMBER+r'\s*(?:个)?(?:工作日|自然日|天|日|小时|分钟|秒|周|月|年)',evidence):return 'duration_missing'
    if '几点' in question:
        if not re.search(NUMBER+r'\s*(?:点|时)|\d{1,2}:\d{2}',evidence):return 'clock_time_missing'
    if re.search(r'多少钱|多少元|金额是多少',question):
        if not re.search(NUMBER+r'\s*(?:元|人民币|美元)',evidence):return 'amount_missing'
    return None

def enforce_dimensions(question,result):
    if not result['accepted']:return result
    contract=result.get('contract') or {}
    evidence='\n'.join(item['text'] for item in contract.get('renderedUnits',[]))
    gap=requested_dimension_gap(question,evidence)
    if gap:return {**result,'answer':REFUSAL,'accepted':False,'answerStatus':'evidence_insufficient','validationError':gap}
    return result
