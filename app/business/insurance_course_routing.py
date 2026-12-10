"""New public free-consultation routing without course code or network calls."""


def route_free_consultation(question, previous_workflow='', previous_answer=''):
    if any(word in question for word in ('人工', '客服', '投诉')):
        return {'intent': 'human_handoff', 'answer': '本项目没有接入真人坐席。请通过保险公司官方渠道联系人工。', 'source': 'public-routing'}
    if any(word in question for word in ('理赔', '赔付', '报销', '材料')):
        return {'intent': 'claim', 'answer': '请先确认产品和条款版本，再说明需要解释的规则。本系统不能查询本人进度或裁定赔付。', 'source': 'public-routing'}
    return {'intent': 'chitchat', 'answer': '可以查询构造教学产品和条款。请先选择产品、版本，再提出问题。', 'source': 'public-routing'}
