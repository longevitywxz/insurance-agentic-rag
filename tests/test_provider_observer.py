from app.services.providers import agent_request_usage, _agent_usage

def test_nested_observers_both_receive_attempt_and_scope_restores():
    outer, inner = [], []
    with agent_request_usage(outer.append):
        _agent_usage.get()('before')
        with agent_request_usage(inner.append):
            _agent_usage.get()('nested')
        _agent_usage.get()('after')
    assert outer == ['before', 'nested', 'after']
    assert inner == ['nested']
    assert _agent_usage.get() is None
