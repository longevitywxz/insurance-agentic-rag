import test_business

def test_trace_requires_owner_and_does_not_export_question():
    case = test_business.BusinessTests()
    try:
        case.setUp()
        thread = case.client.post('/api/insurance/threads', headers=case.header, json={}).json()
        path = '/api/insurance/threads/' + thread['id'] + '/trace'
        response = case.client.get(path, headers=case.header)
        assert response.status_code == 200, response.text
        assert response.json()['threadId'] == thread['id']
        assert 'payload_json' not in response.json()
        assert case.client.get(path).status_code == 401
        assert case.client.get('/api/insurance/threads/missing/trace', headers=case.header).status_code == 404
    finally:
        case.doCleanups()
