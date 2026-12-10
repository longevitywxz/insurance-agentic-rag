"""Real adapters under a local transport: autonomous choice and billing bounds."""
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from urllib.error import HTTPError

from app.services.providers import ModelClient, ProviderError, bounded_agent_requests


class AgentProviderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.settings = SimpleNamespace(api_key='fake-test-key', max_attempts=3, timeout=60,
            model_proxy='', storage_dir=Path(self.tmp.name), mode='live',
            base_url='https://example.invalid/v1', llm_model='qwen-plus',
            rerank_model='gte-rerank-v2', rerank_url='https://example.invalid/rerank')

    def test_tool_choice_and_wire_response_are_real_protocol(self):
        message = {'role': 'assistant', 'content': None, 'tool_calls': [
            {'id': 'call-1', 'type': 'function', 'function': {'name': 'query_candidate_products',
                                                          'arguments': '{"category":"medical"}'}}]}
        class Response(io.BytesIO):
            status = 200
        body = json.dumps({'choices': [{'message': message}]}).encode()
        with patch('app.services.providers.urlopen', return_value=Response(body)) as network:
            actual = ModelClient(self.settings).chat_tools([{'role': 'user', 'content': '有哪些产品'}], tools=[])
        payload = json.loads(network.call_args.args[0].data)
        self.assertEqual(payload['tool_choice'], 'auto')
        self.assertEqual(actual, message)
        self.assertEqual(network.call_args.kwargs['timeout'], 20)

    def test_agent_retrieval_failure_never_sleeps_or_retries(self):
        failure = HTTPError('https://example.invalid', 429, 'controlled', {}, None)
        with patch('app.services.providers.urlopen', side_effect=failure) as network, \
                patch('app.services.providers.time.sleep') as sleep:
            with bounded_agent_requests(), self.assertRaises(ProviderError):
                ModelClient(self.settings).rerank('材料', ['原文'])
        self.assertEqual(network.call_count, 1)
        self.assertEqual(network.call_args.kwargs['timeout'], 20)
        sleep.assert_not_called()

    def test_reviewer_requires_one_tool_without_changing_model_or_retry_budget(self):
        message = {'role': 'assistant', 'content': None, 'tool_calls': [
            {'id': 'review-1', 'type': 'function', 'function': {
                'name': 'finish_clause_review',
                'arguments': '{"verdict":"HANDOFF","reason":"证据不足","issues":[],"questions":[]}'}}]}

        class Response(io.BytesIO):
            status = 200

        body = json.dumps({'choices': [{'message': message}]}).encode()
        tools = [{'type': 'function', 'function': {'name': 'finish_clause_review'}}]
        with patch('app.services.providers.urlopen', return_value=Response(body)) as network:
            actual = ModelClient(self.settings).chat_tools(
                [{'role': 'user', 'content': '独立核验'}], tools=tools, tool_choice='required')
        payload = json.loads(network.call_args.args[0].data)
        self.assertEqual(payload['tool_choice'], 'required')
        self.assertFalse(payload['parallel_tool_calls'])
        self.assertEqual((payload['model'], payload['temperature'], payload['max_tokens']),
                         ('qwen-plus', 0, 1000))
        self.assertFalse(payload['enable_thinking'])
        self.assertEqual(actual, message)
        self.assertEqual(network.call_count, 1)
        self.assertEqual(network.call_args.kwargs['timeout'], 20)

    def test_agent_context_is_restored_after_error(self):
        failure = HTTPError('https://example.invalid', 503, 'controlled', {}, None)
        with patch('app.services.providers.urlopen', side_effect=failure) as network, \
                patch('app.services.providers.time.sleep'):
            with bounded_agent_requests(), self.assertRaises(ProviderError):
                ModelClient(self.settings).rerank('材料', ['原文'])
            with self.assertRaises(ProviderError):
                ModelClient(self.settings).rerank('材料', ['原文'])
        self.assertEqual(network.call_count, 4)
        self.assertEqual(network.call_args.kwargs['timeout'], 60)
