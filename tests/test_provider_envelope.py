"""Regression for a real local-HTTP drill returning valid JSON with wrong root type."""
import io,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from app.core.config import Settings
from app.services import providers

class Response(io.BytesIO):status=200

class ProviderEnvelopeTests(unittest.TestCase):
    def test_non_object_json_is_explicit_error_without_retry(self):
        with tempfile.TemporaryDirectory() as directory:
            settings=Settings();settings.storage_dir=Path(directory);settings.api_key='test-placeholder';settings.model_proxy='';settings.max_attempts=2
            client=providers.ModelClient(settings)
            for value in [[],None,42,'text']:
                with self.subTest(value=value),patch.object(providers,'urlopen',return_value=Response(json.dumps(value).encode())) as transport,patch.object(providers.time,'sleep') as pause:
                    with self.assertRaises(providers.ProviderError):client._post('http://example.invalid/completions',{'model':'fixture'})
                    self.assertEqual(transport.call_count,1);pause.assert_not_called()
            rows=json.loads((Path(directory)/'provider-calls.json').read_text(encoding='utf-8'))
            self.assertEqual(len(rows),4);self.assertTrue(all(row['outcome']=='invalid_json' and row['httpStatus']==None for row in rows))
            self.assertTrue(all(row['usage'] is None for row in rows))
