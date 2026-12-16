import io
import json
import unittest
from unittest.mock import patch
from urllib.error import HTTPError, URLError

from generation import GenerationError, answer

HITS = [{'source': 'demo.txt', 'page': 1, 'text': 'Demo'}]


class GenerationTests(unittest.TestCase):
    def test_statuses_do_not_leak_key_or_server_message(self):
        for status in (400, 401, 403, 404, 429, 503):
            with self.subTest(status=status):
                error = HTTPError('https://example.com', status, 'error', {},
                    io.BytesIO(json.dumps({'error': {'message': 'SECRET_KEY'}}).encode()))
                with patch('generation.urllib.request.urlopen', side_effect=error):
                    with self.assertRaises(GenerationError) as caught:
                        answer('test', HITS, 'SECRET_KEY')
                    self.assertIn(str(status), str(caught.exception))
                    self.assertNotIn('SECRET_KEY', str(caught.exception))

    def test_decommissioned_model(self):
        error = HTTPError('https://example.com', 400, 'error', {},
            io.BytesIO(b'{"error":{"code":"model_decommissioned"}}'))
        with patch('generation.urllib.request.urlopen', side_effect=error):
            with self.assertRaisesRegex(GenerationError, 'model'):
                answer('test', HITS, 'test-key')

    def test_network_error(self):
        with patch('generation.urllib.request.urlopen', side_effect=URLError('private network info')):
            with self.assertRaises(GenerationError) as caught:
                answer('test', HITS, 'test-key')
            self.assertNotIn('private network info', str(caught.exception))

    def test_success_and_key_whitespace(self):
        response = io.BytesIO(b'{"choices":[{"message":{"content":"OK"}}]}')
        with patch('generation.urllib.request.urlopen', return_value=response) as mocked:
            self.assertEqual(answer('test', HITS, ' test-key ', 'test-model'), 'OK')
            request = mocked.call_args.args[0]
            self.assertEqual(request.get_header('Authorization'), 'Bearer test-key')
            self.assertEqual(json.loads(request.data)['model'], 'test-model')


if __name__ == '__main__':
    unittest.main()
