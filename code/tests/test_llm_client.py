import os
import json
import tempfile
from pathlib import Path
import openai
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch
from llm_client import complete


class ModelSchemaTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.events = Path(self.tmp.name)/'api_usage.jsonl'
        patcher = patch.dict(os.environ, {'SHARPE_USAGE_FILE':str(self.events), 'SHARPE_API_MAX_ATTEMPTS':'2'})
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_connection_failure_is_bounded_and_usage_unknown(self):
        client=Mock()
        client.with_options.return_value=client
        client.responses.create.side_effect=openai.APIConnectionError(request=Mock())
        with patch('llm_client.time.sleep'), self.assertRaises(openai.APIConnectionError):
            complete(client,'gpt-6-luna',[])
        self.assertEqual(client.responses.create.call_count,2)
        rows=[json.loads(line) for line in self.events.read_text().splitlines()]
        self.assertEqual([r['attempt'] for r in rows],[1,2])
        self.assertTrue(all(r['usage'] is None for r in rows))
        self.assertFalse(rows[-1]['retrying'])

    def test_parameter_error_is_not_retried(self):
        client=Mock()
        client.with_options.return_value=client
        response=Mock(status_code=400,headers={})
        client.responses.create.side_effect=openai.BadRequestError('invalid parameter',response=response,body=None)
        with self.assertRaises(openai.BadRequestError):
            complete(client,'gpt-6-luna',[])
        self.assertEqual(client.responses.create.call_count,1)
        row=json.loads(self.events.read_text())
        self.assertEqual(row['status_code'],400)
        self.assertFalse(row['retrying'])

    def test_raw_usage_preserves_cache_and_reasoning_without_double_counting(self):
        client=Mock()
        client.with_options.return_value=client
        usage={'input_tokens':100,'output_tokens':20,'total_tokens':120,
               'input_tokens_details':{'cached_tokens':40,'cache_write_tokens':10},
               'output_tokens_details':{'reasoning_tokens':15}}
        client.responses.create.return_value=NS(status='completed',output_text='ok',model='gpt-6-luna',
                                                usage=NS(model_dump=lambda:usage))
        complete(client,'gpt-6-luna',[])
        row=json.loads(self.events.read_text())
        self.assertEqual(row['usage'],usage)
        self.assertEqual(row['total_tokens'],120)
        self.assertEqual(row['reasoning_tokens'],15)
        self.assertEqual(row['cached_input_tokens'],40)


    def test_reasoning_uses_responses_without_legacy_sampling(self):
        client = Mock()
        client.with_options.return_value = client
        client.responses.create.return_value = NS(status='completed', output_text='ok')
        with patch.dict(os.environ, {'SHARPE_REASONING_EFFORT':'low'}):
            result = complete(client, 'gpt-6-luna', [{'role':'user','content':'hello'}])
        self.assertEqual(result.text, 'ok')
        kwargs = client.responses.create.call_args.kwargs
        self.assertNotIn('temperature', kwargs)
        self.assertNotIn('max_tokens', kwargs)
        self.assertEqual(kwargs['reasoning'], {'effort':'low'})
        client.chat.completions.create.assert_not_called()

    def test_legacy_route_preserves_chat_contract(self):
        client = Mock()
        client.with_options.return_value = client
        client.chat.completions.create.return_value = NS(choices=[NS(finish_reason='stop',message=NS(content='ok'))])
        self.assertEqual(complete(client,'gpt-4o',[]).text,'ok')
        self.assertIn('temperature',client.chat.completions.create.call_args.kwargs)
        client.responses.create.assert_not_called()

    def test_truncated_code_is_never_accepted_as_complete(self):
        client = Mock()
        client.with_options.return_value = client
        client.responses.create.return_value = NS(status='incomplete',output_text='void truncated(')
        with self.assertRaisesRegex(RuntimeError,'did not complete'):
            complete(client,'gpt-6-luna',[])


if __name__ == '__main__':
    unittest.main()
