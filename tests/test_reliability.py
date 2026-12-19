import unittest
from unittest.mock import patch
from llm import call_with_retry, LLMError
from rag.self_rag import lexical_support, query_terms

class RateLimit(Exception):
    status_code = 429

class ReliabilityTests(unittest.TestCase):
    def test_retry_transient(self):
        with patch('llm.time.sleep'), patch('llm.logging.warning'):
            from unittest.mock import Mock
            fn = Mock(side_effect=[RateLimit('try again in 2s'), 'ok'])
            self.assertEqual(call_with_retry(fn), 'ok')
            self.assertEqual(fn.call_count, 2)
    def test_unrelated_paper_rejected(self):
        q='vestibular migraine persistent postural-perceptual dizziness'
        self.assertFalse(lexical_support(q, {'title':'Vestibular migraine and sleep', 'text':'Sleep restriction'}))
        self.assertTrue(lexical_support(q, {'title':q, 'text':'Synthetic matching topic'}))
    def test_hyphenated_terms(self):
        self.assertIn('perceptual',query_terms('postural-perceptual dizziness'))
