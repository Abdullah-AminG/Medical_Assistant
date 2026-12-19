import unittest
from unittest.mock import Mock, patch
import llm
from rag.search_query import fallback_query, external_query
from rag.self_rag import lexical_support, search
from rag.retrieval import RetrievalResult

class RateLimit(Exception):
    status_code=429

class FreeTierTests(unittest.TestCase):
    def test_long_429_cooldown(self):
        fn=Mock(side_effect=RateLimit('try again in 25s'))
        with patch('llm._blocked_until',0),patch('llm.time.sleep') as sleep:
            with self.assertRaises(llm.LLMError): llm.call_with_retry(fn)
            with self.assertRaises(llm.LLMError): llm.call_with_retry(fn)
            self.assertEqual(fn.call_count,1); sleep.assert_not_called()
    def test_timeout_not_retried(self):
        fn=Mock(side_effect=TimeoutError())
        with self.assertRaises(llm.LLMError): llm.call_with_retry(fn)
        self.assertEqual(fn.call_count,1)
    def test_expired_budget(self):
        fn=Mock()
        with llm.turn_budget(-1):
            with self.assertRaises(llm.LLMError): llm.call_with_retry(fn)
        fn.assert_not_called()
    def test_fallback_query(self):
        self.assertEqual(fallback_query('Give published research about migraine. Copy message'),'migraine')
        self.assertEqual(fallback_query('I have symptoms and my name is John'),'')
    def test_joint_concepts(self):
        q='vestibular migraine persistent postural-perceptual dizziness'
        self.assertIn('AND',external_query(q))
        self.assertTrue(lexical_support(q,{'title':'Vestibular migraine and PPPD','text':'Synthetic test'}))
        self.assertFalse(lexical_support(q,{'title':'Migraine sleep','text':'Dizziness'}))
    def test_direct_abstract_retrieval(self):
        q='vestibular migraine persistent postural-perceptual dizziness'
        record={'pmid':'123','title':'Vestibular migraine and PPPD','abstract':'Synthetic test abstract.'}
        with patch('rag.self_rag.retrieve_evidence',return_value=RetrievalResult()), patch('rag.pubmed.search_papers',return_value=['123']) as es,patch('rag.pubmed.fetch_papers',return_value=[record]),patch('rag.europe_pmc.search_papers',return_value=[]):
            r=search(q);self.assertEqual(r['items'][0]['pmid'],'123');es.assert_called_once();self.assertIn('AND',es.call_args.args[0])
