import unittest
from unittest.mock import Mock, patch
from types import SimpleNamespace
from turn_policy import complete_explicit_case
from tests.test_state_repair import HEADACHE, CARDIAC, FEVER
from rag.self_rag import supplement_stored, lexical_records
import llm

class ConsolidatedTests(unittest.TestCase):
    def test_full_cases_without_planner(self):
        for text in (HEADACHE, CARDIAC, FEVER, 'A fictional 29-year-old female has recurrent moderate throbbing headache with nausea and light sensitivity for 2 days. No other medical history. No medicines.'):
            with self.subTest(text=text):
                self.assertTrue(complete_explicit_case(text))
        self.assertEqual(complete_explicit_case('I am 28 and have a headache'), {})
        self.assertEqual(complete_explicit_case(HEADACHE + ' Or maybe another patient.'), {})
        self.assertEqual(complete_explicit_case(HEADACHE + ' What is it?'), {})
    def test_empty_mcp_result_recovers_labelled_corpus(self):
        result=supplement_stored({'items':[], 'warnings':[], 'attempts':[]},'vestibular migraine persistent postural-perceptual dizziness',3)
        self.assertEqual({x['pmid'] for x in result['items']},{'38307659','34264920'})
        self.assertTrue(all('curated' in x['provenance'] for x in result['items']))
        self.assertFalse(supplement_stored({'items':[]},'Zorvex neurocardial syndrome',3)['items'])
    def test_canonical_url(self):
        records=lexical_records('migraine',[{'pmid':'123','title':'Migraine','text':'Migraine','url':'https://example.invalid'}],'synthetic')
        self.assertEqual(records[0]['url'],'https://pubmed.ncbi.nlm.nih.gov/123/')
    def test_no_repeat_invalid_structured_response(self):
        fn=Mock(side_effect=ValueError('invalid structured response'))
        with patch('llm._blocked_until',0):
            with self.assertRaises(llm.LLMError): llm.call_with_retry(fn)
        self.assertEqual(fn.call_count,1)
    def test_measured_usage_summary(self):
        with llm.turn_budget():
            llm.record_usage(SimpleNamespace(usage_metadata={'input_tokens':90,'output_tokens':20,'total_tokens':110}))
            self.assertEqual(llm._turn_usage.get(),{'calls':1,'input':90,'output':20,'total':110})
        self.assertIsNone(llm._turn_usage.get())
