import unittest
from unittest.mock import patch
from rag.self_rag import search, lexical_support
from rag.retrieval import RetrievalResult

TOPIC='vestibular migraine persistent postural-perceptual dizziness'

class FinalResearchRepairTests(unittest.TestCase):
    def test_old_or_unavailable_index_can_find_stored_notes(self):
        with patch('rag.self_rag.retrieve_evidence',side_effect=RuntimeError('index unavailable')):
            result=search(TOPIC,online=False)
        self.assertEqual({x['pmid'] for x in result['items']},{'38307659','34264920'})
        self.assertTrue(all('curated' in x['provenance'] for x in result['items']))
    def test_fake_condition_still_rejected(self):
        with patch('rag.self_rag.retrieve_evidence',return_value=RetrievalResult()):
            self.assertFalse(search('Zorvex neurocardial syndrome',online=False)['items'])
    def test_unicode_hyphen_joint_topic(self):
        self.assertTrue(lexical_support(TOPIC,{'title':'Vestibular migraine and persistent postural‑perceptual dizziness','text':'Synthetic test'}))
    def test_explicit_live_search_even_with_local_results(self):
        local={'pmid':'38307659','title':'Vestibular migraine and PPPD','text':'Curated note','provenance':'group-curated note','distance':0.1}
        local2={**local,'pmid':'34264920'}
        online={'pmid':'38307659','title':local['title'],'abstract':'Synthetic abstract for test only.'}
        with patch('rag.self_rag.retrieve_evidence',return_value=RetrievalResult(items=[local,local2])),patch('rag.pubmed.search_papers',return_value=['38307659']) as es,patch('rag.pubmed.fetch_papers',return_value=[online]),patch('rag.europe_pmc.search_papers',return_value=[]):
            result=search(TOPIC,prefer_live=True)
        es.assert_called_once()
        self.assertIn('PubMed abstract',result['items'][0]['provenance'])
        self.assertEqual(result['items'][0]['text'],online['abstract'])

class CompactCritiqueTests(unittest.TestCase):
    def test_critique_retracts_without_inventing_or_downgrading(self):
        from review_policy import apply_compact_critique
        from state import CompactCritique
        own={'conditions':[{'name':'A'},{'name':'B'}],'urgency':'urgent','confidence':0.5}
        resp=CompactCritique(agrees_with_group=False,critique='Retract A.',keep_indices=[1,99,-1],urgency='routine')
        result=apply_compact_critique(own,resp.keep_indices,resp.urgency)
        self.assertEqual(result['conditions'],[{'name':'B'}]);self.assertEqual(result['urgency'],'urgent')
        self.assertEqual(len(own['conditions']),2)
    def test_empty_retraction(self):
        from review_policy import apply_compact_critique
        self.assertEqual(apply_compact_critique({'conditions':[{'name':'A'}],'urgency':'soon'},[],'soon')['conditions'],[])
