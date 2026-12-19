import unittest
from research_policy import research_requested, grounded_text, clean_reference, evidence_reading
from review_policy import candidate_pool, reviewed_findings
from rag.local_notes import related_notes


class EvidenceQualityTests(unittest.TestCase):
    def test_explicit_literature_requests(self):
        for q in ('Explain the relationship between vestibular migraine and persistent postural-perceptual dizziness using published medical research.','Give PubMed references','What do studies say about fatigue?','Is pr research kro'):
            self.assertTrue(research_requested(q))
        for q in ('What is my age?','Who are you?','Harniya kia ha?','English ma bto','What is PubMed?','What is research?'):
            self.assertFalse(research_requested(q))

    def test_no_model_generated_reference_markup(self):
        for text in ('Fake finding PMID 999', 'http://invalid.test', 'Result [12]', 'DOI: 10.1234/example'):
            self.assertFalse(grounded_text(text))
        self.assertTrue(grounded_text('The supplied excerpt describes an association, not a diagnosis.'))

    def test_reference_uses_metadata_and_not_generated_url(self):
        self.assertIsNone(clean_reference({'pmid':'123','title':' - * '}))
        self.assertIsNone(clean_reference({'pmid':'bad','title':'title'}))
        ref=clean_reference({'pmid':'123','title':'Example','url':'https://bad.example','provenance':'Europe PMC abstract'})
        self.assertEqual(ref['url'],'https://pubmed.ncbi.nlm.nih.gov/123/')
        self.assertEqual(ref['provenance'],'Europe PMC abstract')
        self.assertEqual(len(evidence_reading({'123':{'title':'Paper'},'bad':{'title':'Wrong'}})),1)

    def test_review_preserves_citation_and_attribution(self):
        evidence={'123':{'snippet':'Synthetic source A'},'456':{'snippet':'Synthetic source B'}}
        condition={'name':'Example','reasoning':'Possible association','likelihood':'low','evidence_pmids':['123']}
        report={'opinions':{'neurology':{'conditions':[condition]}},'ranked_conditions':[{'name':'Example','rationale':'Possible association','supported_by':['cardiology'],'evidence_pmids':['123']}, {'name':'Invented','rationale':'x','supported_by':['general'],'evidence_pmids':['456']}]}
        candidates=candidate_pool(report,evidence)
        self.assertEqual(len(candidates),1)
        self.assertEqual(candidates[0]['supported_by'],['neurology'])
        self.assertFalse(reviewed_findings(candidates,[{'index':99,'explanation':'A','pmids':['123']},{'index':0,'explanation':'A','pmids':['456']},{'index':0,'explanation':'PMID 999','pmids':['123']}]))
        result=reviewed_findings(candidates,[{'index':0,'explanation':'Cautious educational association.','pmids':['123']}])
        self.assertEqual(result[0]['evidence_pmids'],['123'])
        self.assertEqual(result[0]['supported_by'],['neurology'])

    def test_relevant_reading_palpitations(self):
        notes=related_notes({'symptoms_text':'occasional heart palpitations','symptoms':['palpitations']})
        self.assertTrue(notes)
        self.assertTrue(any('palpitations' in n['title'].lower() for n in notes))
        self.assertFalse(related_notes({'symptoms_text':'zorvex neurocardial syndrome'}))
