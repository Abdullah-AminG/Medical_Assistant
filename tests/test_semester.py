"""No-network, dependency-light checks for the semester additions."""
import json
import unittest
from pathlib import Path
from activity import capture, emit
from language import requested_language, detect_language
from privacy import find_identifiers, scrub_query
from intake_answers import pending_answer

ROOT=Path(__file__).resolve().parents[1]
class TestSemester(unittest.TestCase):
    def test_real_activity_channel_is_scoped(self):
        a=[];b=[]
        with capture(a.append):
            emit('a')
            with capture(b.append): emit('b')
            emit('c')
        emit('not recorded')
        self.assertEqual(a,['a','c']); self.assertEqual(b,['b'])
    def test_language_variants(self):
        for text in ('english ma bto','English please','english m btao','English mein samjhao'):
            self.assertEqual(requested_language(text),'en')
        self.assertEqual(detect_language('What is hernia?', 'roman'),'en')
        self.assertIsNone(requested_language('English ma btao I have chest pain'))
    def test_gender_and_age(self):
        self.assertEqual(pending_answer('sex','male'),'male')
        self.assertEqual(pending_answer('sex','skip'),'unknown')
        self.assertEqual(pending_answer('age','56'),'56')
    def test_privacy(self):
        self.assertIn('email',find_identifiers('student@example.com'))
        self.assertNotIn('example.com',scrub_query('migraine student@example.com'))
    def test_dataset(self):
        cases=json.loads((ROOT/'data/semester_eval.json').read_text())
        self.assertEqual(len(cases),10)
        self.assertEqual(len({c['id'] for c in cases}),10)
        self.assertTrue(all(c['messages'] and c['criterion'] for c in cases))
    def test_notes(self):
        notes=json.loads((ROOT/'data/curated_notes.json').read_text())
        self.assertEqual(len({p['pmid'] for p in notes}),len(notes))
        for p in notes:
            self.assertTrue(p['pmid'].isdigit())
            self.assertEqual(p['url'],f"https://pubmed.ncbi.nlm.nih.gov/{p['pmid']}/")
            self.assertIn('paraphrase',p['abstract'])
