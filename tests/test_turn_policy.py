"""No-network invariants for the new conversational engine."""
import unittest
from turn_policy import TurnPlan, Facts, merge_facts, conflict, recall_text, normalize, safe_evidence_items, valid_citations, reference_text
from dialogue import is_informational_question
from pydantic import ValidationError

class TestPolicy(unittest.TestCase):
    def test_flexible_state_merge(self):
        old={'age':'33','symptoms':'headache','history':'none'}
        updated=merge_facts(old,{'severity':'mild','history':None},'severity','kam')
        self.assertEqual(updated,{'age':'33','symptoms':'headache','history':'none','severity':'mild'})
        self.assertEqual(old,{'age':'33','symptoms':'headache','history':'none'})
    def test_short_answers(self):
        for field,text,value in [('sex','male','male'),('sex','skip','unknown'),('severity','halk','mild'),('severity','halki\\','mild'),('age','6 months','6 months'),('history','no','none'),('medications','nhi','none')]:
            with self.subTest(field=field,text=text):
                self.assertEqual(merge_facts({}, {}, field,text).get(field),value)
    def test_ambiguous_is_not_guessed(self):
        self.assertEqual(merge_facts({}, {},'severity','bs thk'),{})
        self.assertIsNone(normalize('age','180'))
        self.assertIsNone(normalize('history','not stated'))
    def test_normalized_age_no_conflict(self):
        self.assertFalse(conflict({'age':'40'},merge_facts({'age':'40'},{'age':'40 years'})))
        self.assertTrue(conflict({'age':'40'},{'age':'24'}))
        self.assertFalse(conflict({'age':'unknown'},{'age':'24'}))
    def test_recall_has_no_medical_evidence_requirement(self):
        text=recall_text({'age':'28','symptoms':'headache and nausea'},['age','symptoms'],'en')
        self.assertIn('28',text);self.assertIn('headache and nausea',text);self.assertNotIn('Gender',text)
    def test_invalid_citations(self):
        papers=safe_evidence_items([{'pmid':'1234','title':'Example','text':'Text'}, {'pmid':'bad','title':'Invalid','text':'x'}])
        self.assertTrue(valid_citations(papers,['1234']));self.assertFalse(valid_citations(papers,['999']))
        self.assertFalse(valid_citations(papers,[]));self.assertNotIn('999',reference_text(papers,['1234','999']))
    def test_educational_vs_symptom(self):
        self.assertTrue(is_informational_question('What is chest pain?'))
        self.assertFalse(is_informational_question('What is happening? I have severe chest pain.'))
    def test_schema_rejects_unknown_action(self):
        with self.assertRaises(ValidationError):
            TurnPlan(action='run_anything',language='en',updates=Facts(**{k:None for k in Facts.model_fields}),pending='none',query='',risk='routine',correction=False,recall=[],reply='hello')
    def test_private_fact_not_saved(self):
        self.assertIsNone(normalize('history','contact person@example.com'))
