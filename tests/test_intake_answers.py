import unittest
from intake_answers import pending_answer

class TestPendingAnswers(unittest.TestCase):
    def test_gender(self):
        for text, expected in [('male','male'),('Male.','male'),('female','female'),('mard','male'),('non-binary','nonbinary')]:
            self.assertEqual(pending_answer('sex',text),expected)
    def test_skip(self):
        for field in ('age','sex','history','medications','duration','severity'):
            self.assertEqual(pending_answer(field,'skip'),'unknown')
        self.assertIsNone(pending_answer('symptoms','skip'))
    def test_age(self):
        self.assertEqual(pending_answer('age','56'),'56')
        self.assertEqual(pending_answer('age','25 years old.'),'25')
        self.assertIsNone(pending_answer('age','150'))
    def test_no_swallowing_symptoms(self):
        self.assertIsNone(pending_answer('sex','male with severe chest pain'))
        self.assertIsNone(pending_answer('history','no but I have diabetes'))
        self.assertIsNone(pending_answer('duration','male'))
    def test_other_short_answers(self):
        self.assertEqual(pending_answer('severity','moderate'),'moderate')
        self.assertEqual(pending_answer('medications','none'),'none')
