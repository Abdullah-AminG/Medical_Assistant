import unittest
from language import detect_language, tr, QUESTIONS
from safety.red_flags import detect_red_flags, overall_level

class LanguageTests(unittest.TestCase):
    def test_roman(self):
        self.assertEqual(detect_language('mujay sar ma dard ho rha ha'),'roman')
    def test_urdu(self):
        self.assertEqual(detect_language('مجھے بخار ہے'),'ur')
    def test_short_answer(self):
        for value in ('25','male','no','2 days'):
            self.assertEqual(detect_language(value,'roman'),'roman')
    def test_switch(self):
        self.assertEqual(detect_language('reply in English','roman'),'en')
    def test_gender(self):
        self.assertIn('gender',QUESTIONS['en'][2])
        self.assertIn('gender',QUESTIONS['roman'][2])
    def test_emergencies(self):
        for text in ('seenay mai dard','sans nahi aa rahi','saans lenay mein mushkil','سینے میں درد','سانس لینے میں مشکل','achanak bohat tez sar dard'):
            with self.subTest(text=text): self.assertEqual(overall_level(detect_red_flags(text)),'emergency')
    def test_routine(self):
        self.assertEqual(overall_level(detect_red_flags('mujhe halka bukhar hai')),'routine')
    def test_localized_warning(self):
        self.assertIn('Foran',tr('roman','emergency'))
