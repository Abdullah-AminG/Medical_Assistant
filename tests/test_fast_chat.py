import unittest
from fast_chat import greeting, general_question
from llm import cooldown_remaining
from unittest.mock import patch

class FastChatTests(unittest.TestCase):
    def test_greeting_exact_only(self):
        self.assertIsNotNone(greeting('Hello, how are you?', 'en'))
        self.assertIsNotNone(greeting('hlo hwo are you', 'en'))
        self.assertIsNone(greeting('Hello I have chest pain', 'en'))
        self.assertIsNone(greeting('hello, I need research', 'en'))
    def test_plain_definitions(self):
        self.assertTrue(general_question('What is TB?'))
        self.assertTrue(general_question('Harniya kia ha?'))
    def test_personal_and_advice_not_bypassed(self):
        for message in ['What is causing my headache?', 'What is the dose?', 'I have chest pain', 'What should I take?', 'What is my age?']:
            self.assertFalse(general_question(message),message)
    def test_cooldown_remaining(self):
        with patch('llm._blocked_until',120.4),patch('llm.time.monotonic',return_value=100):
            self.assertEqual(cooldown_remaining(),21)
