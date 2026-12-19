"""Regression: planner returning an empty reply must never produce the generic
'Could you clarify...' loop; the assistant asks the next missing intake question."""
import unittest
from unittest import mock
from langchain_core.messages import HumanMessage
import conversation as c
from turn_policy import TurnPlan, Facts, literal_case_facts
from intake_answers import pending_answer


def _plan(symptoms='stomach cramps'):
    return TurnPlan(action='intake', language='en',
                    updates=Facts(symptoms=symptoms, age=None, sex=None, duration=None, severity=None, history=None, medications=None),
                    pending='none', query='', risk='routine', correction=False, recall=[], reply='')


class EmptyPlannerReply(unittest.TestCase):
    def run_turn(self, text, state=None):
        with mock.patch.object(c, 'structured_call', lambda *a, **k: _plan()):
            return c.plan_turn({'messages': [HumanMessage(content=text)], **(state or {})})

    def test_symptom_only_asks_age(self):
        out = self.run_turn("i;m feeling cramps in my stomach")
        self.assertNotIn('clarify', out['messages'][0].content.lower())
        self.assertEqual(out['pending'], 'age')

    def test_full_sentence_with_trailing_quote_asks_history(self):
        out = self.run_turn('I am a 22 year old male with mild stomach cramps since this morning, no fever"')
        self.assertEqual(out['facts'].get('duration'), 'this morning')
        self.assertEqual(out['pending'], 'history')

    def test_duration_phrases(self):
        for phrase in ('since this morning', 'this morning', 'aaj subah se', 'since today'):
            self.assertIsNotNone(pending_answer('duration', phrase), phrase)

    def test_literal_duration(self):
        f = literal_case_facts('I am a 30 year old female with a headache since this morning')
        self.assertEqual(f.get('duration'), 'this morning')


if __name__ == '__main__':
    unittest.main()


class PlannerDownIntake(unittest.TestCase):
    """If the model planner fails, symptom reports must still advance (no dead end)."""
    def test_roman_urdu_symptom_advances_without_any_model(self):
        def boom(*a, **k): raise RuntimeError('down')
        with mock.patch.object(c, 'structured_call', boom), mock.patch.object(c, 'direct_answer', boom):
            out = c.plan_turn({'messages': [HumanMessage(content='yaar mujhe cramps ho rahe hain')]})
        self.assertEqual(out['pending'], 'location')   # cramps with no body part: ask where first
        self.assertIn('cramps', out['facts']['symptoms'])
        self.assertIn('hisse', out['messages'][0].content)
