"""Replays the chats that looped, with every model call failing: intake must still advance."""
import unittest
from unittest import mock
from langgraph.checkpoint.memory import InMemorySaver
from langchain_core.messages import HumanMessage
import conversation as c


def boom(*a, **k):
    raise AssertionError('intake must not call the model')


class LocalIntake(unittest.TestCase):
    def chat(self, *messages):
        report = {'urgency': 'soon', 'ranked_conditions': [], 'case': {}, 'references': [], 'educational_reading': [{'pmid': '1'}]}
        with mock.patch.object(c, 'structured_call', boom), mock.patch.object(c, 'direct_answer', boom), \
                mock.patch('board.assess', return_value={'report': report}) as board:
            graph = c.build_conversation(InMemorySaver())
            out = [graph.invoke({'messages': [HumanMessage(content=m)]}, {'configurable': {'thread_id': 't'}}) for m in messages]
        return out, board

    def test_looping_chat_now_finishes(self):
        out, board = self.chat('mujhe pait mein cramps ho rahe hain', '22', 'male', 'kuch din or boaht ziada', 'nhi', 'nhi')
        facts = board.call_args[0][0]
        self.assertEqual(facts['symptoms'], 'abdominal cramps')
        self.assertEqual((facts['age'], facts['duration'], facts['severity']), ('22', 'kuch din', 'severe'))
        self.assertEqual((facts['history'], facts['medications']), ('none', 'none'))

    def test_one_message_case_goes_straight_to_board(self):
        _, board = self.chat('main 22 saal ka male hun, mujhe 2 din se pait mein shadeed cramps hain, dard 8/10 hai, bukhar ulti dast nahi, purani bimari nahi, koi dawai nahi')
        facts = board.call_args[0][0]
        self.assertEqual((facts['age'], facts['sex'], facts['duration'], facts['severity']), ('22', 'male', '2 din', 'severe'))
        self.assertNotIn('fever', facts['symptoms'])

    def test_location_and_history_are_asked_before_board(self):
        out, board = self.chat('yaar mujhe cramps ho rahe hain', 'pait ma')
        self.assertEqual(out[0]['pending'], 'location')
        self.assertEqual(out[1]['pending'], 'age')
        board.assert_not_called()
        out, board = self.chat('yaar mujhe cramps ho rahe hain', 'pait ma', 'main 22 saal ka male hun, aaj subah se, halka dard hai')
        self.assertEqual(out[-1]['pending'], 'history')
        board.assert_not_called()

    def test_bare_number_and_out_of_range_score(self):
        out, _ = self.chat('mujhe sar dard hai', '22', 'male', '2', 'din', '11')
        self.assertEqual(out[3]['pending'], 'duration_unit:2')
        self.assertEqual(out[4]['facts']['duration'], '2 din')
        self.assertEqual(out[5]['pending'], 'severity?')

    def test_never_repeats_forever(self):
        out, _ = self.chat('mujhe sar dard hai', 'xyz', 'xyz')
        self.assertEqual(out[-1]['pending'], 'sex')

    def test_chest_answer_raises_emergency(self):
        out, board = self.chat('mujhe dard ho raha hai', 'seena')
        self.assertEqual(out[-1]['safety_level'], 'emergency')
        board.assert_not_called()
