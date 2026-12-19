"""Real LangGraph and in-memory checkpointer, scripted model responses.
These tests exercise routing/state, NOT real Groq understanding or clinical accuracy."""
import unittest
from unittest.mock import patch
from langgraph.checkpoint.memory import InMemorySaver
from langchain_core.messages import HumanMessage, AIMessage
from turn_policy import Facts, TurnPlan
from conversation import build_conversation


def plan(action='reply',lang='en',updates=None,pending='none',reply='Hello!',recall=None,risk='routine'):
    fields={key:None for key in Facts.model_fields};fields.update(updates or {})
    return TurnPlan(action=action,language=lang,updates=Facts(**fields),pending=pending,query='headache',risk=risk,correction=False,recall=recall or [],reply=reply)

class TestGraph(unittest.TestCase):
    def setUp(self): self.g=build_conversation(InMemorySaver())
    def send(self,text,thread='a'):
        return self.g.invoke({'messages':[HumanMessage(content=text)]},{'configurable':{'thread_id':thread},'recursion_limit':12})
    def test_multiturn_intake_memory_and_isolation(self):
        outputs=[plan('intake',updates={'symptoms':'headache'},pending='age',reply='Age?'),plan('intake',updates={'age':'33'},pending='sex',reply='Gender?'),plan('intake',updates={'sex':'unknown'},pending='severity',reply='How severe?'),plan('intake',updates={'severity':'mild'},pending='history',reply='Any history?'),plan('memory',recall=['age','symptoms']),plan('memory',recall=['age'])]
        with patch('conversation.structured_call',side_effect=outputs):
            self.send('I have a headache');self.send('33');self.send('skip');r=self.send('kam');self.assertEqual(r['facts']['severity'],'mild')
            r=self.send('What is my age and what symptoms did I tell you about?');self.assertIn('33',r['messages'][-1].content);self.assertIn('headache',r['messages'][-1].content)
            r=self.send('How old am I?',thread='b');self.assertNotIn('33',r['messages'][-1].content)
    def test_emergency_short_circuit_and_general_followup(self):
        with patch('conversation.structured_call') as call, patch('conversation.direct_answer',return_value='I am a medical assistant.'):
            r=self.send('I have severe chest pain and difficulty breathing.');self.assertTrue(r['safety_lock']);call.assert_not_called()
            r=self.send('Who are you?');self.assertIn('I am a medical assistant.',r['messages'][-1].content);self.assertTrue(r['safety_lock'])
    def test_language_request_uses_previous_context(self):
        with patch('conversation.direct_answer',return_value='Hernia aik condition hai.'):
            self.send('Harniya kia ha?')
        with patch('conversation.get_llm') as llm:
            llm.return_value.invoke.return_value=AIMessage(content='A hernia is a condition.')
            r=self.send('english ma bto');self.assertEqual(r['language'],'en');self.assertIn('A hernia',r['messages'][-1].content)
            self.assertIn('Hernia aik condition',str(llm.return_value.invoke.call_args))
    def test_planner_failure_preserves_context(self):
        with patch('conversation.structured_call',return_value=plan('intake',updates={'symptoms':'headache','age':'33'},pending='severity',reply='Severity?')):
            self.send('33-year-old with headache')
        with patch('conversation.structured_call',side_effect=RuntimeError('failed')),patch('conversation.direct_answer',side_effect=RuntimeError('offline')):
            r=self.send('kam');self.assertEqual(r['facts']['age'],'33');self.assertEqual(r['facts']['severity'],'mild');self.assertEqual(r['pending'],'sex')
    def test_board_selected_by_model_not_every_turn(self):
        report={'urgency':'soon','ranked_conditions':[],'case':{},'references':[]}
        with patch('conversation.structured_call',return_value=plan('assessment',updates={'symptoms':'headache','age':'28'})),patch('board.assess',return_value={'report':report}) as assess,patch('conversation.direct_answer',return_value='General background for this synthetic case.'):
            r=self.send('I am 28 and have headaches');assess.assert_called_once();self.assertIn('assessment',r['messages'][-1].additional_kwargs)

    def test_reply_complete_case_triggers_board_and_recall(self):
        from tests.test_state_repair import HEADACHE, FEVER
        report={'urgency':'soon','ranked_conditions':[],'case':{},'references':[]}
        with patch('conversation.structured_call',return_value=plan('reply')),patch('board.assess',return_value={'report':report}) as assess,patch('conversation.direct_answer',return_value='General background for fictional case.'):
            r=self.send(HEADACHE); self.assertEqual(r['facts']['age'],'28');self.assertEqual(r['facts']['severity'],'moderate');assess.assert_called_once()
            r=self.send('What is my age?');self.assertIn('28',r['messages'][-1].content)
            r=self.send(FEVER);self.assertEqual(r['facts']['age'],'28');self.assertIn('New chat',r['messages'][-1].content)

    def test_explicit_research_cannot_use_plain_reply(self):
        from turn_policy import GroundedAnswer, EvidenceReview
        q='Explain the relationship between vestibular migraine and persistent postural-perceptual dizziness using published medical research.'
        p=plan('reply',reply='Unsupported statistic: 40 percent.')
        p.query='vestibular migraine persistent postural perceptual dizziness'
        papers={'items':[{'pmid':'123','title':'Synthetic test paper','text':'Synthetic abstract about these topics.','provenance':'synthetic test'}],'warnings':[]}
        with patch('conversation.structured_call',side_effect=[GroundedAnswer(explanation='A cautious association is described.',pmids=['123']),EvidenceReview(supported=True)]),patch('agents.research.retrieve_shared',return_value=papers) as retrieve:
            r=self.send(q); retrieve.assert_called_once(); self.assertIn('PMID 123',r['messages'][-1].content);self.assertNotIn('40 percent',r['messages'][-1].content)

    def test_research_reviewer_receives_only_cited_sources(self):
        from turn_policy import GroundedAnswer, EvidenceReview
        p=plan('research');p.query='migraine sleep'
        papers={'items':[{'pmid':'123','title':'Synthetic A','text':'First passage'},{'pmid':'456','title':'Synthetic B','text':'Uncited passage'}],'warnings':[]}
        with patch('conversation.structured_call',side_effect=[GroundedAnswer(explanation='An association is described.',pmids=['123']),EvidenceReview(supported=True)]) as calls,patch('agents.research.retrieve_shared',return_value=papers):
            r=self.send('What does published research say about migraine and sleep?');self.assertIn('PMID 123',r['messages'][-1].content);self.assertNotIn('PMID 456',r['messages'][-1].content);self.assertNotIn('Uncited passage',str(calls.call_args))

    def test_explicit_research_planner_failure_does_not_invent_answer(self):
        with patch('conversation.structured_call',side_effect=RuntimeError('offline')),patch('conversation.direct_answer') as plain,patch('agents.research.retrieve_shared',return_value={'items':[],'warnings':[]}) as retrieve:
            r=self.send('Give published research about migraine.');plain.assert_not_called();retrieve.assert_called_once();self.assertIn('research',r['messages'][-1].content.lower())

    def test_greeting_during_api_failure(self):
        with patch('conversation.structured_call') as structured,patch('conversation.direct_answer') as direct:
            r=self.send('Hello, how are you?');self.assertIn('Hello',r['messages'][-1].content);structured.assert_not_called();direct.assert_not_called()

    def test_definition_only_one_model_call(self):
        with patch('conversation.structured_call') as structured,patch('conversation.get_llm') as llm:
            llm.return_value.invoke.return_value=AIMessage(content='TB is a bacterial infection.')
            r=self.send('What is TB?');self.assertIn('TB',r['messages'][-1].content);structured.assert_not_called();llm.return_value.invoke.assert_called_once()

    def test_rate_limit_status_is_honest(self):
        with patch('conversation.direct_answer',side_effect=RuntimeError('unavailable')),patch('conversation.cooldown_remaining',return_value=120):
            r=self.send('What is TB?');self.assertIn('120 seconds',r['messages'][-1].content);self.assertIn('rate-limited',r['messages'][-1].content)

    def test_full_literal_case_bypasses_planner(self):
        from tests.test_state_repair import HEADACHE
        report={'urgency':'soon','ranked_conditions':[],'case':{},'references':[], 'educational_reading':[{'pmid':'123'}]}
        with patch('conversation.structured_call') as planner, patch('board.assess',return_value={'report':report}) as board:
            r=self.send(HEADACHE)
            planner.assert_not_called(); board.assert_called_once()
            self.assertEqual(r['facts']['age'],'28')
