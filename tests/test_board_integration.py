"""Scripted full board integration; real graph, no external API. Requires project dependencies."""
import unittest
from unittest.mock import patch
from state import SpecialistOpinion, CompactCritique, SupervisorSummary, SPECIALTIES
from rag.reflection import Review, Finding
from turn_policy import complete_explicit_case
from tests.test_state_repair import HEADACHE
from board import assess, board_graph


class BoardIntegrationTests(unittest.TestCase):
    def test_independent_specialists_critique_snapshot_and_review(self):
        case=complete_explicit_case(HEADACHE)
        evidence={'pmid':'123','title':'Synthetic evidence for test only','text':'Synthetic description of headache and nausea.', 'distance':0.1}
        def opinion(schema, messages):
            return SpecialistOpinion(conditions=[{'name':'Synthetic hypothesis','likelihood':'low','reasoning':'Test symptom association','evidence_pmids':['123']}],urgency='soon',confidence=0.5,uncertainty='Synthetic test')
        calls=[]
        def critique(schema,messages):
            calls.append(messages[-1].content)
            return CompactCritique(agrees_with_group=False,critique='Synthetic critique.',keep_indices=[] if len(calls)==1 else [0],urgency='routine')
        summary=SupervisorSummary(ranked_conditions=[],agreement='Test',disagreement='Test',uncertainty='Test',urgency='soon',urgency_rationale='Test',next_steps=['Discuss symptoms with a clinician.'])
        review=Review(findings=[Finding(index=0,explanation='Test association, not a diagnosis.',pmids=['123'])])
        board_graph.cache_clear()
        try:
            with patch('agents.research.retrieve_shared',return_value={'items':[evidence],'warnings':[]}),patch('board.related_notes',return_value=[]),patch('board.structured_call',side_effect=opinion) as specialists,patch('agents.debate.structured_call',side_effect=critique),patch('agents.supervisor.structured_call',return_value=summary),patch('rag.reflection.structured_call',return_value=review):
                r=assess(case,case['symptoms'],'en')['report']
            self.assertEqual(specialists.call_count,3)
            self.assertEqual(set(r['agent_runs']),set(SPECIALTIES))
            self.assertEqual(len(calls),3)
            self.assertIn('Synthetic hypothesis',calls[1])
            self.assertIn('Synthetic hypothesis',calls[2])
            self.assertEqual(r['critique_count'],3)
            self.assertFalse(r['consensus'])
            self.assertTrue(r['board_complete'])
            self.assertEqual(r['review_status'],'completed')
            self.assertTrue(r['ranked_conditions'])
        finally:
            board_graph.cache_clear()
