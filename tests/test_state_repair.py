import unittest
from turn_policy import update_patient, ready_for_board, conflict, recall_fields, recall_text
from language import response_language, requested_language
from safety.red_flags import overall_level, detect_red_flags

HEADACHE='I am a 28-year-old male. I have moderate headaches with nausea and sensitivity to light for two days. The pain started gradually. I have no previous medical conditions and take no medicines.'
CARDIAC='I am a 45-year-old male experiencing occasional heart palpitations for two weeks. Symptoms are mild. I have no chest pain, fainting or difficulty breathing. I have no known medical conditions and take no medicines.'
FEVER='I am a 24-year-old female with a mild fever, cough and sore throat for two days. I have no difficulty breathing, no previous medical conditions and take no medicines.'

class RepairTests(unittest.TestCase):
    def test_reply_updates_state(self):
        old={'symptoms':'headache','severity':'mild'}
        f=update_patient(old,{'symptoms':'headache, nausea, light sensitivity'},'severity',HEADACHE,'reply')
        self.assertEqual(f['age'],'28');self.assertEqual(f['severity'],'moderate');self.assertEqual(f['sex'],'male');self.assertTrue(ready_for_board(f));self.assertEqual(old['severity'],'mild')
    def test_explicit_case_when_model_omits_fields(self):
        f=update_patient({}, {}, '', HEADACHE,'reply')
        self.assertTrue(ready_for_board(f)); self.assertEqual(f['medications'],'none')
    def test_cardiac_case(self):
        f=update_patient({}, {}, '', CARDIAC,'reply')
        self.assertTrue(ready_for_board(f));self.assertEqual(f['age'],'45');self.assertIn('palpitations',f['symptoms']);self.assertEqual(overall_level(detect_red_flags(CARDIAC)),'routine')
    def test_conflicting_case(self):
        f=update_patient({}, {}, '', HEADACHE,'reply')
        g=update_patient(f,{'symptoms':'fever, cough, sore throat'},'',FEVER,'reply')
        self.assertTrue(conflict(f,g));self.assertEqual(f['age'],'28')
    def test_no_research_mutation(self):
        self.assertEqual(update_patient({'age':'28'},{'age':'45'},'', 'research on headache','research'),{'age':'28'})
    def test_ordinary_definition_not_case(self):
        self.assertEqual(update_patient({}, {'symptoms':'hernia'},'', 'What is hernia?','reply'),{})
    def test_age_specific_recall(self):
        self.assertEqual(recall_fields('What is my age?'),['age']);self.assertEqual(recall_fields('What is my age and what symptoms did I tell you about?'),['age','symptoms'])
        self.assertEqual(recall_text({'age':'28','symptoms':'headache'},recall_fields('What is my age?'),'en'),'**Age:** 28')
    def test_language_script_and_preference(self):
        self.assertEqual(response_language('Mujay kal sa sar ma dard ho rha ha','ur','en'),'roman')
        self.assertEqual(response_language('I have a headache and nausea','ur','roman'),'en')
        self.assertEqual(requested_language('english use karo'),'en')
        self.assertEqual(requested_language('roman eglish ma bta'),'roman')
    def test_positive_emergency_not_lost(self):
        self.assertEqual(overall_level(detect_red_flags('No fever, chest pain and difficulty breathing started suddenly')),'emergency')
        self.assertEqual(overall_level(detect_red_flags('I have no chest pain, fainting or difficulty breathing but severe chest pain now')),'emergency')
    def test_pending_short_answers(self):
        self.assertEqual(update_patient({'age':'33'},{},'severity','kam','reply')['severity'],'mild')
        self.assertEqual(update_patient({'age':'33'},{},'severity','???','reply'),{'age':'33'})
    def test_complete_fever_case(self):
        f=update_patient({}, {}, '', FEVER,'reply')
        self.assertTrue(ready_for_board(f));self.assertEqual(f['age'],'24');self.assertIn('fever',f['symptoms'])
    def test_exact_topic_fallback(self):
        from rag.self_rag import lexical_records
        # Synthetic evidence records for retrieval unit test; not actual papers.
        item={'pmid':'123','title':'Vestibular migraine and persistent postural-perceptual dizziness','text':'Both topics discussed in this synthetic passage.'}
        self.assertEqual(len(lexical_records('vestibular migraine persistent postural-perceptual dizziness',[item],'test')),1)
        self.assertFalse(lexical_records('Zorvex neurocardial syndrome',[item],'test'))
