import json
import unittest
from pathlib import Path

from safety.red_flags import CHECKLIST, detect_red_flags, overall_level

SAMPLES = json.loads((Path(__file__).parent.parent / "data" / "sample_cases.json").read_text())


def ids(text, checklist=()):
    return {f["id"] for f in detect_red_flags(text, checklist)}


class TestRedFlags(unittest.TestCase):
    def test_detects_emergencies(self):
        self.assertIn("chest_pain", ids("I have crushing chest pain"))
        self.assertIn("stroke_face_speech", ids("my speech is slurred speech since morning"))
        self.assertIn("thunderclap", ids("This is the worst headache of my life"))
        self.assertIn("self_harm", ids("I want to die"))
        self.assertIn("chest_pain", ids("seene mein dard hai"))

    def test_negation(self):
        self.assertEqual(ids("I have no chest pain"), set())
        self.assertEqual(ids("No fever and no trouble breathing"), set())
        self.assertIn("chest_pain", ids("no fever, chest pain since morning"))

    def test_no_relief_is_not_negation(self):
        self.assertIn("chest_pain", ids("there is no relief from the chest pain"))

    def test_history_not_scanned_but_checklist_is(self):
        self.assertEqual(ids("mild cough"), set())
        self.assertEqual(overall_level(detect_red_flags("mild cough", ["seizure"])), "emergency")

    def test_levels(self):
        self.assertEqual(overall_level([]), "routine")
        self.assertEqual(overall_level(detect_red_flags("stiff neck")), "urgent")

    def test_checklist_ids_exist(self):
        self.assertGreaterEqual(len(CHECKLIST), 8)

    def test_sample_cases(self):
        for s in SAMPLES:
            flagged = bool(detect_red_flags(s["symptoms"], s.get("checklist", [])))
            self.assertEqual(flagged, s["expect_flag"], s["id"])


if __name__ == "__main__":
    unittest.main()
