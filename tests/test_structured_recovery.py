"""Schema-wrapper answers ({"description":..,"properties":{..real fields..}}) are unwrapped locally."""
import json, unittest
from types import SimpleNamespace
from llm import recover_structured
from state import SpecialistOpinion, CompactCritique


def raw(obj, fence=False):
    text = json.dumps(obj)
    return SimpleNamespace(content=('```json\n' + text + '\n```') if fence else text)


class Recovery(unittest.TestCase):
    real = {"conditions": [], "urgency": "routine", "confidence": 0.9, "uncertainty": "Mild, isolated."}

    def test_wrapped_in_properties(self):
        out = recover_structured(SpecialistOpinion, raw({"description": "x", "properties": self.real}))
        self.assertEqual(out.urgency, "routine")

    def test_plain_object_still_works(self):
        self.assertEqual(recover_structured(SpecialistOpinion, raw(self.real)).confidence, 0.9)

    def test_markdown_fence(self):
        self.assertIsNotNone(recover_structured(SpecialistOpinion, raw({"properties": self.real}, fence=True)))

    def test_critique_wrapper(self):
        data = {"agrees_with_group": True, "critique": "ok", "keep_indices": [0], "urgency": "soon"}
        self.assertTrue(recover_structured(CompactCritique, raw({"description": "", "properties": data})).agrees_with_group)

    def test_schema_echo_without_values_is_rejected(self):
        echo = {"description": "", "properties": {"agrees_with_group": {"type": "boolean"}, "critique": {"type": "string"}}}
        self.assertIsNone(recover_structured(CompactCritique, raw(echo)))

    def test_garbage(self):
        self.assertIsNone(recover_structured(SpecialistOpinion, SimpleNamespace(content="no json here")))


if __name__ == '__main__':
    unittest.main()
