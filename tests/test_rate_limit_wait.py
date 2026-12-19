"""A short provider rate-limit (tokens/minute) is waited out instead of abandoning the stage."""
import unittest
from unittest import mock
import llm


class Err429(Exception):
    status_code = 429


class RateLimitWait(unittest.TestCase):
    def setUp(self):
        llm._blocked_until = 0.0

    def test_short_429_is_waited_out_and_succeeds(self):
        calls = {'n': 0}
        def fn():
            calls['n'] += 1
            if calls['n'] == 1:
                raise Err429('Rate limit reached. Please try again in 0.2s (tokens per minute)')
            return mock.Mock(usage_metadata=None)
        with llm.turn_budget(30):
            result = llm.call_with_retry(fn)
        self.assertEqual(calls['n'], 2)
        self.assertIsNotNone(result)

    def test_long_429_sets_cooldown_and_fails_fast(self):
        def fn(): raise Err429('Please try again in 90s (tokens per minute)')
        with llm.turn_budget(30):
            with self.assertRaises(llm.LLMError):
                llm.call_with_retry(fn)
        self.assertGreater(llm.cooldown_remaining(), 0)
        llm._blocked_until = 0.0


if __name__ == '__main__':
    unittest.main()
