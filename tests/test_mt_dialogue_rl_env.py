import unittest

from training.mt_dialogue_rl_env import (
    MultiTurnOpenEnv, synthesize_episodes)


def _functions():
    return [
        {"name": "get_weather", "description": "Get the weather",
         "parameters": {"type": "object", "properties": {
             "city": {"type": "string"}}, "required": ["city"]}},
        {"name": "send_email", "description": "Send an email",
         "parameters": {"type": "object", "properties": {
             "to": {"type": "string"}, "body": {"type": "string"}},
             "required": ["to", "body"]}},
    ]


def _episode():
    funcs = _functions()
    return [
        {"query": "User: What is the weather in Paris?",
         "functions": funcs,
         "calls": [{"name": "get_weather", "args": {"city": "Paris"}}],
         "mode": "call"},
        {"query": "User: Email the result to bob@example.com",
         "functions": funcs,
         "calls": [{"name": "send_email",
                    "args": {"to": "bob@example.com", "body": "sunny"}}],
         "mode": "call"},
    ]


class MultiTurnEnvTest(unittest.TestCase):
    def test_success_reward_and_state_match(self):
        env = MultiTurnOpenEnv(_episode())
        self.assertIn("weather", env.reset())
        _, r1, done1, _ = env.step(
            "call", [{"name": "get_weather", "args": {"city": "Paris"}}])
        self.assertFalse(done1)
        _, r2, done2, info = env.step(
            "call", [{"name": "send_email",
                      "args": {"to": "bob@example.com", "body": "sunny"}}])
        self.assertTrue(done2)
        self.assertTrue(info["success"])
        self.assertTrue(info["state_match"])
        self.assertTrue(info["tool_exact"])
        self.assertGreater(r2, r1)

    def test_clarify_on_call_turn_retries_then_completes(self):
        env = MultiTurnOpenEnv(_episode())
        env.reset()
        reply, _, done, _ = env.step("direct", [])
        self.assertFalse(done)
        self.assertIn("Please go ahead", reply)
        _, _, done, info = env.step(
            "call", [{"name": "get_weather", "args": {"city": "Paris"}}])
        self.assertFalse(done)
        _, _, done, info = env.step(
            "call", [{"name": "send_email",
                      "args": {"to": "bob@example.com", "body": "sunny"}}])
        self.assertTrue(done)
        self.assertTrue(info["success"])

    def test_extra_read_only_keeps_state_but_not_exact_tools(self):
        env = MultiTurnOpenEnv(_episode())
        env.reset()
        env.step("call", [{"name": "get_weather", "args": {"city": "Paris"}}])
        _, _, done, info = env.step("call", [
            {"name": "send_email",
             "args": {"to": "bob@example.com", "body": "sunny"}},
            {"name": "get_weather", "args": {"city": "Rome"}},
        ])
        self.assertTrue(done)
        self.assertTrue(info["state_match"])
        self.assertFalse(info["tool_exact"])
        self.assertEqual(info["extra_read_only"], 1)
        self.assertEqual(info["extra_mutating"], 0)
        self.assertFalse(info["success"])

    def test_extra_mutating_call_is_penalised(self):
        env = MultiTurnOpenEnv(_episode())
        env.reset()
        env.step("call", [{"name": "get_weather", "args": {"city": "Paris"}}])
        _, _, done, info = env.step("call", [
            {"name": "send_email",
             "args": {"to": "bob@example.com", "body": "sunny"}},
            {"name": "send_email",
             "args": {"to": "eve@example.com", "body": "sunny"}},
        ])
        self.assertTrue(done)
        self.assertEqual(info["extra_mutating"], 1)
        self.assertFalse(info["success"])

    def test_missing_required_argument_is_illegal(self):
        env = MultiTurnOpenEnv(_episode())
        env.reset()
        _, _, _, info = env.step(
            "call", [{"name": "get_weather", "args": {}}])
        self.assertGreater(info["illegal_calls"], 0)
        self.assertFalse(info["success"])

    def test_synthesised_episodes_are_runnable(self):
        funcs = _functions()
        episodes = synthesize_episodes(funcs, count=3, depth=2, seed=5)
        self.assertTrue(episodes)
        for turns in episodes:
            env = MultiTurnOpenEnv(turns)
            env.reset()
            done = False
            for turn in turns:
                _, _, done, info = env.step("call", turn["calls"])
            self.assertTrue(done)
            self.assertTrue(info["success"])


if __name__ == "__main__":
    unittest.main()
