import json
import os
import subprocess
import unittest
from unittest import mock

from agent import classify
from wait import arms
from wait.model import FileClass, Regime


class FakeRun:
    def __init__(self, out):
        self.out, self.calls = out, []

    def __call__(self, cmd, **kw):
        self.calls.append((cmd, kw, sorted(os.listdir(kw["cwd"]))))
        return subprocess.CompletedProcess(cmd, 0, json.dumps(self.out), "")


def answer(names):
    return {"is_error": False, "subtype": "success", "stop_reason": "tool_use",
            "terminal_reason": "completed", "num_turns": 2,
            "structured_output": {"classes": [
                {"name": n, "regime": "blocking", "couples_all_ranks": True,
                 "has_deadline": False, "accesses": 1, "reason": "r"} for n in names]},
            "usage": {"input_tokens": 3, "cache_creation_input_tokens": 900,
                      "cache_read_input_tokens": 0, "output_tokens": 50,
                      "output_tokens_details": {"thinking_tokens": 10}},
            "modelUsage": {"claude-opus-5": {"costUSD": 0.01}},
            "total_cost_usd": 0.01, "duration_ms": 1000}


class Reading(unittest.TestCase):

    def read(self, out, anonymise=False, names=("alpha", "beta")):
        fake = FakeRun(out)
        src = "def f(alpha, beta):\n    return alpha + beta\n"
        env = {"CLAUDE_CODE_OAUTH_TOKEN": "x", "CLAUDECODE": "1",
               "CLAUDE_CODE_SESSION_ID": "s", "PATH": os.environ.get("PATH", "")}
        with mock.patch.dict(os.environ, env, clear=True), \
                mock.patch.object(classify, "_claude_version", lambda: "test"):
            got = classify.classify(src, list(names), "4 ranks", anonymise=anonymise, runner=fake)
        return got, fake, src

    def test_the_command_carries_the_same_system_schema_and_no_tools(self):
        got, fake, _ = self.read(answer(["alpha", "beta"]))
        cmd = fake.calls[0][0]
        self.assertEqual(cmd[cmd.index("--system-prompt") + 1], classify.SYSTEM)
        self.assertEqual(json.loads(cmd[cmd.index("--json-schema") + 1]), classify.SCHEMA)
        self.assertEqual(cmd[cmd.index("--tools") + 1], "")
        self.assertEqual(cmd[cmd.index("--model") + 1], "claude-opus-5")
        self.assertEqual(cmd[cmd.index("--output-format") + 1], "json")
        self.assertEqual(cmd[cmd.index("--setting-sources") + 1], "")

    def test_the_user_message_is_the_request(self):
        got, fake, src = self.read(answer(["alpha", "beta"]))
        sent, _ = classify.request(src, ["alpha", "beta"], "4 ranks")
        self.assertEqual(fake.calls[0][1]["input"], sent)

    def test_it_runs_in_an_empty_directory_that_is_removed(self):
        got, fake, _ = self.read(answer(["alpha", "beta"]))
        cmd, kw, listing = fake.calls[0]
        self.assertEqual(listing, [])
        self.assertFalse(os.path.exists(kw["cwd"]))

    def test_the_parent_session_is_not_inherited(self):
        got, fake, _ = self.read(answer(["alpha", "beta"]))
        env = fake.calls[0][1]["env"]
        self.assertNotIn("CLAUDECODE", env)
        self.assertNotIn("CLAUDE_CODE_SESSION_ID", env)
        self.assertIn("CLAUDE_CODE_OAUTH_TOKEN", env)

    def test_anonymised_names_are_mapped_back(self):
        got, fake, _ = self.read(answer(["class_a", "class_b"]), anonymise=True)
        self.assertEqual(sorted(c["name"] for c in got["classes"]), ["alpha", "beta"])
        self.assertTrue(got["anonymised"])

    def test_model_usage_and_cost_are_recorded(self):
        got, _, _ = self.read(answer(["alpha", "beta"]))
        self.assertEqual(got["response_model"], "claude-opus-5")
        self.assertEqual(got["cost_usd"], 0.01)
        self.assertEqual(got["usage"]["cache_creation_input"], 900)
        self.assertEqual(got["backend"], "claude-code")

    def test_an_error_result_raises(self):
        with self.assertRaises(classify.ClassifyError):
            self.read({"is_error": True, "subtype": "success", "result": "Not logged in"})


class GridArm(unittest.TestCase):

    def test_grid_arm_promotes_the_named_percentages(self):
        cs = (FileClass("a", 4096, accesses=1, ranks_coupled=1, synchronized=False,
                        regime=Regime.BLOCKING, count=200),
              FileClass("b", 4096, accesses=1, ranks_coupled=1, synchronized=False,
                        regime=Regime.BLOCKING, count=40))
        arm = arms.grid_arm({"a": 25, "b": 100})
        self.assertEqual(arms.parse_grid_arm(arm), {"a": 25, "b": 100})
        got = arms.allocation(arm, cs, 0, arms.constants())
        self.assertEqual((got.files("a"), got.files("b")), (50, 40))
        self.assertEqual(len(arms.grid_arms("a", "b")), 25)


class Redaction(unittest.TestCase):

    def test_the_grid_order_is_not_sent(self):
        with open("wait/experiments/s1_barrier.py") as fh:
            sent, _ = classify.request(fh.read(), ["manifest", "sidecar", "shard"], "32 ranks")
        self.assertNotIn("GRID", sent)
        self.assertIn("32 ranks", sent)


if __name__ == "__main__":
    unittest.main()
