import ast
import glob
import json
import os
import tempfile
import unittest
from unittest import mock

from agent import classify, stage3

REGIME_WORDS = ("DEADLINE", "BLOCKING", "HIDDEN", "deadline", "blocking",
                "hidden", "synchronized", "ranks_coupled")


class Redaction(unittest.TestCase):

    def _sources(self):
        for name, (module, names) in sorted(stage3.SCENARIOS.items()):
            with open(stage3.source_path(module)) as fh:
                yield name, fh.read(), names

    def test_no_scenario_hands_over_its_own_answers(self):
        for name, source, _names in self._sources():
            body = classify.redacted(source)
            found = [w for w in REGIME_WORDS if w in body]
            self.assertFalse(found, "%s leaks %s" % (name, found))

    def test_redaction_keeps_the_control_flow(self):
        for name, source, _names in self._sources():
            body = classify.redacted(source)
            self.assertIn("def measure(", body, name)
            self.assertIn("def prepare(", body, name)
            self.assertGreater(len(body.splitlines()), 30, name)

    def test_every_read_and_write_reaches_the_reader(self):
        def called(tree):
            return {classify._called(n) for n in ast.walk(tree) if isinstance(n, ast.Call)}
        io = {"read_staged", "_read", "_read_staged", "_load_one", "write_paths", "_report", "_consume",
              "_emit", "_fill", "_fill_split", "_write", "pread", "compute", "sleep_seconds", "_prefetch"}
        for path in [stage3.source_path(m) for m, _n in stage3.SCENARIOS.values()] + \
                sorted(glob.glob("agent/variants/s*/*.py")):
            with open(path) as fh:
                source = fh.read()
            body = classify.redacted(source)
            self.assertEqual(called(ast.parse(source)) & io, called(ast.parse(body)) & io, path)

    def test_comments_and_docstrings_go(self):
        source = 'def f():\n    """Doc."""\n    x = 1  # note\n    return x\n'
        body = classify.redacted(source)
        self.assertNotIn("Doc.", body)
        self.assertNotIn("note", body)
        self.assertIn("x = 1", body)

    def test_the_timing_goes_and_the_deadline_stays(self):
        for name, source, _names in self._sources():
            body = classify.redacted(source)
            for word in ("repeats", "cells", "_stall", "release_ns", "gather"):
                self.assertNotIn(word, body, name)
        with open("wait/experiments/s3_deadline.py") as fh:
            body = classify.redacted(fh.read())
        self.assertIn("probe.NS() - started > budget_ns", body)
        self.assertIn("_report(cell, workdir, unit, placing)", body)
        self.assertIn("'statistics', unit, p, i, placing", body)


class Anonymisation(unittest.TestCase):

    def test_no_class_name_survives_anywhere(self):
        # The name also sits inside identifiers, in capitals and in the singular.
        for name, (module, names) in sorted(stage3.SCENARIOS.items()):
            with open(stage3.source_path(module)) as fh:
                body, mapping = classify.anonymised(fh.read(), names)
            body = classify.redacted(body).lower()
            stems = {stem for n in names for stem in classify._stems(n)}
            self.assertFalse([stem for stem in stems if stem in body], name)
            self.assertEqual(len(set(mapping.values())), len(names), name)

    def test_the_singular_and_the_shouted_form_both_go(self):
        body, _ = classify.anonymised(
            'RESULT_BYTES = 4\nresult = b"x"\nResults = [result]\n',
            ["results"])
        self.assertNotIn("result", body.lower())
        self.assertIn("CLASS_A_BYTES", body)
        self.assertIn("Class_a", body)


class Truth(unittest.TestCase):

    def test_every_regime_is_represented(self):
        seen = {v["regime"] for name in stage3.SCENARIOS
                for v in stage3.truth(name).values()}
        self.assertEqual(seen, {"blocking", "hidden", "deadline"})

    def test_only_s3_carries_a_deadline(self):
        with_deadline = {name for name in stage3.SCENARIOS
                         if any(v["has_deadline"] for v in stage3.truth(name).values())}
        self.assertEqual(with_deadline, {"s3"})


class Retry(unittest.TestCase):

    def test_a_stored_answer_is_never_re_bought(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "x.json")
            with open(path, "w") as fh:
                json.dump({"classes": [], "model": "m"}, fh)
            got = stage3._one(("wait/experiments/s2_hidden.py", ("tiles", "masks"), "one process", "m", False, path))
            self.assertEqual(got["model"], "m")
            self.assertNotIn("error", got)

    def test_a_stored_failure_is_retried(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "x.json")
            with open(path, "w") as fh:
                json.dump({"classes": [], "error": "boom"}, fh)
            with mock.patch.object(stage3.classify, "label",
                                   lambda *a, **k: {"classes": [], "model": "fresh"}):
                got = stage3._one(("wait/experiments/s2_hidden.py", ("tiles", "masks"), "one process", "m", False, path))
            self.assertEqual(got["model"], "fresh")


if __name__ == "__main__":
    unittest.main()
