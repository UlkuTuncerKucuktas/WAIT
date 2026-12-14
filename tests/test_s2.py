import os
import tempfile
import unittest
from unittest import mock

from wait import arms
from wait.experiments import s2_hidden as s2
from wait.model import is_promotable


def prepared(cell):
    work = tempfile.mkdtemp()
    with mock.patch.object(s2.lustre, "setstripe", lambda p, l: None):
        s2.prepare(cell, work)
    return work


class Indifference(unittest.TestCase):

    def test_the_classes_match_in_size_and_count(self):
        cell = s2.Cell("wait", 2.0)
        work = prepared(cell)
        placing = s2.plan(cell)
        written = {name: len(os.listdir(os.path.join(work, name)))
                   for name in s2.CLASSES}
        self.assertEqual(written["tiles"], written["masks"])
        sizes = {name: os.path.getsize(s2.path_for(work, name, 0, placing)) for name in s2.CLASSES}
        self.assertEqual(sizes["tiles"], sizes["masks"])


class Eligibility(unittest.TestCase):

    def test_both_classes_are_small_enough_to_promote(self):
        self.assertTrue(is_promotable(s2.ITEM_BYTES, 114688))


class Arms(unittest.TestCase):

    def test_the_default_arm_promotes_nothing(self):
        self.assertEqual(set(s2.plan(s2.Cell("default", 2.0))["counts"].values()),
                         {0})

    def test_the_arms_promote_disjoint_classes(self):
        picked = [{n for n, k in s2.plan(s2.Cell(a, 2.0))["counts"].items() if k}
                  for a in ("heuristic", "wait")]
        self.assertEqual(set.union(*picked), set(s2.CLASSES))
        self.assertFalse(set.intersection(*picked))

    def test_the_size_arm_promotes_part_of_both_classes(self):
        counts = s2.plan(s2.Cell("size", 2.0))["counts"]
        self.assertEqual(set(counts), set(s2.CLASSES))
        for name, k in counts.items():
            self.assertGreater(k, 0, name)
            self.assertLess(k, s2.ITEMS, name)

    def test_wait_promotes_the_class_that_blocks(self):
        counts = s2.plan(s2.Cell("wait", 2.0))["counts"]
        self.assertEqual({n for n, k in counts.items() if k}, {"masks"})

    def test_no_directory_holds_two_layouts(self):
        for arm in ("default", "heuristic", "size", "wait"):
            cell = s2.Cell(arm, 2.0)
            placing = s2.plan(cell)
            work = prepared(cell)
            for name in s2.CLASSES:
                by_dir = {}
                for i in range(s2.ITEMS):
                    path = s2.path_for(work, name, i, placing)
                    by_dir.setdefault(os.path.dirname(path), set()).add(
                        arms.is_promoted(i, placing["counts"][name], s2.ITEMS))
                for directory, tiers in by_dir.items():
                    self.assertEqual(len(tiers), 1, directory)


if __name__ == "__main__":
    unittest.main()
