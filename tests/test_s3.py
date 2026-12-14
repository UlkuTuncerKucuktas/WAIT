import os
import tempfile
import unittest
from unittest import mock

from wait import arms
from wait.experiments import s3_deadline as s3
from wait.model import Constants, Regime, is_promotable

CONSTANTS = Constants(inline_limit_bytes=114688, saved_ns_per_access=651_178)


def prepared(cell):
    work = tempfile.mkdtemp()
    with mock.patch.object(s3.lustre, "setstripe", lambda p, l: None), \
         mock.patch.object(arms, "constants", lambda: CONSTANTS):
        s3.prepare(cell, work)
    return work


class Classes(unittest.TestCase):

    def test_only_the_index_carries_a_deadline(self):
        index, statistics = s3.file_classes(s3.Cell("wait"))
        self.assertIs(index.regime, Regime.DEADLINE)
        self.assertIsNot(statistics.regime, Regime.DEADLINE)

    def test_the_classes_match_in_size_and_count(self):
        index, statistics = s3.file_classes(s3.Cell("wait"))
        self.assertEqual(index.size_bytes, statistics.size_bytes)
        self.assertEqual(index.count, statistics.count)

    def test_the_statistics_are_re_read_and_the_index_is_not(self):
        index, statistics = s3.file_classes(s3.Cell("wait"))
        self.assertEqual(index.accesses, 1)
        self.assertGreater(statistics.accesses, index.accesses)

    def test_both_classes_are_small_enough_to_promote(self):
        for c in s3.file_classes(s3.Cell("wait")):
            self.assertTrue(is_promotable(c.size_bytes,
                                          CONSTANTS.inline_limit_bytes))


class Baselines(unittest.TestCase):

    def _decisions(self):
        cell = s3.Cell("wait")
        return arms.baseline_decisions(s3.file_classes(cell),
                                       s3.budget_bytes(cell), CONSTANTS)

    def test_the_advisor_takes_the_class_with_the_deadline(self):
        counts = s3.plan(s3.Cell("wait"), CONSTANTS)["counts"]
        self.assertEqual({n for n, k in counts.items() if k}, {"index"})

    def test_a_count_of_application_reads_takes_the_other_one(self):
        self.assertEqual(self._decisions()["access_count"]["promoted"],
                         ["statistics"])

    def test_both_baselines_fail_here(self):
        decided = self._decisions()
        self.assertTrue(decided["size_threshold"]["indifferent"])
        self.assertEqual(decided["access_count"]["promoted"], ["statistics"])


class Roles(unittest.TestCase):

    def test_producers_and_the_consumer_are_on_different_nodes(self):
        # A unit read on the node that wrote it comes from the page cache.
        localids = range(s3.PRODUCERS + 2)
        producers = [(n, l) for n in (0, 1) for l in localids
                     if s3.role(n, l) == "producer"]
        consumers = [(n, l) for n in (0, 1) for l in localids
                     if s3.role(n, l) == "consumer"]
        self.assertEqual(len(producers), s3.PRODUCERS)
        self.assertEqual(len(consumers), 1)
        self.assertFalse({n for n, _l in producers} & {n for n, _l in consumers})

    def test_a_unit_divides_evenly_across_the_producers(self):
        self.assertEqual(s3.FILES_PER_UNIT % s3.PRODUCERS, 0)
        self.assertEqual(s3.per_producer(s3.Cell("wait")) * s3.PRODUCERS,
                         s3.FILES_PER_UNIT)


class Directories(unittest.TestCase):

    def test_each_class_has_its_own_directory(self):
        cell = s3.Cell("wait", units=2)
        work = prepared(cell)
        for name in s3.CLASSES:
            self.assertTrue(os.path.isdir(os.path.join(work, name)))
        placing = s3.plan(cell)
        rooms = {os.path.dirname(s3.path_for(work, name, u, p, i, placing))
                 for name in s3.CLASSES for u in range(cell.units)
                 for p in range(s3.PRODUCERS)
                 for i in range(s3.per_producer(cell))}
        self.assertEqual(len(rooms), len(s3.CLASSES))


if __name__ == "__main__":
    unittest.main()
