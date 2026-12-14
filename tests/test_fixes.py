"""Regressions for the defects found when the paper was checked against the code.

Each test names the defect it guards.  They run without Lustre or a cluster.
"""
import unittest
from unittest import mock

from wait import advisor, arms, campaign, policies, probe
from wait.experiments import a7_concurrency as a7
from wait.experiments import s1_barrier as s1
from wait.experiments import s3_deadline as s3
from wait.experiments import s4_ensemble as s4
from wait.model import Constants, FileClass, Regime

KIB = 1024


def consts():
    return arms.constants()


class PromotedFilesAreSpreadNotPrefixed(unittest.TestCase):

    def test_exactly_the_promoted_count_is_promoted(self):
        for count in (1, 7, 200, 1280):
            for promoted in range(0, count + 1, max(1, count // 13)):
                got = sum(arms.is_promoted(i, promoted, count) for i in range(count))
                self.assertEqual(got, promoted, (promoted, count))

    def test_half_of_s3_is_half_of_every_unit_not_the_first_half(self):
        # S3's size arm promoted units 0-19 whole and none of 20-39.
        count, promoted = s3.UNITS * s3.FILES_PER_UNIT, 640
        per_unit = [sum(arms.is_promoted(u * s3.FILES_PER_UNIT + k, promoted, count)
                        for k in range(s3.FILES_PER_UNIT)) for u in range(s3.UNITS)]
        self.assertEqual(set(per_unit), {s3.FILES_PER_UNIT // 2})


class DeadlineClosesOnTheLastRead(unittest.TestCase):

    def test_a_last_read_that_finishes_late_is_a_drop(self):
        # Each read takes one tick and the window is one tick short of the unit:
        # every read starts inside it and the last one ends outside.
        ticks = {"t": 0}

        def one_read(*_a, **_k):
            ticks["t"] += 1
            return {}
        reads = s3.PRODUCERS * s3.per_producer(s3.Cell("default"))
        with mock.patch.object(s3.probe, "NS", lambda: ticks["t"]), \
                mock.patch.object(s3.probe, "read_staged", side_effect=one_read), \
                mock.patch.object(s3, "path_for", lambda *a: "p"):
            _staged, missed = s3._consume(s3.Cell("default"), "/w", 0, reads - 1, {})
        self.assertTrue(missed)

    def test_a_unit_inside_its_window_is_kept(self):
        ticks = {"t": 0}

        def one_read(*_a, **_k):
            ticks["t"] += 1
            return {}
        reads = s3.PRODUCERS * s3.per_producer(s3.Cell("default"))
        with mock.patch.object(s3.probe, "NS", lambda: ticks["t"]), \
                mock.patch.object(s3.probe, "read_staged", side_effect=one_read), \
                mock.patch.object(s3, "path_for", lambda *a: "p"):
            _staged, missed = s3._consume(s3.Cell("default"), "/w", 0, reads, {})
        self.assertFalse(missed)


class CountRankingRespectsTheExtent(unittest.TestCase):

    def test_a_class_larger_than_the_extent_is_not_a_candidate(self):
        big = FileClass("big", 256 * KIB, accesses=50, ranks_coupled=1,
                        synchronized=False, regime=Regime.BLOCKING, count=4)
        got = policies.access_count([big], 1 << 20, 128 * KIB)
        self.assertEqual(got.files("big"), 0)


class AdvisorRejectsNonsense(unittest.TestCase):

    def test_negative_budget_is_an_error_not_a_negative_allocation(self):
        c = FileClass("x", 4 * KIB, accesses=1, ranks_coupled=1, synchronized=False,
                      regime=Regime.BLOCKING, count=1)
        with self.assertRaises(ValueError):
            advisor.allocate([c], -1, consts())

    def test_duplicate_class_names_are_an_error(self):
        c = FileClass("x", 4 * KIB, accesses=1, ranks_coupled=1, synchronized=False,
                      regime=Regime.BLOCKING, count=1)
        with self.assertRaises(ValueError):
            advisor.allocate([c, c], 1 << 20, consts())

    def test_a_class_worth_nothing_takes_no_budget(self):
        base = consts()
        zero = Constants(**dict(base.__dict__, saved_ns_per_access=0,
                                saved_ns_by_size={}))
        c = FileClass("x", 4 * KIB, accesses=1, ranks_coupled=1, synchronized=False,
                      regime=Regime.BLOCKING, count=10)
        self.assertEqual(advisor.allocate([c], 1 << 20, zero).files("x"), 0)


class NearestRank(unittest.TestCase):

    def test_ceil_definition(self):
        self.assertEqual(probe.nearest_rank(list(range(1, 11)), 0.90), 9)
        self.assertEqual(probe.nearest_rank(list(range(1, 101)), 0.90), 90)
        self.assertEqual(probe.nearest_rank([1, 2, 3, 4], 0.5), 2)


class ArmOrderIsNotFixed(unittest.TestCase):

    def test_every_arm_leads_somewhere_across_repeats(self):
        firsts = {campaign.order("s3_deadline", s3.cells, r)[0].arm for r in range(7)}
        lasts = {campaign.order("s3_deadline", s3.cells, r)[-1].arm for r in range(7)}
        self.assertGreater(len(firsts), 1)
        self.assertGreater(len(lasts), 1)

    def test_order_is_a_permutation_and_deterministic(self):
        for r in range(5):
            got = campaign.order("s4_ensemble", s4.cells, r)
            self.assertEqual(sorted(c.arm for c in got),
                             sorted(c.arm for c in s4.cells))
            self.assertEqual(got, campaign.order("s4_ensemble", s4.cells, r))

    def test_a7_pairs_stay_back_to_back(self):
        for r in range(5):
            got = campaign.order("a7_concurrency", a7.cells, r)
            for i in range(0, len(got), 2):
                a, b = got[i], got[i + 1]
                self.assertEqual((a.share, a.concurrency), (b.share, b.concurrency))
                self.assertNotEqual(a.arm, b.arm)


class S1SpendsTheWholeBudget(unittest.TestCase):

    def test_every_promoted_sidecar_lands_on_some_rank(self):
        for world in (4, 16, 32):
            split = s1.sidecar_split(200, world, s1.sidecars_per_rank(s1.Cell("x"), world))
            self.assertEqual(sum(split), 200, world)
            self.assertLessEqual(max(split) - min(split), 1)


if __name__ == "__main__":
    unittest.main()
