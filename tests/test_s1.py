import os
import unittest
from unittest import mock

from wait.experiments import s1_barrier as s1


class Workload(unittest.TestCase):

    def test_a_fresh_manifest_per_round(self):
        # A manifest read again would come from the page cache.
        cell = s1.Cell("wait")
        placing = s1.plan(cell)
        paths = [s1.manifest("/w", r, placing) for r in range(cell.rounds)]
        self.assertEqual(len(set(paths)), cell.rounds)
        promoted = s1.promoted_paths(cell, "/w")
        self.assertEqual(len(set(promoted)), cell.rounds)

    def test_sidecars_are_private_to_a_rank(self):
        placing = s1.plan(s1.cells[0])
        a = {s1.sidecar("/w", 0, i, placing) for i in range(50)}
        b = {s1.sidecar("/w", 1, i, placing) for i in range(50)}
        self.assertFalse(a & b)


RANK_COUNTS = (4, 16, 32)


def paths(arm, world):
    with mock.patch.object(s1.ranks, "world", lambda: world):
        return s1.promoted_paths(s1.Cell(arm), "/w")


class Arms(unittest.TestCase):

    def test_the_default_arm_promotes_nothing(self):
        for world in RANK_COUNTS:
            self.assertEqual(paths("default", world), [])

    def test_wait_promotes_every_manifest(self):
        for world in RANK_COUNTS:
            promoted = paths("wait", world)
            self.assertEqual(len(promoted), s1.budget_files(s1.Cell("wait")))
            self.assertTrue(all("manifests/" in p for p in promoted))

    def test_the_arms_promote_disjoint_classes(self):
        for world in RANK_COUNTS:
            h, w = set(paths("heuristic", world)), set(paths("wait", world))
            self.assertFalse(h & w, world)
            self.assertTrue(all("sidecars/" in p for p in h), world)

    def test_the_competing_class_can_absorb_the_whole_budget(self):
        # With fewer sidecars than the budget, Counts would spend the rest on the manifests.
        for world in RANK_COUNTS:
            cell = s1.Cell("heuristic")
            with mock.patch.object(s1.ranks, "world", lambda: world):
                available = s1.sidecars_per_rank(cell) * world
            self.assertGreaterEqual(available, s1.budget_files(cell), world)

    def test_the_heuristic_never_spills_into_the_class_wait_wants(self):
        for world in RANK_COUNTS:
            self.assertFalse([p for p in paths("heuristic", world)
                              if "manifests/" in p], world)

    def test_each_arm_spends_the_budget_it_is_charged_for(self):
        # Promotion is whole directories, so up to one rank's sidecars may stay unspent.
        for world in RANK_COUNTS:
            cell = s1.Cell("heuristic")
            with mock.patch.object(s1.ranks, "world", lambda: world):
                per_rank = s1.sidecars_per_rank(cell)
            spent = len(paths("heuristic", world))
            self.assertLessEqual(s1.budget_files(cell) - spent, per_rank, world)

    def test_no_directory_holds_two_layouts(self):
        # A mixed directory needs a per-file setstripe, which makes the promoted open slower.
        for world in RANK_COUNTS:
            for arm in ("default", "heuristic", "size", "wait"):
                cell = s1.Cell(arm)
                with mock.patch.object(s1.ranks, "world", lambda: world):
                    per_rank = s1.sidecars_per_rank(cell)
                    placing = s1.plan(cell)
                    promoted = set(s1.promoted_paths(cell, "/w"))
                    every = ([s1.manifest("/w", r, placing)
                              for r in range(cell.rounds)]
                             + [s1.sidecar("/w", k, i, placing)
                                for k in range(world) for i in range(per_rank)]
                             + [s1.shard("/w", k, i) for k in range(world)
                                for i in range(cell.shards_per_rank)])
                self.assertTrue(promoted <= set(every), (arm, world))
                rooms = {}
                for path in every:
                    rooms.setdefault(os.path.dirname(path), set()).add(path in promoted)
                for room, kinds in rooms.items():
                    self.assertEqual(len(kinds), 1,
                                     "%s at %d: %s holds both" % (arm, world, room))


class Composition(unittest.TestCase):

    def test_a_round_reports_how_many_ranks_its_maximum_stands_for(self):
        # One cold fetch per reader node, so two ranks sit at the top.
        cold, warm = 900, 100
        rounds = {0: [cold, cold] + [warm] * 30}
        self.assertEqual(s1.ranks_near_max(rounds), 2)
        self.assertGreater(s1.spread_ratio(rounds), 5)

    def test_an_all_cached_round_is_visible_as_one(self):
        rounds = {0: [100, 101, 99, 102]}
        self.assertEqual(s1.ranks_near_max(rounds), 4)
        self.assertLess(s1.spread_ratio(rounds), 1.1)


class Release(unittest.TestCase):

    def test_a_round_costs_the_slowest_rank_not_the_fastest(self):
        rounds = {0: [100, 900], 1: [200, 800]}
        self.assertEqual(s1.release_ns(rounds), 1700)

    def test_release_sums_over_rounds(self):
        self.assertEqual(s1.release_ns({0: [5], 1: [7], 2: [11]}), 23)

    def test_the_typical_round_is_reported_beside_the_slowest(self):
        rounds = {0: [100, 500, 900], 1: [100, 300, 1100]}
        self.assertEqual(s1.release_ns(rounds), 2000)
        self.assertEqual(s1.typical_ns(rounds), 800)


class Scaling(unittest.TestCase):

    def test_the_budget_does_not_grow_with_the_rank_count(self):
        budgets = {s1.budget_files(c) for c in s1.cells}
        self.assertEqual(len(budgets), 1)


if __name__ == "__main__":
    unittest.main()
