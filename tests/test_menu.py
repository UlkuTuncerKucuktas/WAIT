import unittest

from wait import menu
from wait.layout import KIB, MIB
from wait.model import Constants, FileClass, Regime

CONSTS = Constants(inline_limit_bytes=112 * KIB, saved_ns_per_access=700000,
                   saved_ns_by_size={4096: 600000, 114688: 800000})
COSTS = menu.Costs(
    total_ns={"dom": {4096: 400000, 114688: 600000},
              "flash": {4096: 1000000, 114688: 1500000, MIB: 3000000, 4 * MIB: 8000000},
              "disk": {4096: 1300000, 114688: 2000000, MIB: 15000000, 4 * MIB: 36000000}},
    dom_saving_ns={4096: 600000, 114688: 800000}, inline_limit_bytes=112 * KIB)


def shared(name, size, count, ranks=16, regime=Regime.BLOCKING):
    return FileClass(name, size, accesses=1, ranks_coupled=ranks, synchronized=True,
                     regime=regime, count=count)


def private(name, size, count, regime=Regime.BLOCKING):
    return FileClass(name, size, accesses=1, ranks_coupled=1, synchronized=False,
                     regime=regime, count=count)


class Costs(unittest.TestCase):

    def test_next_larger_measured_size(self):
        self.assertEqual(menu.cost_ns(COSTS, "flash", 256 * KIB), 3000000)
        self.assertEqual(menu.cost_ns(COSTS, "disk", MIB), 15000000)

    def test_above_the_largest_size_scales_with_size(self):
        self.assertEqual(menu.cost_ns(COSTS, "flash", 8 * MIB), 16000000)

    def test_dom_only_up_to_the_inline_limit_and_uses_a2(self):
        self.assertIsNone(menu.cost_ns(COSTS, "dom", 256 * KIB))
        self.assertEqual(menu.cost_ns(COSTS, "dom", 4096), 1000000 - 600000)

    def test_committed_table_loads(self):
        for cond in ("fresh", "delayed"):
            c = menu.load_costs(condition=cond)
            self.assertGreater(menu.cost_ns(c, "disk", MIB), menu.cost_ns(c, "flash", MIB))


class Allocation(unittest.TestCase):

    def test_tight_flash_budget_goes_to_the_coupled_class(self):
        classes = [private("decoy", MIB, 64), shared("manifest", MIB, 64)]
        a = menu.allocate_menu(classes, {"mdt": 0, "flash": 64 * MIB}, CONSTS, COSTS)
        self.assertEqual(a.full(classes[1]), {"flash": 64})
        self.assertEqual(a.full(classes[0]), {"disk": 64})

    def test_budgets_are_separate(self):
        classes = [shared("small", 4096, 10), shared("big", MIB, 10)]
        a = menu.allocate_menu(classes, {"mdt": 10 * 128 * KIB, "flash": 10 * MIB},
                               CONSTS, COSTS)
        self.assertEqual(a.files("small", "dom"), 10)
        self.assertEqual(a.files("big", "flash"), 10)

    def test_no_budget_overrun(self):
        classes = [shared("a", MIB, 50), private("b", MIB, 50)]
        a = menu.allocate_menu(classes, {"flash": 30 * MIB}, CONSTS, COSTS)
        self.assertLessEqual(sum(a.files(c.name, "flash") for c in classes), 30)

    def test_hidden_declined(self):
        classes = [shared("h", MIB, 5, regime=Regime.HIDDEN)]
        a = menu.allocate_menu(classes, {"flash": 100 * MIB}, CONSTS, COSTS)
        self.assertEqual(a.full(classes[0]), {"disk": 5})

    def test_deadline_first(self):
        classes = [shared("b", MIB, 10), private("d", MIB, 10, regime=Regime.DEADLINE)]
        a = menu.allocate_menu(classes, {"flash": 10 * MIB}, CONSTS, COSTS)
        self.assertEqual(a.files("d", "flash"), 10)
        self.assertEqual(a.files("b", "flash"), 0)

    def test_flash_baseline_never_demotes_to_disk(self):
        classes = [shared("a", MIB, 5)]
        a = menu.allocate_menu(classes, {"flash": None}, CONSTS, COSTS, baseline="flash")
        self.assertEqual(a.full(classes[0]), {"flash": 5})

    def test_unlimited_flash_takes_everything_with_value(self):
        classes = [shared("a", MIB, 5), private("b", MIB, 5)]
        a = menu.allocate_menu(classes, {"flash": None}, CONSTS, COSTS)
        self.assertEqual(a.files("a", "flash") + a.files("b", "flash"), 10)

    def test_size_rule_splits_same_size_proportionally(self):
        classes = [shared("a", MIB, 64), private("b", MIB, 64)]
        a = menu.size_placement(classes, {"flash": 64 * MIB}, CONSTS, tiers=("flash",))
        self.assertEqual(a.files("a", "flash"), 32)
        self.assertEqual(a.files("b", "flash"), 32)

    def test_layouts(self):
        self.assertEqual(menu.layout_of("disk", CONSTS).spec(), "-c 1 -S 1M -p disk")
        self.assertEqual(menu.layout_of("flash", CONSTS).spec(), "-c 1 -S 1M -p flash")
        self.assertTrue(menu.layout_of("dom", CONSTS).has_dom())


if __name__ == "__main__":
    unittest.main()
