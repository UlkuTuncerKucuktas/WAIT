import unittest
from unittest import mock

from wait import menu
from wait.model import FileClass, Regime

GAIN = {("A", "dom"): 100, ("A", "flash"): 99, ("B", "dom"): 98, ("B", "flash"): 1}


class GreedyCounterexample(unittest.TestCase):

    def test_greedy_misses_the_best_assignment(self):
        # Greedy takes A to DoM, then B no longer fits there and goes to flash: 101 ns.
        # A on flash and B on DoM fits both budgets and is worth 197 ns.
        a = FileClass("A", 1, accesses=1, ranks_coupled=1, synchronized=False,
                      regime=Regime.BLOCKING, count=1)
        b = FileClass("B", 2, accesses=1, ranks_coupled=1, synchronized=False,
                      regime=Regime.BLOCKING, count=1)
        with mock.patch.object(menu, "cost_ns", lambda costs, p, s: 0), \
             mock.patch.object(menu, "file_value_ns", lambda c, p, *a, **k: GAIN[(c.name, p)]), \
             mock.patch.object(menu, "budget_bytes_per_file", lambda c, p, consts: c.size_bytes):
            got = menu.allocate_menu([a, b], {"mdt": 2, "flash": 2, "disk": None}, None, None)
        value = sum(GAIN[(n, p)] for n, d in got.placed.items() for p, k in d.items() if k)
        self.assertEqual(got.placed, {"A": {"dom": 1}, "B": {"flash": 1}})
        self.assertEqual(value, 101)
        self.assertEqual(GAIN[("A", "flash")] + GAIN[("B", "dom")], 197)


if __name__ == "__main__":
    unittest.main()
