import importlib
import unittest

from wait import ledger

MODULES = ("a2_tier_benefit", "a8_pools")


def load(name):
    return importlib.import_module("wait.experiments." + name)


class Contract(unittest.TestCase):

    def test_no_two_cells_share_a_ledger_key(self):
        for name in MODULES:
            module = load(name)
            keys = [ledger.key(name, cell, repeat, getattr(cell, "arm", None))
                    for repeat in range(module.repeats) for cell in module.cells]
            self.assertEqual(len(keys), len(set(keys)), name)


class Grids(unittest.TestCase):

    def test_a2_spans_the_inline_boundary_on_both_sides(self):
        sizes = sorted({c.size_bytes for c in load("a2_tier_benefit").cells})
        self.assertLess(min(sizes), 64 * 1024)
        self.assertGreater(max(sizes), 128 * 1024)
        self.assertIn(96 * 1024, sizes)

    def test_every_layout_a_grid_builds_is_valid(self):
        for name in MODULES:
            module = load(name)
            for cell in module.cells:
                tier = getattr(cell, "tier", None)
                if tier == "shm":
                    continue
                spec = (module.layout_for(tier) if tier
                        else module.layout_for(cell)).spec()
                self.assertIn("-c ", spec)


if __name__ == "__main__":
    unittest.main()
