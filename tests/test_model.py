import unittest

from wait.layout import KIB, MIB
from wait.model import FileClass, Regime, cold_accesses, dom_bytes, extent_for, is_promotable, value_ns


def blocking(ranks, accesses=1, size=4 * KIB):
    return FileClass("shared", size, accesses, ranks, True, Regime.BLOCKING)


def private(accesses, size=4 * KIB):
    return FileClass("private", size, accesses, 1, False, Regime.BLOCKING)


class Value(unittest.TestCase):

    def test_value_synchronized_charges_ranks_at_barrier_not_cold_fetches(self):
        # 64 ranks over 8 nodes fetch the manifest cold 8 times, but all 64 wait at the barrier.
        self.assertEqual(value_ns(blocking(ranks=64), 1000), 64_000)

    def test_value_is_linear_in_gating_events_not_quadratic(self):
        self.assertEqual(value_ns(blocking(ranks=64, accesses=20), 1000), 1_280_000)
        self.assertEqual(value_ns(blocking(ranks=64, accesses=20), 1000),
                         20 * value_ns(blocking(ranks=64, accesses=1), 1000))

    def test_value_private_class_charges_one_rank_not_the_job_size(self):
        self.assertEqual(value_ns(private(accesses=1), 1000), 1000)
        self.assertEqual(value_ns(blocking(ranks=64), 1000),
                         64 * value_ns(private(accesses=1), 1000))

    def test_a_hidden_class_is_worth_nothing_however_often_it_is_read(self):
        hot = FileClass("hot", 4 * KIB, 100_000, 1, False, Regime.HIDDEN)
        self.assertEqual(value_ns(hot, 1000), 0)


class Geometry(unittest.TestCase):

    def test_dom_bytes_capped_by_extent(self):
        self.assertEqual(dom_bytes(25 * MIB, 128 * KIB), 128 * KIB)
        self.assertEqual(dom_bytes(4 * KIB, 128 * KIB), 4 * KIB)


class Clamp(unittest.TestCase):

    def test_extent_rounds_up_to_the_64k_floor(self):
        self.assertEqual(extent_for(112 * KIB), 128 * KIB)
        self.assertEqual(extent_for(128 * KIB), 128 * KIB)

    def test_promotion_uses_the_limit_not_the_extent_it_rounds_to(self):
        self.assertFalse(is_promotable(120 * KIB, 112 * KIB))
        self.assertTrue(is_promotable(64 * KIB, 112 * KIB))
        self.assertFalse(is_promotable(0, 112 * KIB))


class CachedReReads(unittest.TestCase):

    def test_a_shared_class_discounts_its_cached_re_reads(self):
        shared = FileClass("m", 4096, accesses=10, ranks_coupled=64,
                           synchronized=True, regime=Regime.BLOCKING, count=1)
        self.assertEqual(value_ns(shared, 1000, cold_fraction=0.1), 64_000)
        self.assertEqual(value_ns(shared, 1000, cold_fraction=1.0), 640_000)

    def test_the_rank_multiplier_survives_the_discount(self):
        one = FileClass("p", 4096, accesses=10, ranks_coupled=1,
                        synchronized=False, regime=Regime.BLOCKING, count=1)
        many = FileClass("m", 4096, accesses=10, ranks_coupled=64,
                         synchronized=True, regime=Regime.BLOCKING, count=1)
        self.assertEqual(value_ns(many, 1000, 0.1) / value_ns(one, 1000, 0.1), 64)


class Discounting(unittest.TestCase):

    def test_a_gating_class_read_once_is_not_discounted_to_zero(self):
        # Truncating the discounted access count before multiplying would give zero.
        fc = FileClass("m", 4096, accesses=1, ranks_coupled=32,
                       synchronized=True, regime=Regime.BLOCKING, count=10 ** 7)
        cold = cold_accesses(fc, 32 * 1024 ** 3) / fc.accesses
        self.assertLess(cold, 1.0)
        self.assertEqual(value_ns(fc, 650000, cold),
                         round(cold * 32 * 650000))

    def test_the_discount_still_applies(self):
        fc = FileClass("m", 4096, accesses=4, ranks_coupled=1,
                       synchronized=False, regime=Regime.BLOCKING)
        self.assertEqual(value_ns(fc, 1000, 0.5), 2000)
        self.assertEqual(value_ns(fc, 1000, 1.0), 4000)


class Discriminator(unittest.TestCase):

    def test_a_shared_class_outweighs_a_private_one_by_exactly_the_ranks(self):
        for n in (4, 16, 32, 64):
            shared = FileClass("gate", 4096, accesses=1, ranks_coupled=n,
                               synchronized=True, regime=Regime.BLOCKING, count=200)
            private = FileClass("own", 4096, accesses=200, ranks_coupled=1,
                                synchronized=False, regime=Regime.BLOCKING,
                                count=200 * n)
            ratio = (value_ns(shared, 1000) / shared.accesses) / \
                    (value_ns(private, 1000) / private.accesses)
            self.assertAlmostEqual(ratio, n, places=6)


if __name__ == "__main__":
    unittest.main()
