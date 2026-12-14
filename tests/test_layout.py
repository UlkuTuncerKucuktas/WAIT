import unittest

from wait.layout import KIB, MIB, Component, Layout, Tier, dom, format_size, plain


class SpecEmission(unittest.TestCase):

    def test_spec_never_emits_S_on_a_dom_component(self):
        # lfs refuses a layout with a stripe size on the DoM component.
        self.assertEqual(dom(128 * KIB, 1, MIB).spec(), "-E 128K -L mdt -E -1 -c 1 -S 1M")

    def test_spec_always_emits_S_on_non_dom_components(self):
        # Without -S the component inherits the DoM extent as its stripe size.
        text = Layout((
            Component(128 * KIB, Tier.MDT),
            Component(8 * MIB, Tier.OST, 1, MIB, "flash"),
            Component(None, Tier.OST, 8, 16 * MIB, "disk"),
        )).spec()
        self.assertEqual(
            text,
            "-E 128K -L mdt -E 8M -c 1 -S 1M -p flash -E -1 -c 8 -S 16M -p disk")

    def test_a_plain_layout_emits_no_extent(self):
        self.assertEqual(plain(1, MIB).spec(), "-c 1 -S 1M")

    def test_format_size_prefers_the_largest_exact_unit(self):
        self.assertEqual(format_size(131072), "128K")
        self.assertEqual(format_size(1048576), "1M")
        self.assertEqual(format_size(100), "100")


if __name__ == "__main__":
    unittest.main()
