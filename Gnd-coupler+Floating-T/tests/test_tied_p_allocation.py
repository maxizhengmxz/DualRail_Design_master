import unittest

from studies.tied_p_allocation import allocate, self_fraction


class TiedAllocationTests(unittest.TestCase):
    def test_self_fraction_uses_equal_ground_series_capacitance(self):
        physical = {
            "pad_pairs": {"A1": ["A11", "A12"]},
            "ground_capacitances_ff": {"A11": 180.0, "A12": 180.0},
            "pad_mutual_capacitances_ff": {"A1": 10.0},
        }
        self.assertAlmostEqual(self_fraction(physical, "A1"), 0.1, delta=1e-7)

    def test_target_p_must_be_open_unit_interval(self):
        for target in (0.0, 1.0, -0.1, 1.1):
            with self.subTest(target=target), self.assertRaisesRegex(
                ValueError, "target p"
            ):
                allocate({}, target)
