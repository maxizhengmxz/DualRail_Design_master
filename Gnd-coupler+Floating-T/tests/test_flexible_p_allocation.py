import unittest

from studies.flexible_p_allocation import allocate


class FlexibleAllocationTests(unittest.TestCase):
    def test_soft_target_p_must_be_inside_open_unit_interval(self):
        for target in (0.0, 1.0, -0.1, 1.1):
            with self.subTest(target=target), self.assertRaisesRegex(
                ValueError, "target p"
            ):
                allocate({}, target)

    def test_movement_limit_must_be_inside_open_unit_interval(self):
        for limit in (0.0, 1.0, -0.1, 1.1):
            with self.subTest(limit=limit), self.assertRaisesRegex(
                ValueError, "movement fraction"
            ):
                allocate({}, 0.1, max_movement_fraction=limit)
