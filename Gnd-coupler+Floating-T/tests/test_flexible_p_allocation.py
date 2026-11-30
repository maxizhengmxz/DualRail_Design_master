import pytest

from studies.flexible_p_allocation import allocate


@pytest.mark.parametrize("target", [0.0, 1.0, -0.1, 1.1])
def test_soft_target_p_must_be_inside_open_unit_interval(target):
    with pytest.raises(ValueError, match="target p"):
        allocate({}, target)


@pytest.mark.parametrize("limit", [0.0, 1.0, -0.1, 1.1])
def test_movement_limit_must_be_inside_open_unit_interval(limit):
    with pytest.raises(ValueError, match="movement fraction"):
        allocate({}, 0.1, max_movement_fraction=limit)
