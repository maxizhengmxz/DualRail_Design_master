import pytest

from studies.capacitance_allocation import normalize_nominal, run
from studies.capacitance_model import intended_pairs


def physical(resonators=("rA", "rB")):
    r_a, r_b = resonators
    return {
        "pad_pairs": {
            "A1": ["A11", "A12"], "A2": ["A21", "A22"],
            "C": ["C1", "C2"], "B1": ["B11", "B12"],
            "B2": ["B21", "B22"],
        },
        "physical_links": [
            {"from": "A12", "to": r_a}, {"from": "A21", "to": r_a},
            {"from": "B12", "to": r_b}, {"from": "B21", "to": r_b},
        ],
        "resonator_self_capacitances_ff": {r_a: 500.0, r_b: 510.0},
        "loaded_ec_ghz": {"A1": .158, "A2": .240, "C": .443,
                          "B1": .158, "B2": .226},
        "bare_frequencies_ghz": {"A1": 4.60, "A2": 4.61, "C": 9.9,
                                 "B1": 5.29, "B2": 5.28},
    }


def test_integrated_resonator_names_are_inferred_from_links():
    assert intended_pairs(physical())[-4:] == (
        ("A1", "rA"), ("A2", "rA"), ("B1", "rB"), ("B2", "rB")
    )


def test_idle_calibration_wrapper_is_normalized_without_mutating_input():
    record = {"calibrated_cell": {"physical": physical(), "request": {}}}
    nominal = normalize_nominal(record)
    assert set(nominal["operating_points"]["idle_off"]["ej_ghz"]) == {
        "A1", "A2", "C", "B1", "B2"
    }
    assert nominal["operating_points"]["idle_off"]["source"].startswith("derived")
    assert "operating_points" not in record["calibrated_cell"]


@pytest.mark.parametrize("value", [0.0, 1.0, -0.1, 1.1])
def test_coupler_own_override_must_be_open_unit_interval(tmp_path, value):
    source = tmp_path / "input.json"
    source.write_text("{}")
    with pytest.raises(ValueError, match="coupler-own"):
        run(source, tmp_path / "out", [0.1], "all", value)
