import pytest

from wroclaw_lidar.experiments import VARIANTS, select


def test_select_ignores_repeat_even_if_best() -> None:
    runs = [
        dict(variant=k, run=str(i), date=i, miou=i / 10, hardware="fixture")
        for i, k in enumerate((*VARIANTS, "randlanet"))
    ]
    result = select(runs[::-1])
    assert result["winner"] == "4"
    assert result["repeat_difference"] == 0.5
    with pytest.raises(ValueError):
        select(runs[:-1])
    with pytest.raises(ValueError):
        select([*runs[:-1], runs[0]])
