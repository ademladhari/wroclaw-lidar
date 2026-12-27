import pytest

from wroclaw_lidar.reproduce import verify


def test_replay_checks_distribution_even_for_equal_score() -> None:
    record = dict(confusion=[[4, 0], [0, 2]], iou=[1.0, 1.0], miou=1.0)
    verify(record, record)
    with pytest.raises(AssertionError):
        verify(dict(record, confusion=[[2, 0], [0, 4]]), record)
