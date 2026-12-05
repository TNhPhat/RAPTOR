"""Check that account queues partition frozen paper batches without overlap."""

import pytest

from scripts.run_paper_kaggle_queue import scheduled_batches


def test_three_account_schedule_covers_each_remaining_batch_once():
    schedules = [set(scheduled_batches(start, 71, 3)) for start in (10, 11, 12)]
    assert set.union(*schedules) == set(range(10, 72))
    assert all(a.isdisjoint(b) for i, a in enumerate(schedules) for b in schedules[i + 1 :])


@pytest.mark.parametrize("start,last,stride", [(0, 71, 3), (10, 9, 3), (10, 71, 0)])
def test_invalid_schedule_rejected(start, last, stride):
    with pytest.raises(ValueError, match="Invalid scheduled batch"):
        scheduled_batches(start, last, stride)
