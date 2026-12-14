"""Import boundary checks and finite-time interpretation of long RF runs."""
from pathlib import Path
import sys
import pytest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from merge_external_research2 import safe_relative, labels, rf_labels


@pytest.mark.parametrize('name', ['../file', '/absolute', 'V19/../../file', 'C:/file', 'V19\\file', ''])
def test_source_paths_cannot_escape_repository(name):
    with pytest.raises(ValueError):
        safe_relative(name)


def test_long_run_can_be_observed_at_earlier_time_without_changing_denominator():
    rows = [dict(id=0, status=0, exit_rf=5000), dict(id=1, status=1, exit_rf=10000),
            dict(id=2, status=2, exit_rf=0), dict(id=3, status=0, exit_rf=7000)]
    np.testing.assert_array_equal(rf_labels(rows, 4, 5000), [False, True, False, True])


def test_unknown_is_not_silently_counted_as_loss():
    with pytest.raises(ValueError):
        rf_labels([dict(id=0, status=3, exit_rf=0)], 1, 1000)
    with pytest.raises(ValueError):
        rf_labels([dict(id=0, status=1, exit_rf=999)], 1, 1000)


def test_missing_or_duplicate_start_is_detected():
    with pytest.raises(ValueError):
        labels([dict(id=0, retained=1), dict(id=0, retained=0)], 'retained', 2)
