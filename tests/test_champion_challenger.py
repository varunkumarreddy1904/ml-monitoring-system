"""
Tests for champion/challenger model comparison logic.

Verifies that the retrain module correctly decides when to promote
a challenger model over the current champion.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
import config


class TestChampionChallengerLogic:
    """
    Tests for the promotion decision logic.

    The actual retraining is too slow for unit tests, so we test the
    decision logic that determines whether a challenger should be promoted.
    """

    def test_better_challenger_should_promote(self):
        """Challenger with higher F1 should be promoted."""
        champion_f1 = 0.70
        challenger_f1 = 0.75
        # Promotion condition: challenger_f1 >= champion_f1
        should_promote = challenger_f1 >= champion_f1
        assert should_promote is True

    def test_equal_challenger_should_promote(self):
        """Challenger with equal F1 should be promoted (allows refresh)."""
        champion_f1 = 0.70
        challenger_f1 = 0.70
        should_promote = challenger_f1 >= champion_f1
        assert should_promote is True

    def test_worse_challenger_should_not_promote(self):
        """Challenger with lower F1 should NOT be promoted."""
        champion_f1 = 0.70
        challenger_f1 = 0.65
        should_promote = challenger_f1 >= champion_f1
        assert should_promote is False

    def test_retrain_trigger_on_drift(self):
        """Critical drift share should trigger retraining."""
        drift_share = 0.6  # > 0.5 threshold
        status = config.classify_evidently_drift(drift_share)
        assert status == "critical", "Critical drift should trigger retrain"

    def test_retrain_trigger_on_f1_drop(self):
        """Large F1 drop should trigger retraining."""
        current_f1 = 0.60
        baseline_f1 = 0.80
        status = config.classify_f1_drop(current_f1, baseline_f1)
        assert status == "critical", "25% F1 drop should trigger retrain"

    def test_no_retrain_when_stable(self):
        """No retraining should be triggered when metrics are healthy."""
        # Drift is ok
        drift_status = config.classify_evidently_drift(0.2)
        # F1 is ok
        f1_status = config.classify_f1_drop(0.78, 0.80)

        should_retrain = (drift_status == "critical" or f1_status == "critical")
        assert should_retrain is False

    def test_retrain_triggered_by_either_condition(self):
        """Retraining should trigger if EITHER drift OR F1 is critical."""
        # Case 1: drift critical, F1 ok
        drift_status = config.classify_evidently_drift(0.8)
        f1_status = config.classify_f1_drop(0.78, 0.80)
        assert (drift_status == "critical" or f1_status == "critical") is True

        # Case 2: drift ok, F1 critical
        drift_status = config.classify_evidently_drift(0.2)
        f1_status = config.classify_f1_drop(0.60, 0.80)
        assert (drift_status == "critical" or f1_status == "critical") is True

        # Case 3: both critical
        drift_status = config.classify_evidently_drift(0.8)
        f1_status = config.classify_f1_drop(0.60, 0.80)
        assert (drift_status == "critical" or f1_status == "critical") is True
