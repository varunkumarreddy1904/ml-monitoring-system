"""
Tests for threshold classifiers in config.py.

Verifies that PSI, K-S, F1, and drift share thresholds correctly
classify metric values into 'ok', 'warning', or 'critical' status.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
import config


class TestPSIThresholds:
    """Tests for classify_psi()."""

    def test_low_psi_is_ok(self):
        assert config.classify_psi(0.05) == "ok"

    def test_zero_psi_is_ok(self):
        assert config.classify_psi(0.0) == "ok"

    def test_moderate_psi_is_warning(self):
        assert config.classify_psi(0.15) == "warning"

    def test_boundary_psi_ok_warning(self):
        """Exactly at PSI_OK boundary should be warning."""
        assert config.classify_psi(0.1) == "warning"

    def test_high_psi_is_critical(self):
        assert config.classify_psi(0.25) == "critical"

    def test_boundary_psi_warning_critical(self):
        """Exactly at PSI_WARNING boundary should be critical."""
        assert config.classify_psi(0.2) == "critical"


class TestKSThresholds:
    """Tests for classify_ks()."""

    def test_high_pvalue_is_ok(self):
        assert config.classify_ks(0.5) == "ok"

    def test_low_pvalue_is_critical(self):
        assert config.classify_ks(0.01) == "critical"

    def test_boundary_pvalue(self):
        """Exactly at alpha should be ok (not strictly less than)."""
        assert config.classify_ks(0.05) == "ok"

    def test_just_below_alpha_is_critical(self):
        assert config.classify_ks(0.049) == "critical"


class TestF1DropThresholds:
    """Tests for classify_f1_drop()."""

    def test_no_drop_is_ok(self):
        assert config.classify_f1_drop(0.80, 0.80) == "ok"

    def test_small_drop_is_ok(self):
        """5% drop should be ok (threshold is 10%)."""
        assert config.classify_f1_drop(0.76, 0.80) == "ok"

    def test_large_drop_is_critical(self):
        """15% drop should be critical."""
        assert config.classify_f1_drop(0.68, 0.80) == "critical"

    def test_boundary_drop(self):
        """Just under 10% drop should be ok."""
        # 0.721 / 0.80 = 9.875% drop — just under threshold
        assert config.classify_f1_drop(0.721, 0.80) == "ok"

    def test_zero_baseline_is_critical(self):
        """Zero baseline F1 should always be critical."""
        assert config.classify_f1_drop(0.5, 0.0) == "critical"

    def test_improvement_is_ok(self):
        """F1 improvement should be ok."""
        assert config.classify_f1_drop(0.85, 0.80) == "ok"


class TestEvidentlyDriftThresholds:
    """Tests for classify_evidently_drift()."""

    def test_low_drift_share_is_ok(self):
        assert config.classify_evidently_drift(0.2) == "ok"

    def test_high_drift_share_is_critical(self):
        assert config.classify_evidently_drift(0.7) == "critical"

    def test_boundary_drift_share(self):
        """Exactly 0.5 should be ok (threshold is >0.5, not >=)."""
        assert config.classify_evidently_drift(0.5) == "ok"

    def test_just_above_boundary_is_critical(self):
        assert config.classify_evidently_drift(0.51) == "critical"

    def test_zero_drift_is_ok(self):
        assert config.classify_evidently_drift(0.0) == "ok"

    def test_full_drift_is_critical(self):
        assert config.classify_evidently_drift(1.0) == "critical"
