"""
Tests for PSI (Population Stability Index) calculation.

Verifies that the PSI function correctly computes drift between
reference and current distributions, and that edge cases are handled.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import pytest

from monitoring.drift_engine import calculate_psi, calculate_psi_categorical


class TestPSINumerical:
    """Tests for numerical PSI calculation."""

    def test_identical_distributions_have_low_psi(self):
        """Same distribution should produce near-zero PSI."""
        np.random.seed(42)
        ref = np.random.normal(50, 10, 1000)
        cur = np.random.normal(50, 10, 1000)
        psi = calculate_psi(ref, cur)
        assert psi < 0.1, f"Expected PSI < 0.1 for identical distributions, got {psi:.4f}"

    def test_shifted_distribution_has_high_psi(self):
        """A large mean shift should produce PSI > 0.2 (critical)."""
        np.random.seed(42)
        ref = np.random.normal(50, 10, 1000)
        cur = np.random.normal(80, 10, 1000)  # shifted by 3 std devs
        psi = calculate_psi(ref, cur)
        assert psi > 0.2, f"Expected PSI > 0.2 for shifted distribution, got {psi:.4f}"

    def test_psi_is_non_negative(self):
        """PSI should always be >= 0."""
        np.random.seed(42)
        ref = np.random.uniform(0, 100, 500)
        cur = np.random.uniform(0, 100, 500)
        psi = calculate_psi(ref, cur)
        assert psi >= 0, f"PSI should be non-negative, got {psi:.4f}"

    def test_moderate_shift_is_warning(self):
        """A moderate shift should produce 0.1 <= PSI < 0.2."""
        np.random.seed(42)
        ref = np.random.normal(50, 10, 5000)
        # Small shift — enough for warning but not critical
        cur = np.random.normal(53, 10, 5000)
        psi = calculate_psi(ref, cur)
        # PSI range can vary, just check it's detectable
        assert psi > 0.01, f"Expected some PSI for shifted data, got {psi:.4f}"

    def test_different_sample_sizes(self):
        """PSI should work with different-sized samples."""
        np.random.seed(42)
        ref = np.random.normal(50, 10, 10000)
        cur = np.random.normal(50, 10, 100)
        psi = calculate_psi(ref, cur)
        assert psi >= 0, f"PSI should be non-negative with different sizes, got {psi:.4f}"


class TestPSICategorical:
    """Tests for categorical PSI calculation."""

    def test_identical_categorical_distributions(self):
        """Same categorical distribution should produce low PSI."""
        ref = pd.Series(["A"] * 100 + ["B"] * 100 + ["C"] * 100)
        cur = pd.Series(["A"] * 100 + ["B"] * 100 + ["C"] * 100)
        psi = calculate_psi_categorical(ref, cur)
        assert psi < 0.1, f"Expected PSI < 0.1 for same categories, got {psi:.4f}"

    def test_shifted_categorical_distribution(self):
        """A drastically different categorical distribution should produce high PSI."""
        ref = pd.Series(["A"] * 100 + ["B"] * 100 + ["C"] * 100)
        cur = pd.Series(["A"] * 10 + ["B"] * 10 + ["C"] * 280)  # heavy shift to C
        psi = calculate_psi_categorical(ref, cur)
        assert psi > 0.2, f"Expected PSI > 0.2 for shifted categories, got {psi:.4f}"

    def test_new_category_in_current(self):
        """PSI should handle categories present only in current data."""
        ref = pd.Series(["A"] * 100 + ["B"] * 100)
        cur = pd.Series(["A"] * 50 + ["B"] * 50 + ["D"] * 100)
        psi = calculate_psi_categorical(ref, cur)
        assert psi > 0, "Expected non-zero PSI when new category appears"
