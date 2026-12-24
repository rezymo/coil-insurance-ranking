"""Small checks for the inputs and the fixed-capacity decision."""

import unittest

import numpy as np
from sklearn.base import clone

from src.study import candidates, metrics, shortlist


class StudyTests(unittest.TestCase):
    """Check edge cases without downloading any records."""

    def test_capacity(self):
        """Keep exact capacity on ties."""
        scores = np.ones(82)
        self.assertEqual(shortlist(scores).sum(), 10)
        np.testing.assert_array_equal(shortlist(scores), shortlist(scores))

    def test_perfect_ranking(self):
        """Return both positives in a two-record budget."""
        y = np.array([0] * 14 + [1, 1])
        self.assertEqual(metrics(y, y)["Hits"], 2)
        self.assertEqual(metrics(y, y)["Lift"], 8)

    def test_models(self):
        """Fit candidates with missing input and a constant column."""
        x = np.random.default_rng(5).normal(size=(100, 6))
        x[:, 0] = 1
        x[::5, 1] = np.nan
        for model in candidates().values():
            fitted = clone(model).fit(x, np.arange(100) % 2)
            np.testing.assert_allclose(fitted.predict_proba(x).sum(axis=1), 1)
