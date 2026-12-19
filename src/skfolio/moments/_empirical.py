"""Bounded observation storage for incremental empirical moments."""

# Copyright (c) 2023-2026
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import numpy as np

from skfolio.typing import FloatArray


class _RollingWindow:
    """Store a fixed number of observations without shifting the retained rows."""

    def __init__(self, capacity: int, n_assets: int) -> None:
        self.values = np.empty((capacity, n_assets))
        self.count = 0
        self.position = 0

    def expired(self, n_new: int) -> FloatArray:
        """Return the oldest rows that a new block will displace.

        Parameters
        ----------
        n_new : int
            Number of incoming observations, less than the window capacity.

        Returns
        -------
        expired : ndarray
            Displaced observations in chronological order.
        """
        capacity = len(self.values)
        n_expired = max(0, self.count + n_new - capacity)
        start = (self.position - self.count) % capacity
        indices = (start + np.arange(n_expired)) % capacity
        return self.values[indices]

    def append(self, X: FloatArray) -> None:
        """Copy new observations into the ring, retaining only the latest window.

        Parameters
        ----------
        X : ndarray of shape (n_observations, n_assets)
            New observations.
        """
        capacity = len(self.values)
        if len(X) >= capacity:
            self.values[:] = X[-capacity:]
            self.position = 0
            self.count = capacity
            return
        end = min(capacity, self.position + len(X))
        first = end - self.position
        self.values[self.position : end] = X[:first]
        if first < len(X):
            self.values[: len(X) - first] = X[first:]
        self.position = (self.position + len(X)) % capacity
        self.count = min(capacity, self.count + len(X))

    def array(self) -> FloatArray:
        """Return a chronological copy of the retained observations."""
        start = (self.position - self.count) % len(self.values)
        indices = (start + np.arange(self.count)) % len(self.values)
        return self.values[indices]
