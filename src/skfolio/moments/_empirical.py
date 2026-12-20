"""Bounded observation storage for incremental empirical moments."""

# Copyright (c) 2023-2026
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from skfolio.typing import FloatArray


class _RollingWindow:
    """Store a fixed number of observations without shifting the retained rows."""

    def __init__(self, capacity: int, n_assets: int) -> None:
        self.values = np.empty((capacity, n_assets))
        self.weights = np.empty(capacity)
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
        if start + n_expired <= capacity:
            return self.values[start : start + n_expired]
        indices = (start + np.arange(n_expired)) % capacity
        return self.values[indices]

    def append(self, X: FloatArray, sample_weight: FloatArray | None = None) -> None:
        """Copy new observations into the ring, retaining only the latest window.

        Parameters
        ----------
        X : ndarray of shape (n_observations, n_assets)
            New observations.

        sample_weight : ndarray or None
            Raw observation weights; None represents ones.
        """
        weights = np.ones(len(X)) if sample_weight is None else sample_weight
        capacity = len(self.values)
        if len(X) >= capacity:
            self.values[:] = X[-capacity:]
            self.weights[:] = weights[-capacity:]
            self.position = 0
            self.count = capacity
            return
        end = min(capacity, self.position + len(X))
        first = end - self.position
        self.values[self.position : end] = X[:first]
        self.weights[self.position : end] = weights[:first]
        if first < len(X):
            self.values[: len(X) - first] = X[first:]
            self.weights[: len(X) - first] = weights[first:]
        self.position = (self.position + len(X)) % capacity
        self.count = min(capacity, self.count + len(X))

    def array(self) -> FloatArray:
        """Return a chronological copy of the retained observations."""
        start = (self.position - self.count) % len(self.values)
        indices = (start + np.arange(self.count)) % len(self.values)
        return self.values[indices]

    def expanded(self, n_assets: int) -> _RollingWindow:
        """Copy retained history into a wider schema, marking new assets missing."""
        result = _RollingWindow(len(self.values), n_assets)
        values = self.array()
        values = np.pad(
            values, ((0, 0), (0, n_assets - values.shape[1])), constant_values=np.nan
        )
        result.append(values, self.weight_array())
        return result

    def weight_array(self) -> FloatArray:
        """Return observation weights in the same chronological order as array()."""
        start = (self.position - self.count) % len(self.values)
        indices = (start + np.arange(self.count)) % len(self.values)
        return self.weights[indices]

    def expired_weights(self, n_new: int) -> FloatArray:
        """Return raw weights for the rows displaced by the next block."""
        capacity = len(self.values)
        count = max(0, self.count + n_new - capacity)
        start = (self.position - self.count) % capacity
        if start + count <= capacity:
            return self.weights[start : start + count]
        return self.weights[(start + np.arange(count)) % capacity]


@dataclass
class _EmpiricalSummary:
    """Centered weighted moments in a shared origin and weight scale."""

    origin: FloatArray
    mean: FloatArray
    scatter: FloatArray | None
    mass: float
    squared_mass: float
    scale: float
    n_rows: int
    n_positive: int

    @classmethod
    def from_block(
        cls,
        X: FloatArray,
        weights: FloatArray | None,
        *,
        covariance: bool,
        origin: FloatArray | None = None,
        scale: float | None = None,
    ) -> _EmpiricalSummary:
        """Compute stable moments without normalizing incoming blocks independently."""
        n_rows = len(X)
        n_assets = X.shape[1]
        if weights is None:
            n_positive = n_rows
            scale = 1.0 if scale is None else scale
            w = None
            mass = n_rows / scale
            squared_mass = n_rows * (1.0 / scale) ** 2
        else:
            positive = weights > 0
            n_positive = int(np.count_nonzero(positive))
            if n_positive < n_rows:
                # Excluded rows never set the origin or enter arithmetic.
                X, weights = X[positive], weights[positive]
            if scale is None:
                scale = float(np.max(weights)) if n_positive else 1.0
            w = weights / scale
            mass = float(w.sum())
            squared_mass = float(w @ w)
        if origin is None:
            origin = X[0].copy() if n_positive else np.zeros(n_assets)
        if mass <= 0:
            mean = np.zeros(n_assets)
            scatter = np.zeros((n_assets, n_assets)) if covariance else None
        elif n_positive == 1:
            mean = X[0] - origin
            scatter = np.zeros((n_assets, n_assets)) if covariance else None
        else:
            shifted = X - origin
            mean = (
                (np.ones(n_positive) @ shifted) / n_positive
                if w is None
                else (w @ shifted) / mass
            )
            scatter = None
            if covariance:
                # Center in place in the owned scratch array, not the caller's data.
                shifted -= mean
                if w is not None:
                    shifted *= np.sqrt(w)[:, None]
                scatter = shifted.T @ shifted
                if w is None and scale != 1.0:
                    scatter /= scale
        return cls(origin, mean, scatter, mass, squared_mass, scale, n_rows, n_positive)

    def rescaled(self, scale: float) -> _EmpiricalSummary:
        """Rescale masses and scatter, keeping all relative observation weights."""
        if self.scale == scale:
            return self
        ratio = self.scale / scale
        return _EmpiricalSummary(
            self.origin,
            self.mean,
            None if self.scatter is None else self.scatter * ratio,
            self.mass * ratio,
            self.squared_mass * ratio**2,
            scale,
            self.n_rows,
            self.n_positive,
        )

    def add_row(
        self, row: FloatArray, weight: float, *, subtract: bool
    ) -> _EmpiricalSummary:
        """Apply one Welford update without constructing a zero scatter matrix."""
        sign = -1 if subtract else 1
        n_rows = self.n_rows + sign
        if weight == 0:
            return _EmpiricalSummary(
                self.origin,
                self.mean,
                self.scatter,
                self.mass,
                self.squared_mass,
                self.scale,
                n_rows,
                self.n_positive,
            )
        w = weight / self.scale
        mass = self.mass + sign * w
        n_positive = self.n_positive + sign
        squared_mass = max(0.0, self.squared_mass + sign * w * w)
        origin = self.origin
        if mass <= 0 or n_positive == 0:
            mean = np.zeros_like(self.mean)
            scatter = None if self.scatter is None else np.zeros_like(self.scatter)
            mass = squared_mass = 0.0
        elif self.mass == 0:
            origin = row.copy()
            mean = np.zeros_like(self.mean)
            scatter = None if self.scatter is None else np.zeros_like(self.scatter)
        else:
            delta = row - origin - self.mean
            mean = self.mean + (sign * w / mass) * delta
            scatter = (
                None
                if self.scatter is None
                else (
                    self.scatter
                    + (sign * w * self.mass / mass) * np.outer(delta, delta)
                )
            )
        return _EmpiricalSummary(
            origin, mean, scatter, mass, squared_mass, self.scale, n_rows, n_positive
        )

    def combine(
        self, other: _EmpiricalSummary, *, subtract: bool = False
    ) -> _EmpiricalSummary:
        """Merge or remove a block expressed with the same origin and scale."""
        sign = -1 if subtract else 1
        mass = self.mass + sign * other.mass
        count = self.n_positive + sign * other.n_positive
        if count == 0 or mass <= 0:
            mean = np.zeros_like(self.mean)
            scatter = None if self.scatter is None else np.zeros_like(self.scatter)
            mass = squared_mass = 0.0
        else:
            delta = other.mean - self.mean
            mean = self.mean + delta * (sign * other.mass / mass)
            scatter = None
            if self.scatter is not None and other.scatter is not None:
                scatter = (
                    self.scatter
                    + sign * other.scatter
                    + sign * np.outer(delta, delta) * (self.mass * other.mass / mass)
                )
            squared_mass = max(0.0, self.squared_mass + sign * other.squared_mass)
        return _EmpiricalSummary(
            self.origin,
            mean,
            scatter,
            mass,
            squared_mass,
            self.scale,
            self.n_rows + sign * other.n_rows,
            count,
        )


def _advance_summary(
    X: FloatArray,
    weights: FloatArray | None,
    *,
    previous: _EmpiricalSummary | None,
    window: _RollingWindow | None,
    window_size: int | None,
    since_refresh: int,
    covariance: bool,
    factors: bool = False,
    assume_centered: bool = False,
) -> tuple[_EmpiricalSummary, list[tuple[FloatArray, bool]], int, bool]:
    """Prepare moments and optional rank updates without mutating retained state."""
    rebuild = previous is None or (window_size is not None and len(X) >= window_size)
    refresh = window is not None and since_refresh + len(X) >= len(window.values)
    expired = None if window is None or rebuild else window.expired(len(X))
    old_weights = (
        None if window is None or expired is None else window.expired_weights(len(X))
    )
    if previous is not None and old_weights is not None and len(old_weights):
        removed_mass = float((old_weights / previous.scale).sum())
        # Avoid catastrophic cancellation when the departing block owns almost all mass.
        refresh = refresh or previous.mass - removed_mass <= 1e-10 * previous.mass
    if rebuild or refresh:
        data, w = X, weights
        if not rebuild and window is not None:
            data = np.concatenate((window.array(), X))
            w = np.concatenate(
                (window.weight_array(), np.ones(len(X)) if weights is None else weights)
            )
        if window_size is not None:
            data = data[-window_size:]
            w = None if w is None else w[-window_size:]
        return _EmpiricalSummary.from_block(data, w, covariance=covariance), [], 0, True

    if previous is None:
        raise RuntimeError("An incremental update requires existing moments.")
    scale = max(previous.scale, 1.0 if weights is None else float(np.max(weights)))
    state = previous.rescaled(scale)
    modifications: list[tuple[FloatArray, bool]] = []
    blocks = []
    if expired is not None and len(expired) and old_weights is not None:
        blocks.append((expired, old_weights, True))
    blocks.append((X, weights, False))
    for block, raw_weights, subtract in blocks:
        if len(block) == 1 and not factors:
            state = state.add_row(
                block[0],
                1.0 if raw_weights is None else float(raw_weights[0]),
                subtract=subtract,
            )
            continue
        incoming = _EmpiricalSummary.from_block(
            block, raw_weights, covariance=covariance, origin=state.origin, scale=scale
        )
        result = state.combine(incoming, subtract=subtract)
        if factors and incoming.mass > 0:
            if raw_weights is not None:
                positive = raw_weights > 0
                block, raw_weights = block[positive], raw_weights[positive]
            root_weights = np.sqrt(
                (1.0 if raw_weights is None else raw_weights) / scale
            )
            if assume_centered:
                vectors = block * (
                    root_weights if raw_weights is None else root_weights[:, None]
                )
            else:
                vectors = (block - state.origin - incoming.mean) * (
                    root_weights if raw_weights is None else root_weights[:, None]
                )
                if result.mass > 0:
                    delta = (incoming.mean - state.mean) * np.sqrt(
                        state.mass * incoming.mass / result.mass
                    )
                    modifications.append((delta, subtract))
            modifications.extend((row, subtract) for row in vectors if np.any(row))
        state = result
    return state, modifications, since_refresh + len(X), False
