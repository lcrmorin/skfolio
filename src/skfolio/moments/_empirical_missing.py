"""Pairwise weighted empirical moments for missing and structurally inactive assets."""

# Copyright (c) 2023-2026
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from skfolio.moments._empirical import _EmpiricalSummary, _RollingWindow
from skfolio.typing import BoolArray, FloatArray, IntArray


@dataclass
class _MaskedSummary:
    """Per-asset or pairwise centered moments since each asset's last exit."""

    origin: FloatArray
    mean: FloatArray
    scatter: FloatArray | None
    mass: FloatArray
    squared_mass: FloatArray
    counts: IntArray
    active: BoolArray
    reset_at: IntArray
    scale: float

    @classmethod
    def empty(cls, n_assets: int, *, covariance: bool) -> _MaskedSummary:
        """Create empty moments with a fixed set of asset slots."""
        shape = (n_assets, n_assets) if covariance else (n_assets,)
        return cls(
            np.zeros(n_assets),
            np.zeros(shape),
            np.zeros(shape) if covariance else None,
            np.zeros(shape),
            np.zeros(shape),
            np.zeros(shape, dtype=int),
            np.ones(n_assets, dtype=bool),
            np.zeros(n_assets, dtype=int),
            1.0,
        )

    @classmethod
    def from_dense(cls, state: _EmpiricalSummary) -> _MaskedSummary:
        """Preserve complete-data history when the first missing observation arrives."""
        result = cls.empty(len(state.mean), covariance=state.scatter is not None)
        result.origin = state.origin.copy()
        result.mean[:] = (
            state.mean[:, None] if state.scatter is not None else state.mean
        )
        if state.scatter is not None:
            result.scatter = state.scatter.copy()
        result.mass[:] = state.mass
        result.squared_mass[:] = state.squared_mass
        result.counts[:] = state.n_positive
        result.scale = state.scale
        return result

    def copy(self) -> _MaskedSummary:
        """Copy mutable state so a rejected call cannot consume observations."""
        return _MaskedSummary(
            self.origin.copy(),
            self.mean.copy(),
            None if self.scatter is None else self.scatter.copy(),
            self.mass.copy(),
            self.squared_mass.copy(),
            self.counts.copy(),
            self.active.copy(),
            self.reset_at.copy(),
            self.scale,
        )

    def expanded(self, n_assets: int) -> _MaskedSummary:
        """Add empty slots while preserving old moments and membership history."""
        extra = n_assets - len(self.origin)
        result = self.copy()
        pads = ((0, extra), (0, extra)) if self.scatter is not None else (0, extra)
        result.origin = np.pad(self.origin, (0, extra))
        result.mean = np.pad(self.mean, pads)
        result.mass = np.pad(self.mass, pads)
        result.squared_mass = np.pad(self.squared_mass, pads)
        result.counts = np.pad(self.counts, pads)
        result.active = np.pad(self.active, (0, extra), constant_values=True)
        result.reset_at = np.pad(self.reset_at, (0, extra))
        if self.scatter is not None:
            result.scatter = np.pad(self.scatter, pads)
        return result

    def rescale(self, scale: float) -> None:
        """Change the common weight scale without changing relative masses."""
        ratio = self.scale / scale
        self.mass *= ratio
        self.squared_mass *= ratio**2
        if self.scatter is not None:
            self.scatter *= ratio
        self.scale = scale

    def set_active(self, active: BoolArray, *, index: int) -> None:
        """Discard departed assets' history; returning assets start from zero."""
        inactive = ~active
        if self.scatter is not None:
            affected = inactive[:, None] | inactive[None, :]
            self.scatter[affected] = 0
        else:
            affected = inactive
        for values in (self.mass, self.squared_mass, self.counts, self.mean):
            values[affected] = 0
        self.origin[inactive] = 0
        self.reset_at[inactive] = index + 1
        self.active[:] = active

    def observe(
        self, row: FloatArray, weight: float, *, index: int, subtract: bool = False
    ) -> bool:
        """Apply one weighted Welford update/downdate, flagging cancellation."""
        if weight <= 0:
            return False
        valid = np.isfinite(row) & (index >= self.reset_at)
        counts = np.diag(self.counts) if self.scatter is not None else self.counts
        if not subtract:
            first = valid & (counts == 0)
            self.origin[first] = row[first]
        shifted = np.where(valid, row - self.origin, 0.0)
        mask = valid[:, None] & valid[None, :] if self.scatter is not None else valid
        values = shifted[:, None] if self.scatter is not None else shifted
        sign = -1 if subtract else 1
        w = weight / self.scale
        previous_mass = self.mass.copy()
        new_mass = self.mass + sign * w * mask
        new_counts = self.counts + sign * mask
        good = mask & (new_counts > 0) & (new_mass > 0)
        delta = values - self.mean
        ratio = np.divide(sign * w, new_mass, out=np.zeros_like(new_mass), where=good)
        new_mean = self.mean + np.where(good, ratio * delta, 0.0)
        if self.scatter is not None:
            second_delta = shifted[None, :] - new_mean.T
            self.scatter += np.where(mask, sign * w * delta * second_delta, 0.0)
        self.mean = new_mean
        self.mass = new_mass
        self.squared_mass += sign * w**2 * mask
        self.counts = new_counts
        empty = mask & ((new_counts <= 0) | (new_mass <= 0))
        for array in (self.mass, self.squared_mass, self.mean):
            array[empty] = 0
        if self.scatter is not None:
            self.scatter[empty] = 0
        # All zero-count entries have exact zero accumulators, not subtractive noise.
        self.squared_mass = np.maximum(self.squared_mass, 0.0)
        return bool(
            subtract
            and np.any(mask & (new_counts > 0) & (new_mass <= 1e-10 * previous_mass))
        )

    def outputs(
        self, *, ddof: int = 0, assume_centered: bool = False
    ) -> tuple[FloatArray, FloatArray | None]:
        """Return marginal means and pairwise covariance with explicit warmup NaNs."""
        diagonal_counts = (
            np.diag(self.counts) if self.scatter is not None else self.counts
        )
        diagonal_mean = np.diag(self.mean) if self.scatter is not None else self.mean
        location = self.origin + diagonal_mean
        location = np.where(self.active & (diagonal_counts > 0), location, np.nan)
        if self.scatter is None:
            return location, None
        denominator = self.mass - ddof * np.divide(
            self.squared_mass,
            self.mass,
            out=np.zeros_like(self.mass),
            where=self.mass > 0,
        )
        minimum = 1 if assume_centered else 2
        valid = (self.counts >= minimum) & (
            denominator > self.counts * np.finfo(float).eps * self.mass
        )
        valid &= self.active[:, None] & self.active[None, :]
        second = self.scatter.copy()
        if assume_centered:
            pair_mean = self.mean + self.origin[:, None]
            second += self.mass * pair_mean * pair_mean.T
        covariance = np.divide(
            second, denominator, out=np.full_like(second, np.nan), where=valid
        )
        if assume_centered:
            location = np.where(self.active & (diagonal_counts > 0), 0.0, np.nan)
        return location, covariance


def _advance_masked(
    X: FloatArray,
    weights: FloatArray,
    *,
    active_mask: BoolArray | None,
    previous: _MaskedSummary | None,
    dense: _EmpiricalSummary | None,
    window: _RollingWindow | None,
    window_size: int | None,
    n_seen: int,
    since_refresh: int,
    covariance: bool,
) -> tuple[_MaskedSummary, FloatArray, int]:
    """Stage missing-data updates and rebuild rolling moments after cancellation."""
    if previous is not None:
        state = previous.copy()
    elif dense is not None:
        state = _MaskedSummary.from_dense(dense)
    else:
        state = _MaskedSummary.empty(X.shape[1], covariance=covariance)
        state.scale = float(np.max(weights)) or 1.0
    state.rescale(max(state.scale, float(np.max(weights))))
    active = np.ones(X.shape, dtype=bool) if active_mask is None else active_mask
    data = np.where(active, X, np.nan)
    history = np.empty((0, X.shape[1])) if window is None else window.array()
    historical_weights = np.empty(0) if window is None else window.weight_array()
    rebuild = False
    for i, (row, weight, current_active) in enumerate(
        zip(data, weights, active, strict=True)
    ):
        index = n_seen + i
        if window_size is not None and len(history) + i >= window_size:
            position = len(history) + i - window_size
            old_row = (
                history[position]
                if position < len(history)
                else data[position - len(history)]
            )
            old_weight = (
                historical_weights[position]
                if position < len(history)
                else weights[position - len(history)]
            )
            rebuild |= state.observe(
                old_row, float(old_weight), index=index - window_size, subtract=True
            )
        state.set_active(current_active, index=index)  # ty: ignore[invalid-argument-type]
        state.observe(row, float(weight), index=index)
    since_refresh += len(X)
    if window_size is not None and (rebuild or since_refresh >= window_size):
        retained = np.concatenate((history, data))[-window_size:]
        w = np.concatenate((historical_weights, weights))[-window_size:]
        indices = np.arange(n_seen + len(X) - len(retained), n_seen + len(X))
        retained = np.where(indices[:, None] >= state.reset_at, retained, np.nan)
        refreshed = _MaskedSummary.empty(X.shape[1], covariance=covariance)
        refreshed.scale = float(np.max(w)) or 1.0
        for row, weight, index in zip(retained, w, indices, strict=True):
            refreshed.observe(row, float(weight), index=int(index))
        refreshed.active = state.active.copy()
        refreshed.reset_at = state.reset_at.copy()
        state = refreshed
        since_refresh = 0
    return state, data, since_refresh
