"""Train-only, history-only reliability (Q) and state (T) descriptors."""
from __future__ import annotations

import numpy as np


WINDOW = 256
Q_NAMES = (
    "valid_fraction_256", "valid_fraction_64", "valid_fraction_16",
    "trailing_missing_fraction_256", "longest_missing_fraction_256",
    "last_observation_spacing_fraction_256",
)
T_NAMES = (
    "mean_16_minus_64_over_sref", "mean_64_minus_256_over_sref",
    "slope_64_times_64_over_sref", "std_16_over_sref_minus_1",
    "std_64_over_sref_minus_1", "last_minus_median_256_over_sref",
)


def _normalize_inputs(xraw, xm, station_scale):
    raw = np.asarray(xraw, dtype=np.float64)
    observed = np.asarray(xm)
    if raw.ndim != 3 or raw.shape != observed.shape or raw.shape[-1] != WINDOW:
        raise ValueError("xraw/xm must have identical [windows, variables, 256] shapes")
    if observed.dtype != np.bool_:
        raise ValueError("xm must be a boolean observed-history mask")
    if not np.isfinite(raw[observed]).all():
        raise FloatingPointError("an observed history value is nonfinite")
    scale = np.asarray(station_scale, dtype=np.float64)
    if scale.shape == (raw.shape[1],):
        scale = np.broadcast_to(scale, raw.shape[:2])
    if scale.shape != raw.shape[:2] or not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError("station_scale must be positive finite [windows, variables] or [variables]")
    return raw, observed, scale


def compute_descriptors(xraw, xm, station_scale):
    """Return Q, clipped raw T, T validity flags and fixed diagnostic counts.

    Only the supplied historical xraw/xm and train-fitted station scales are read.
    ``station_scale`` is expected to be the existing train-only scale for each
    station-window/variable pair (for this project: ``stats[:, 1, :]``).
    """
    raw, observed, station_scale = _normalize_inputs(xraw, xm, station_scale)
    n_windows, n_variables, _ = raw.shape
    q = np.zeros((n_windows, n_variables, 6), dtype=np.float32)
    t_raw = np.zeros_like(q)
    t_valid = np.zeros_like(q, dtype=bool)
    no_history = single_observation = no_change_window = 0

    for row in range(n_windows):
        for variable in range(n_variables):
            mask = observed[row, variable]
            values = raw[row, variable]
            positions = np.flatnonzero(mask)
            count = positions.size
            for feature, width in enumerate((256, 64, 16)):
                q[row, variable, feature] = float(mask[-width:].mean())
            if count:
                trailing = WINDOW - 1 - int(positions[-1])
                gaps = np.diff(np.concatenate((np.array([-1]), positions, np.array([WINDOW - 1])))) - 1
                longest_gap = int(gaps.max(initial=0))
            else:
                no_history += 1
                trailing, longest_gap = WINDOW, WINDOW
            spacing = int(positions[-1] - positions[-2]) if count >= 2 else WINDOW
            if count < 2:
                single_observation += 1
            q[row, variable, 3:] = (trailing / WINDOW, longest_gap / WINDOW, spacing / WINDOW)

            valid_16 = values[-16:][mask[-16:]]
            valid_64 = values[-64:][mask[-64:]]
            valid_256 = values[mask]
            mean_16 = float(valid_16.mean()) if valid_16.size else None
            mean_64 = float(valid_64.mean()) if valid_64.size else None
            mean_256 = float(valid_256.mean()) if valid_256.size else None
            std_16 = float(valid_16.std(ddof=0)) if valid_16.size >= 2 else None
            std_64 = float(valid_64.std(ddof=0)) if valid_64.size >= 2 else None
            std_256 = float(valid_256.std(ddof=0)) if valid_256.size >= 2 else 0.0
            s_ref = max(std_256, 0.01 * float(station_scale[row, variable]))

            if mean_16 is not None and mean_64 is not None:
                t_raw[row, variable, 0] = (mean_16 - mean_64) / s_ref
                t_valid[row, variable, 0] = True
            if mean_64 is not None and mean_256 is not None:
                t_raw[row, variable, 1] = (mean_64 - mean_256) / s_ref
                t_valid[row, variable, 1] = True
            if valid_64.size >= 2:
                times = np.flatnonzero(mask[-64:]).astype(np.float64)
                centered_times = times - times.mean()
                slope = float(np.dot(centered_times, valid_64 - valid_64.mean()) / np.dot(centered_times, centered_times))
                t_raw[row, variable, 2] = slope * 64.0 / s_ref
                t_valid[row, variable, 2] = True
            else:
                no_change_window += 1
            if std_16 is not None:
                t_raw[row, variable, 3] = std_16 / s_ref - 1.0
                t_valid[row, variable, 3] = True
            if std_64 is not None:
                t_raw[row, variable, 4] = std_64 / s_ref - 1.0
                t_valid[row, variable, 4] = True
            if mean_256 is not None:
                t_raw[row, variable, 5] = (float(valid_256[-1]) - float(np.median(valid_256))) / s_ref
                t_valid[row, variable, 5] = True

    # The raw continuous values are bounded before train-only standardization.
    np.clip(t_raw, -5.0, 5.0, out=t_raw)
    return {
        "Q": q,
        "T_raw": t_raw,
        "T_valid": t_valid,
        "metadata": {
            "version": "qt_v1",
            "q_names": list(Q_NAMES),
            "t_names": list(T_NAMES),
            "window": WINDOW,
            "standard_deviation_ddof": 0,
            "no_history_series": no_history,
            "fewer_than_two_observations_series": single_observation,
            "insufficient_recent_64_for_change_series": no_change_window,
        },
    }


def fit_t_normalizer(t_raw, t_valid, *, std_floor=1e-6):
    """Fit per-feature mean/std using only computable training descriptors."""
    values = np.asarray(t_raw, dtype=np.float64)
    valid = np.asarray(t_valid)
    if values.ndim != 3 or values.shape[-1] != len(T_NAMES) or values.shape != valid.shape:
        raise ValueError("T arrays must have identical [windows, variables, 6] shapes")
    if valid.dtype != np.bool_:
        raise ValueError("T validity flags must be boolean")
    if not np.isfinite(values[valid]).all():
        raise FloatingPointError("a computable training T descriptor is nonfinite")
    if std_floor <= 0:
        raise ValueError("std_floor must be positive")
    mean = np.zeros(6, dtype=np.float64)
    std = np.ones(6, dtype=np.float64)
    count = np.zeros(6, dtype=np.int64)
    for feature in range(6):
        fit_values = values[..., feature][valid[..., feature]]
        count[feature] = fit_values.size
        if fit_values.size:
            mean[feature] = fit_values.mean()
            fitted_std = fit_values.std(ddof=0)
            std[feature] = fitted_std if fitted_std >= std_floor else 1.0
    return {"version": "t_normalizer_v1", "mean": mean, "std": std, "fit_count": count,
            "std_floor": float(std_floor), "feature_names": list(T_NAMES)}


def apply_t_normalizer(t_raw, t_valid, normalizer):
    """Apply an immutable train-fitted transform; unavailable values stay zero."""
    values = np.asarray(t_raw, dtype=np.float64)
    valid = np.asarray(t_valid)
    mean = np.asarray(normalizer["mean"], dtype=np.float64)
    std = np.asarray(normalizer["std"], dtype=np.float64)
    if values.ndim != 3 or values.shape[-1] != 6 or values.shape != valid.shape:
        raise ValueError("T arrays must have identical [windows, variables, 6] shapes")
    if valid.dtype != np.bool_ or mean.shape != (6,) or std.shape != (6,):
        raise ValueError("invalid T mask or normalizer shape")
    if not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std <= 0):
        raise ValueError("normalizer must be finite with positive standard deviations")
    if not np.isfinite(values[valid]).all():
        raise FloatingPointError("a computable T descriptor is nonfinite")
    standardized = np.zeros_like(values, dtype=np.float32)
    for feature in range(6):
        available = valid[..., feature]
        standardized[..., feature][available] = np.clip(
            (values[..., feature][available] - mean[feature]) / std[feature], -5.0, 5.0,
        ).astype(np.float32)
    return standardized
