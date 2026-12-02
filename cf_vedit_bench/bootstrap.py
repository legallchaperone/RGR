"""Paired scene-group bootstrap for confidence intervals and method deltas."""

import random

__all__ = [
    "DEFAULT_ALPHA",
    "DEFAULT_RESAMPLES",
    "DEFAULT_SEED",
    "BootstrapError",
    "bootstrap_mean_ci",
    "paired_delta_ci",
    "weighted_track_ci",
]


class BootstrapError(ValueError):
    """Raised when a resampling request is not answerable as asked."""


DEFAULT_RESAMPLES = 10000
DEFAULT_SEED = 20260725
DEFAULT_ALPHA = 0.05


def _mean(values):
    return sum(values) / len(values)


def _percentile(sorted_values, fraction):
    """Linear-interpolated percentile; ``fraction`` in [0, 1]."""
    if not sorted_values:
        raise BootstrapError("no bootstrap samples")
    if len(sorted_values) == 1:
        return sorted_values[0]
    position = fraction * (len(sorted_values) - 1)
    low = int(position)
    high = min(low + 1, len(sorted_values) - 1)
    weight = position - low
    return sorted_values[low] * (1 - weight) + sorted_values[high] * weight


def _ordered_units(values_by_unit, label):
    if not values_by_unit:
        raise BootstrapError(f"{label} has no units to resample")
    # Sorted so a given seed reproduces the same draw regardless of dict order.
    return sorted(values_by_unit)


def _draw(rng, units):
    return [units[rng.randrange(len(units))] for _ in range(len(units))]


def _result(point, samples, alpha, units, resamples, seed, extra=None):
    samples = sorted(samples)
    result = {
        "point": point,
        "ci_low": _percentile(samples, alpha / 2),
        "ci_high": _percentile(samples, 1 - alpha / 2),
        "n_units": len(units),
        "resamples": resamples,
        "seed": seed,
        "alpha": alpha,
    }
    if extra:
        result.update(extra)
    return result


def bootstrap_mean_ci(
    values_by_unit,
    *,
    resamples=DEFAULT_RESAMPLES,
    seed=DEFAULT_SEED,
    alpha=DEFAULT_ALPHA,
    label="values",
):
    """Percentile CI for the macro mean over scene groups."""
    units = _ordered_units(values_by_unit, label)
    point = _mean([values_by_unit[unit] for unit in units])
    if len(units) == 1:
        return _result(point, [point], alpha, units, resamples, seed, {"degenerate": True})
    rng = random.Random(seed)
    samples = [
        _mean([values_by_unit[unit] for unit in _draw(rng, units)])
        for _ in range(resamples)
    ]
    return _result(point, samples, alpha, units, resamples, seed, {"degenerate": False})


def paired_delta_ci(
    left_by_unit,
    right_by_unit,
    *,
    resamples=DEFAULT_RESAMPLES,
    seed=DEFAULT_SEED,
    alpha=DEFAULT_ALPHA,
):
    """CI for ``mean(left) - mean(right)``, resampling both on the SAME units."""
    left_units = set(left_by_unit)
    right_units = set(right_by_unit)
    if left_units != right_units:
        missing = sorted(left_units ^ right_units)
        raise BootstrapError(f"paired delta needs identical units; differ on {missing}")
    units = _ordered_units(left_by_unit, "paired delta")
    point = _mean([left_by_unit[u] for u in units]) - _mean([right_by_unit[u] for u in units])
    if len(units) == 1:
        return _result(point, [point], alpha, units, resamples, seed, {"degenerate": True})
    rng = random.Random(seed)
    samples = []
    for _ in range(resamples):
        drawn = _draw(rng, units)
        samples.append(
            _mean([left_by_unit[u] for u in drawn]) - _mean([right_by_unit[u] for u in drawn])
        )
    fraction_below = sum(1 for value in samples if value <= 0) / len(samples)
    return _result(
        point,
        samples,
        alpha,
        units,
        resamples,
        seed,
        {"degenerate": False, "fraction_at_or_below_zero": fraction_below},
    )


def weighted_track_ci(
    tracks,
    weights,
    *,
    resamples=DEFAULT_RESAMPLES,
    seed=DEFAULT_SEED,
    alpha=DEFAULT_ALPHA,
):
    """CI for a fixed-weight combination of tracks with disjoint unit sets."""
    if not tracks:
        raise BootstrapError("no tracks to combine")
    if set(tracks) != set(weights):
        raise BootstrapError("every track needs exactly one weight")
    total_weight = sum(weights.values())
    if abs(total_weight - 1.0) > 1e-9:
        raise BootstrapError(f"track weights must sum to 1.0, got {total_weight}")

    ordered = sorted(tracks)
    units_by_track = {name: _ordered_units(tracks[name], name) for name in ordered}
    point = sum(
        weights[name] * _mean([tracks[name][unit] for unit in units_by_track[name]])
        for name in ordered
    )
    rng = random.Random(seed)
    samples = []
    for _ in range(resamples):
        total = 0.0
        for name in ordered:
            drawn = _draw(rng, units_by_track[name])
            total += weights[name] * _mean([tracks[name][unit] for unit in drawn])
        samples.append(total)
    result = _result(
        point,
        samples,
        alpha,
        [unit for name in ordered for unit in units_by_track[name]],
        resamples,
        seed,
        {"weights": dict(weights)},
    )
    result["n_units_by_track"] = {name: len(units_by_track[name]) for name in ordered}
    return result
