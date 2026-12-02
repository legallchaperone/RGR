"""Ordinal 0-4 rubric: levels, normalization, consensus, and rater agreement."""

from statistics import median

__all__ = [
    "ADJUDICATION_SPREAD",
    "LEVELS",
    "LEVEL_ANCHORS",
    "MAX_LEVEL",
    "ORDINAL_AGREEMENT_THRESHOLD",
    "RubricError",
    "anchor_block",
    "exact_agreement",
    "icc_2k",
    "mean_absolute_error",
    "needs_adjudication",
    "normalize",
    "normalize_scores",
    "ordinal_consensus",
    "pairwise_agreement",
    "quadratic_weighted_kappa",
    "spread",
    "validate_level",
    "within_one",
]


class RubricError(ValueError):
    """Raised on a value that is not a valid rubric level."""


LEVELS = (0, 1, 2, 3, 4)
MAX_LEVEL = LEVELS[-1]

# Anchors are contract text; a change here must come with a PROMPT_VERSION bump.
LEVEL_ANCHORS = {
    0: "not met at all; the factual event is still present, or the edit is wrong",
    1: "a weak attempt, but essentially not met",
    2: "partially met; obvious residue or a physical error remains",
    3: "largely met; only slight residue",
    4: "fully and clearly met",
}

ORDINAL_AGREEMENT_THRESHOLD = 0.85

ADJUDICATION_SPREAD = 3


def anchor_block(indent=""):
    return "\n".join(f"{indent}{level} = {LEVEL_ANCHORS[level]}" for level in LEVELS)


def validate_level(value, label):
    """Return ``value`` as an int level, or raise."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise RubricError(f"{label} must be an integer 0-{MAX_LEVEL}")
    if value not in LEVELS:
        raise RubricError(f"{label} must be within 0-{MAX_LEVEL}")
    return value


def normalize(value, label="score"):
    """Map one level onto [0, 1]."""
    return validate_level(value, label) / MAX_LEVEL


def normalize_scores(scores, label="scores"):
    """Mean of an item->level mapping, normalized to [0, 1]."""
    if not scores:
        raise RubricError(f"{label} is empty; an axis with no items has no score")
    total = sum(validate_level(value, f"{label}[{key}]") for key, value in scores.items())
    return total / (len(scores) * MAX_LEVEL)


def ordinal_consensus(values, label="item"):
    """Median across raters."""
    values = list(values)
    if not values:
        raise RubricError(f"no rater values for {label}")
    if len(values) % 2 == 0:
        raise RubricError(
            f"ordinal consensus for {label} needs an odd rater count, got {len(values)}"
        )
    for value in values:
        validate_level(value, label)
    return int(median(values))


def spread(values):
    values = list(values)
    if not values:
        raise RubricError("no rater values")
    return max(values) - min(values)


def needs_adjudication(values):
    return spread(values) >= ADJUDICATION_SPREAD


def _pairs(pairs):
    checked = []
    for left, right in pairs:
        checked.append((validate_level(left, "left"), validate_level(right, "right")))
    return checked


def pairwise_agreement(pairs):
    """Mean ``1 - |a-b|/4`` over rater pairs."""
    pairs = _pairs(pairs)
    if not pairs:
        return 0.0
    return sum(1 - abs(left - right) / MAX_LEVEL for left, right in pairs) / len(pairs)


def exact_agreement(pairs):
    pairs = _pairs(pairs)
    if not pairs:
        return 0.0
    return sum(1 for left, right in pairs if left == right) / len(pairs)


def within_one(pairs):
    pairs = _pairs(pairs)
    if not pairs:
        return 0.0
    return sum(1 for left, right in pairs if abs(left - right) <= 1) / len(pairs)


def mean_absolute_error(pairs):
    pairs = _pairs(pairs)
    if not pairs:
        return 0.0
    return sum(abs(left - right) for left, right in pairs) / len(pairs)


def quadratic_weighted_kappa(pairs):
    """Cohen's kappa with quadratic weights over the 5 levels."""
    pairs = _pairs(pairs)
    if not pairs:
        return 0.0
    total = len(pairs)
    size = len(LEVELS)
    denominator = (size - 1) ** 2
    observed = [[0] * size for _ in range(size)]
    left_marginal = [0] * size
    right_marginal = [0] * size
    for left, right in pairs:
        observed[left][right] += 1
        left_marginal[left] += 1
        right_marginal[right] += 1
    numerator = 0.0
    expectation = 0.0
    for i in range(size):
        for j in range(size):
            weight = ((i - j) ** 2) / denominator
            numerator += weight * observed[i][j] / total
            expectation += weight * (left_marginal[i] / total) * (right_marginal[j] / total)
    if expectation == 0:
        return 1.0 if numerator == 0 else 0.0
    return 1 - numerator / expectation


def icc_2k(ratings):
    """ICC(2,k): two-way random effects, absolute agreement, average measures."""
    rows = [list(row) for row in ratings]
    if len(rows) < 2:
        raise RubricError("ICC needs at least two targets")
    raters = len(rows[0])
    if raters < 2:
        raise RubricError("ICC needs at least two raters")
    if any(len(row) != raters for row in rows):
        raise RubricError("ICC needs the same rater count for every target")
    for row in rows:
        for value in row:
            validate_level(value, "rating")

    targets = len(rows)
    grand = sum(sum(row) for row in rows) / (targets * raters)
    row_means = [sum(row) / raters for row in rows]
    col_means = [sum(row[j] for row in rows) / targets for j in range(raters)]

    ss_rows = raters * sum((mean - grand) ** 2 for mean in row_means)
    ss_cols = targets * sum((mean - grand) ** 2 for mean in col_means)
    ss_total = sum((value - grand) ** 2 for row in rows for value in row)
    ss_error = ss_total - ss_rows - ss_cols

    ms_rows = ss_rows / (targets - 1)
    ms_cols = ss_cols / (raters - 1)
    ms_error = ss_error / ((targets - 1) * (raters - 1))

    denominator = ms_rows + (ms_cols - ms_error) / targets
    if denominator == 0:
        return 1.0 if ms_error == 0 else 0.0
    if denominator < 0:
        return 0.0
    return max(0.0, min(1.0, (ms_rows - ms_error) / denominator))
