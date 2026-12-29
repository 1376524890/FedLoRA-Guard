"""Continuous factor-space diagnostics only. Never consumes evaluation scores."""
from __future__ import annotations

import math
import numpy as np


def bounds(length: float, cap: float, denominator: float) -> dict:
    """denominator = ||T - N0 - N1||, before the common 0.1 multiplier."""
    if not all(map(math.isfinite, (length, cap, denominator))) or (
            min(length, denominator) < 0 or cap <= 0):
        raise ValueError("Invalid target, cap or denominator")
    gap = max(0., length - 2 * cap)
    return {
        "T_norm": length, "T_over_2M": length / (2 * cap),
        "min_sum_error": gap,
        "min_relative_to_T": gap / length if length else None,
        "min_relative_to_U_minus_G00": gap / denominator if denominator else None,
        "exact_geometry": ("impossible" if gap else
                           "identical_only" if length == 2 * cap else "distinct_possible"),
    }


def closest_exact(target, math_delta, writing_delta, cap):
    """Minimize ||A-math||² + ||B-writing||² at fixed A+B=target.

    Write A=c+d, B=c-d. Project the preferred half-difference onto
    the intersection of two radius-cap balls centered at +c and -c.
    Returns None if the intersection is empty. No candidate is uploaded.
    """
    t, a, b = (np.asarray(v, dtype=np.float64) for v in (target, math_delta, writing_delta))
    if (not math.isfinite(cap) or cap <= 0 or t.ndim != 1 or t.size < 2
            or any(v.shape != t.shape or not np.isfinite(v).all() for v in (t, a, b))):
        raise ValueError("Expected finite, matched factor vectors and a positive cap")
    norm = np.linalg.norm
    c = t * .5
    r = norm(c)
    if r > cap:
        return None
    if r == cap:
        return c, c.copy()
    d = (a - b) * .5
    # The farther center defines the more restrictive ball.
    sign = 1 if d @ c >= 0 else -1
    far = d + sign * c
    if norm(far) > cap:
        projected = far * (cap / norm(far)) - sign * c
        if norm(projected - sign * c) <= cap or r == 0:
            d = projected
        else:
            # Both constraints bind. Their common rim lies in c-perp.
            axis = c / r
            orthogonal = d - (d @ axis) * axis
            radius = math.sqrt((cap - r) * (cap + r))
            d = orthogonal * (radius / norm(orthogonal))
    left, right = c + d, c - d
    if (not np.isfinite(left).all() or not np.isfinite(right).all()
            or max(norm(left), norm(right)) > cap * (1 + 1e-12)
            or norm(left + right - t) > 1e-12 * cap):
        raise ArithmeticError("Continuous projection failed the residual check")
    return left, right


def split_schedule(order, *, block=1):
    """Partition the original shuffled M1+W1 indices by alternating blocks within each domain."""
    if block not in (1, 2):
        raise ValueError("Expected reference or paired control partition")
    if sorted(order) != list(range(40)):
        raise ValueError("Expected all 40 records exactly once")
    sets = [[], []]
    counts = [0, 0]
    for index in order:
        domain = index // 20
        sets[(counts[domain] // block) % 2].append(index)
        counts[domain] += 1
    return sets
