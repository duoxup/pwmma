#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Jan 16 15:50:04 2026

@author: duoxup
"""
import math

from .inputs import Transition

PARTIAL_CIRCULAR_OVERLAP = 3


def center_offset(inner, outer) -> tuple[float, float]:
    """Center of inner in the transverse coordinate system of outer (metres)."""
    # Older waveguides objects describe guides centered at the origin.
    dx = getattr(inner, 'x0', 0.0) - getattr(outer, 'x0', 0.0)
    dy = getattr(inner, 'y0', 0.0) - getattr(outer, 'y0', 0.0)
    if not (math.isfinite(dx) and math.isfinite(dy)):
        raise ValueError("Waveguide centers must be finite.")
    return dx, dy


def _fits_extent(offset, inner, outer):
    """Allow roundoff at internal tangency while preserving equal-size identity."""
    if inner == outer:
        return offset == 0
    return inner < outer and offset <= (outer - inner) + 2 * math.ulp(outer)


def judge_cross_section_containment(wgt: Transition) -> int:
    """
    Return:
      1 -> wg1 is fully inside wg2
      2 -> wg2 is fully inside wg1
      0 -> same size (mutual containment)
      3 -> two circles share a lens-shaped aperture
    Raise:
      ValueError for other non-nested pairs or circles with no open aperture.

    Assumptions:
      - wgt has .wg1 and .wg2
      - each wg has .cross_tag in {'rec','cir'}
      - rec: has .a, .b (full side lengths)
      - cir: has .r (radius)
      - parallel guide axes, rectangles are axis-aligned
    """
    wg1, wg2 = wgt.wg1, wgt.wg2

    dx, dy = map(abs, center_offset(wg1, wg2))

    if wg1.cross_tag == wg2.cross_tag == "cir":
        if not all(math.isfinite(r) and r > 0 for r in (wg1.r, wg2.r)):
            raise ValueError("Circular waveguide radii must be positive and finite.")
        distance = math.hypot(dx, dy)
        if distance >= wg1.r + wg2.r:
            raise ValueError("Circular waveguides have no open common aperture.")
        if _fits_extent(distance, wg1.r, wg2.r):
            return 0 if wg1.r == wg2.r else 1
        if _fits_extent(distance, wg2.r, wg1.r):
            return 2
        return PARTIAL_CIRCULAR_OVERLAP

    def contains(outer, inner) -> bool:
        if outer.cross_tag == "rec" and inner.cross_tag == "rec":
            return (_fits_extent(dx, inner.a / 2, outer.a / 2)
                    and _fits_extent(dy, inner.b / 2, outer.b / 2))

        if outer.cross_tag == "rec" and inner.cross_tag == "cir":
            return (_fits_extent(dx, inner.r, outer.a / 2)
                    and _fits_extent(dy, inner.r, outer.b / 2))

        if outer.cross_tag == "cir" and inner.cross_tag == "rec":
            return math.hypot(dx + inner.a / 2, dy + inner.b / 2) <= outer.r + 2 * math.ulp(outer.r)

        raise ValueError(
            f"Unsupported cross_tag combination: "
            f"outer={outer.cross_tag!r}, inner={inner.cross_tag!r}"
        )

    w1_in_w2 = contains(wg2, wg1)
    w2_in_w1 = contains(wg1, wg2)

    if w1_in_w2 and w2_in_w1:
        return 0
    if w1_in_w2:
        return 1
    if w2_in_w1:
        return 2

    raise ValueError("Neither cross-section fully contains the other.")
