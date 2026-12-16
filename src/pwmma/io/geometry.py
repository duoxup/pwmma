"""Canonical transverse geometry for the matrix cache."""

import hashlib
import json

from waveguides import WG

from ..inputs import Transition
from ..utils import PARTIAL_CIRCULAR_OVERLAP, center_offset, judge_cross_section_containment

SCHEMA = 2


def _nm(metres: float) -> int:
    return round(float(metres) * 1e9)


def _section(wg: WG) -> dict:
    if wg.cross_tag == "cir":
        section = {"shape": "circular", "radius": _nm(wg.r)}
    else:
        section = {"shape": "rectangular", "a": _nm(wg.a), "b": _nm(wg.b)}
    # Filtered modes are prefixes only within the same reflection sectors.
    if hasattr(wg, "_pwmma_sectors"):
        section["sectors"] = wg._pwmma_sectors
    return section


def geometry_metadata(transition: Transition) -> dict:
    """Classify before quantization. A lens retains both ports in chain order."""
    topology = judge_cross_section_containment(transition)
    if topology == 2:
        transition = transition.swap()
    first, second = transition.wg1, transition.wg2
    dx, dy = center_offset(first, second)
    lens = topology == PARTIAL_CIRCULAR_OVERLAP
    return {
        "schema_version": SCHEMA,
        "geometry_type": "lens" if lens else "contained",
        "length_unit": "nm",
        "left" if lens else "aperture": _section(first),
        "right" if lens else "outer": _section(second),
        "offset": {"dx": _nm(dx), "dy": _nm(dy)},
    }


def geometry_hash(metadata: dict) -> str:
    payload = json.dumps(metadata, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.blake2b(payload.encode(), digest_size=16).hexdigest()
