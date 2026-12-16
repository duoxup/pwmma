"""Execution and disk-cache settings."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, get_args

CacheMode = Literal["off", "read", "write", "readwrite"]


@dataclass(frozen=True)
class CacheConfig:
    """Independent policies for the two frequency-independent matrix families."""

    directory: str | Path = ".pwmma_cache"
    coupling: CacheMode = "off"
    surface_loss: CacheMode = "off"

    def __post_init__(self) -> None:
        if not isinstance(self.directory, (str, Path)) or not str(self.directory).strip():
            raise ValueError("A non-empty cache directory is required.")
        for name in ("coupling", "surface_loss"):
            if getattr(self, name) not in get_args(CacheMode):
                raise ValueError(f"{name} must be one of {get_args(CacheMode)}")


@dataclass
class Config:
    """Solver settings shared by coupling construction and frequency sweeps."""

    nproc: int = 8  # In-process BLAS thread budget
    use_gpu: bool = True
    use_double_precision: bool = False
    cache: CacheConfig = field(default_factory=CacheConfig)
    # S/m, one value for all steps or one per transition of the supplied chain.
    # None and +inf keep the step PEC independently of the guide wall losses.
    junction_sigma: float | Sequence[float | None] | None = None
    # S-parameter incident modes at each external port. Keep all response rows.
    excitation_mode: Literal[0, "all"] = "all"

    def __post_init__(self) -> None:
        mode = self.excitation_mode
        if mode != "all" and not (type(mode) is int and mode == 0):
            raise ValueError('excitation_mode must be 0 or "all"')
