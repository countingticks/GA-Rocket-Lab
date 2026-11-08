"""Metadata shared by operator registries (UI names, parameters, tooltips) so the UI is built from them."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class ParamSpec:
    key: str
    label: str
    lo: float
    hi: float
    default: float
    step: float = 0.1
    is_int: bool = False
    tooltip: str = ""


@dataclass(frozen=True)
class OperatorSpec:
    key: str
    label: str
    tooltip: str
    fn: Callable
    params: tuple[ParamSpec, ...] = ()
