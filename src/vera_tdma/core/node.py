"""The radio node: a float position plus the exact decimal position behind it."""

import math
from dataclasses import dataclass, field
from decimal import Decimal
from fractions import Fraction
from typing import Any


def exact_value(value: Any) -> Fraction | None:
    """Return the exact decimal value of a finite number, else ``None``.

    A float stands for the decimal it prints as, so ``0.1`` means one tenth
    here just as it does in an input file.
    """
    if isinstance(value, int):
        return Fraction(value)
    if isinstance(value, float) and math.isfinite(value):
        return Fraction(Decimal(repr(float(value))))
    return None


@dataclass(frozen=True)
class Node:
    """A node position in meters.

    ``x_m`` / ``y_m`` are floats for display and candidate filtering; every
    range decision uses ``x_exact`` / ``y_exact``. The loaders supply the exact
    values from the input text. When omitted they are derived from the floats
    (``None`` if a coordinate is not a finite number).
    """

    node_id: str
    x_m: float
    y_m: float
    x_exact: Fraction | None = field(default=None, repr=False, hash=False)
    y_exact: Fraction | None = field(default=None, repr=False, hash=False)

    def __post_init__(self) -> None:
        # Written out per axis because the optimizers rebuild nodes very often.
        x, y = self.x_exact, self.y_exact
        if x is None:
            object.__setattr__(self, "x_exact", exact_value(self.x_m))
        elif x.numerator / x.denominator != float(self.x_m):
            raise ValueError(f"x_exact of node {self.node_id!r} does not match x_m")
        if y is None:
            object.__setattr__(self, "y_exact", exact_value(self.y_m))
        elif y.numerator / y.denominator != float(self.y_m):
            raise ValueError(f"y_exact of node {self.node_id!r} does not match y_m")

    @property
    def coordinates_m(self) -> tuple[float, float]:
        return self.x_m, self.y_m
