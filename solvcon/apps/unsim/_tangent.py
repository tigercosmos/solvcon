# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING

import math


class Tangent(float):
    """A scalar and its derivative along one parameter direction."""

    def __new__(cls, value, slope=0.0):
        obj = super().__new__(cls, value)
        obj.slope = slope
        return obj

    def __add__(self, other):
        return Tangent(float(self) + float(other),
                       self.slope + getattr(other, 'slope', 0.0))

    __radd__ = __add__

    def __neg__(self):
        return Tangent(-float(self), -self.slope)

    def __sub__(self, other):
        return self + -other

    def __rsub__(self, other):
        return -self + other

    def __mul__(self, other):
        slope = (self.slope * float(other) +
                 float(self) * getattr(other, 'slope', 0.0))
        return Tangent(float(self) * float(other), slope)

    __rmul__ = __mul__

    def __truediv__(self, other):
        value = float(self) / float(other)
        slope = self.slope - value * getattr(other, 'slope', 0.0)
        return Tangent(value, slope / float(other))

    def __rtruediv__(self, other):
        return Tangent(other) / self


def exp(value):
    result = math.exp(value)
    if isinstance(value, Tangent):
        return Tangent(result, result * value.slope)
    return result


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
