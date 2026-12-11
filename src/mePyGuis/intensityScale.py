"""Signed y-axis transformations (linear, square root, log2, log10) shared by the XIC and spectrum plots."""

from __future__ import annotations

import math
from typing import Callable, List, Tuple

import numpy as np
from matplotlib import ticker as mticker

SCALE_LINEAR = "Linear"
SCALE_SQRT = "Square root"
SCALE_LOG2 = "Log2"
SCALE_LOG10 = "Log10"
SCALES = [SCALE_LINEAR, SCALE_SQRT, SCALE_LOG2, SCALE_LOG10]


def _signed_sqrt(v):
    return np.sign(v) * np.sqrt(np.abs(v))


def _signed_square(v):
    return np.sign(v) * np.square(v)


def _signed_log2(v):
    return np.sign(v) * np.log2(1.0 + np.abs(v))


def _signed_exp2(v):
    return np.sign(v) * (np.exp2(np.abs(v)) - 1.0)


class _DecadeLocator(mticker.Locator):
    """Places ticks at zero and at 1-2-5 multiples of powers of ten (only powers of ten for wide ranges)."""

    def __call__(self):
        vmin, vmax = self.axis.get_view_interval()
        return self.tick_values(vmin, vmax)

    def tick_values(self, vmin, vmax):
        hi = max(abs(vmin), abs(vmax))
        if hi <= 0:
            return np.asarray([0.0])
        decades = math.log10(hi)
        first = 0 if hi >= 10 else int(math.floor(decades)) - 1
        multipliers = (1,) if decades > 4 else (1, 2, 5)
        positive = [m * 10.0**k for k in range(first, int(math.ceil(decades)) + 1) for m in multipliers if m * 10.0**k <= hi]
        ticks: List[float] = [0.0]
        for v in positive:
            ticks.extend([v, -v])
        return np.asarray(sorted(t for t in ticks if vmin <= t <= vmax))


def _format_tick(value, _pos=None, absolute=False):
    value = abs(value) if absolute else value
    return f"{value:.3g}"


def scale_functions(mode: str) -> Tuple[Callable, Callable]:
    """Returns the (forward, inverse) functions of a signed transformation, or the identity for other modes."""
    if mode == SCALE_SQRT:
        return _signed_sqrt, _signed_square
    if mode == SCALE_LOG2:
        return _signed_log2, _signed_exp2
    return (lambda v: v), (lambda v: v)


def apply_intensity_scale(ax, mode: str, absolute_labels: bool = False) -> None:
    """Sets the y-axis scale of an axes.

    Args:
        ax: The matplotlib axes.
        mode (str): One of SCALES. Square root and log2 are signed (sign(v) * f(|v|)) so that mirrored plots
            with negative intensities keep working; log2 uses log2(1 + |v|) so that zero is shown.
        absolute_labels (bool): Show tick labels without sign (for mirror plots).
    """
    if mode == SCALE_LOG10:
        ax.set_yscale("symlog")
        return
    if mode == SCALE_LINEAR:
        ax.set_yscale("linear")
        ax.yaxis.set_major_locator(mticker.AutoLocator())
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, p: _format_tick(v, p, absolute_labels)) if absolute_labels else mticker.ScalarFormatter())
        return
    forward, inverse = scale_functions(mode)
    ax.set_yscale("function", functions=(forward, inverse))
    ax.yaxis.set_major_locator(_DecadeLocator())
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, p: _format_tick(v, p, absolute_labels)))
    ax.yaxis.set_minor_locator(mticker.NullLocator())
