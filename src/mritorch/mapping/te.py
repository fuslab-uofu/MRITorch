"""
Echo times of the MPME_XA50 multipathway readout.

Adapted from the MPME repository (``mpme/fisher_mpme.py`` ``mpme_te_table``,
commit be85c01) with bipolar (no-flyback) readouts added. Each echo window
samples the pathway segments back to back, each ``n_x * oversampling * dwell``
long; windows are separated by `gap_ms` (flyback/rewind or, for bipolar
readouts, the short ramp). With a bipolar readout every second window is read
in reverse, so the pathway order within it is reversed.
"""
from __future__ import annotations
from typing import Sequence

import torch


def mpme_te_table(
        pathways: Sequence[int],
        n_echo: int,
        n_x: int,
        dwell_ns: float,
        oversampling: float=2.0,
        adc_start_ms: float=0.0,
        gap_ms: float=0.0,
        bipolar: bool=False,
        ) -> torch.Tensor:
    """
    Echo time (ms) of every pathway and echo window, shape ``(n_pathway, n_echo)`` in `pathways` order.

    The echo of a pathway is at the centre of its readout segment. Defaults of
    the Vida breast/phantom protocol: ``n_x=160, dwell_ns=2600, adc_start_ms=1.591,
    gap_ms=3.112`` (+1/0/-1/-2 at 2.007/2.839/3.671/4.503 ms, +6.44 ms per echo).
    Only TE differences within a pathway matter for B0 and T2*, so
    `adc_start_ms` may be left at 0 when unknown.
    """
    n_p = len(pathways)
    seg = n_x * oversampling * dwell_ns * 1e-6
    spacing = n_p * seg + gap_ms
    te = torch.empty(n_p, n_echo, dtype=torch.float64)
    for w in range(n_echo):
        for n in range(n_p):
            pos = (n_p - 1 - n) if (bipolar and w % 2 == 1) else n
            te[n, w] = adc_start_ms + seg * (pos + 0.5) + w * spacing
    return te
