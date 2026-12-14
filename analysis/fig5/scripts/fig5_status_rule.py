#!/usr/bin/env python3
"""Final Fig5 direction-status rule.

Directed when ratio >= 1.3 and |E_ab - E_ba| > 0.05; no max(E) >= 1 floor.
Correct/reverse is decided by the sign of E_ab - E_ba.
"""
from __future__ import annotations

import numpy as np


def status_e(eab, eba, rule=1.3, delta=0.05):
    eab = float(eab)
    eba = float(eba)
    if not np.isfinite(eab) or not np.isfinite(eba):
        return "not_testable", np.nan
    hi, lo = max(eab, eba), min(eab, eba)
    ratio = hi / lo if lo > 0 else (np.inf if hi > 0 else np.nan)
    directed = (np.isfinite(ratio) and ratio >= rule
                and abs(eab - eba) > delta)
    if not directed:
        return "undirected", ratio
    return ("correct" if eab > eba else "reverse"), ratio
