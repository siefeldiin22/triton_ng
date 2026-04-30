"""
anpr_lib/utils/strings.py

Utilities for Triton TYPE_STRING outputs.
"""

from __future__ import annotations

import numpy as np


def pack_str_tensor(s: str) -> np.ndarray:
    """
    Triton TYPE_STRING expects numpy object array of bytes.
    Shape here is [1].
    """
    if s is None:
        s = ""
    return np.asarray([str(s).encode("utf-8")], dtype=object)
