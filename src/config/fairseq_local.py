"""Local compatibility shim to import the bundled fairseq source tree.

This keeps the project independent from the pip-installed fairseq version,
which may drift and become incompatible with the provided XLS-R checkpoint.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

if not hasattr(np, "float"):
    np.float = float
if not hasattr(np, "int"):
    np.int = int
if not hasattr(np, "bool"):
    np.bool = bool
if not hasattr(np, "complex"):
    np.complex = complex


FAIRSEQ_ROOT = (
    Path(__file__).resolve().parents[2]
    / "cite"
    / "Fake-Mamba"
    / "fairseq-src"
    / "fairseq-a54021305d6b3c4c5959ac9395135f63202db8f1"
)

if str(FAIRSEQ_ROOT) not in sys.path:
    sys.path.insert(0, str(FAIRSEQ_ROOT))
