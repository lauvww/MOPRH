"""Pytest configuration for the PRISM test suite.

PRISM is imported as ``PRISM.utils.*``; the package lives at ``/070054/PRISM``
whose parent is ``/070054``. Adding ``/070054`` to ``sys.path`` makes the
``PRISM`` package importable without installing it. Nothing from Ground_SAM is
added to the path, so a stray Ground_SAM import in the package would fail.
"""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_PARENT = str(Path(__file__).resolve().parents[2])
if _REPO_PARENT not in sys.path:
    sys.path.insert(0, _REPO_PARENT)
