"""Pytest configuration.

The repository root is put on ``sys.path`` so the three top-level packages
import by their real names: ``cleaning`` (the pipeline), ``utils`` (the frozen
geometry kernel) and ``tests``. The repository root is *not* itself a package:
``/070054`` stays importable as a PEP 420 namespace package so external
projects can still reach ``PRISM.utils.*``, while ``PRISM.cleaning`` is refused
by the guard in ``cleaning/__init__.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

_REPO_PARENT = _REPO_ROOT.parent
if str(_REPO_PARENT) not in sys.path:
    # Kept only so the external-interface test can prove ``PRISM.utils`` still
    # imports through the namespace package.
    sys.path.append(str(_REPO_PARENT))
