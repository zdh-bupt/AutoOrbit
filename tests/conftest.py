"""Shared pytest configuration.

Ensures the autoorbit package is importable from tests without requiring
``pip install -e .`` to have been run first.
"""

from pathlib import Path
import sys

_src = Path(__file__).resolve().parent.parent / "src"
if str(_src) not in sys.path:
    sys.path.insert(0, str(_src))
