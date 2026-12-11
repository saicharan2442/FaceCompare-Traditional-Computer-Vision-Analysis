"""Root conftest: make the project-local dependency directory importable.

The sandbox this project is built in has no working ``venv`` bootstrap
(decision D-002), so dependencies are installed into ``backend/.pypkgs`` with
``pip install --target``. That directory lives *inside* the project so it
survives an environment reset. Adding it here means ``python3 -m pytest`` works
with no environment variables set.
"""

from __future__ import annotations

import sys
from pathlib import Path

_LOCAL = Path(__file__).resolve().parent / ".pypkgs"
if _LOCAL.is_dir() and str(_LOCAL) not in sys.path:
    sys.path.insert(0, str(_LOCAL))
