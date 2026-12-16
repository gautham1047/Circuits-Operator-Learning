"""Makes `thermal_op` importable when pytest is run as `pytest` (not `python -m pytest`)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
