"""Resolve source checkouts explicitly without installing shared repositories."""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FORCEBENCH = Path(os.environ.get("PTS_FORCEBENCH_ROOT", ROOT.parent / "ForceBenchWeb"))
OPENPI = Path(os.environ.get("PTS_OPENPI_ROOT", ROOT.parent / "openpi"))
for path in (ROOT / "src", FORCEBENCH, OPENPI / "src", OPENPI / "packages/openpi-client/src"):
    sys.path.insert(0, str(path))
