"""Python entry wrapper for GM `gm-run` (delegates to `cloud/start_train.sh`)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

if __name__ == "__main__":
  script = Path(__file__).resolve().with_name("start_train.sh")
  raise SystemExit(subprocess.call(["bash", str(script), *sys.argv[1:]]))
