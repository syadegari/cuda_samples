"""Load the attributed tutorial directly from the pinned checkout."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REVISION = "fc5b2a53e2f6a03b611ea0abf0a0176ee6b8042f"
source = ROOT / ".upstream/tutorials/claude-skill/fno-darcy/train.py"
spec = importlib.util.spec_from_file_location("darcy_tutorial", source)
tutorial = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tutorial)
