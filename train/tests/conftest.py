import os
import sys
from pathlib import Path

TRAIN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TRAIN))
sys.path.insert(0, str(TRAIN.parent / "gemm" / "python"))

# HIP reads the gfx override at its first GPU query, which a CPU backward()
# can trigger. Set it before any test runs.
os.environ.setdefault("HSA_OVERRIDE_GFX_VERSION", "10.3.0")
