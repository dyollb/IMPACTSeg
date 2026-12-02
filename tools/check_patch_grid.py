"""Cross-check the port's patch grid against KonfAI's own ``get_patch_slices_from_shape``.

Run with the reference venv (the one that has konfai installed), with ``IMAGE_ML_SRC`` pointing at
the ``src`` directory of the ``image_ml`` checkout that holds the port.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SRC = os.environ.get("IMAGE_ML_SRC", "")
if not SRC:
    raise SystemExit("Set IMAGE_ML_SRC to the src directory of an image_ml checkout.")
sys.path.insert(0, SRC)

from konfai.utils.utils import get_patch_slices_from_shape  # noqa: E402

from image_ml.tasks.impactseg.fusion import patch_grid  # noqa: E402

# Extents below are the resampled grids of the sample cases, in tensor (Z, Y, X) order.
CASES = [
    ("fine-3d s0015", (258, 293, 293), (128, 128, 128), 0.5),
    ("coarse s0015", (172, 146, 146), (128, 128, 128), None),
    # The MRI case is anisotropic, so it exercises a different patch count per axis.
    ("fine-3d s0287", (108, 205, 253), (128, 128, 128), 0.5),
    ("coarse s0287", (72, 102, 126), (128, 128, 128), None),
    ("exact multiple", (256, 256, 256), (128, 128, 128), 0.5),
    ("one axis short", (60, 300, 129), (128, 128, 128), 0.5),
    ("tiny volume", (40, 40, 40), (128, 128, 128), 0.5),
    ("coarse small", (100, 140, 140), (128, 128, 128), None),
]


def main() -> int:
    failures = 0
    for name, extent, patch, overlap in CASES:
        reference = get_patch_slices_from_shape(list(patch), list(extent), overlap, sweep_axis=0)
        ported = patch_grid(extent, patch, overlap, sweep_axis=0)
        same = len(reference) == len(ported) and all(
            tuple(r) == p for r, p in zip(reference, ported, strict=True)
        )
        print(f"{name:20s} extent={extent} overlap={overlap} patches={len(ported)} match={same}")
        if not same:
            failures += 1
            for index, (r, p) in enumerate(zip(reference, ported, strict=False)):
                if tuple(r) != p:
                    print(f"  first difference at {index}: konfai={tuple(r)} ported={p}")
                    break
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
