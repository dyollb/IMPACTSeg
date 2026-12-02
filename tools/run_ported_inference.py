"""Run the KonfAI-free port over the sample cases, alongside the native baselines.

    .venv\\Scripts\\python.exe tools\\run_ported_inference.py --app coarse-3d --case data\\TotalSegmentatorCT_sample\\s0015.nii.gz

``IMAGE_ML_SRC`` locates the port and ``IMPACTSEG_WEIGHTS`` the converted checkpoints; nothing here
bakes in a path to a particular machine. The reference venv is used because it holds the released
KonfAI app whose output is the target.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

#: Where tools/convert_impactseg_weights.py writes, unless ``IMPACTSEG_WEIGHTS`` says otherwise.
WEIGHTS_DIR = Path(os.environ.get("IMPACTSEG_WEIGHTS", REPO / "data" / "weights" / "converted"))

#: The file names that conversion produced for the two released models.
CHECKPOINTS = {"fine-3d": "impactseg_fine-3d_fold1.pt", "coarse-3d": "impactseg_coarse_single.pt"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app", required=True, choices=["fine-3d", "coarse-3d"])
    parser.add_argument("--case", required=True, type=Path)
    parser.add_argument("--out", type=Path, default=REPO / "data" / "ported")
    parser.add_argument("--device", default="cuda" if _cuda_usable() else "cpu")
    parser.add_argument("--autocast", action="store_true", help="Run the network in autocast.")
    parser.add_argument("--image-ml-src", type=Path, default=None, help="Override IMAGE_ML_SRC.")
    parser.add_argument("--weights", type=Path, default=None, help="Converted checkpoint to load.")
    args = parser.parse_args()

    src = str(args.image_ml_src or os.environ.get("IMAGE_ML_SRC") or "")
    if not src:
        raise SystemExit("Set IMAGE_ML_SRC to the src directory of an image_ml checkout.")
    if src not in sys.path:
        sys.path.insert(0, src)
    import torch

    from image_ml.tasks.impactseg import predictor

    spec = predictor.SPECS[args.app]
    weights = args.weights or WEIGHTS_DIR / CHECKPOINTS[args.app]
    print(f"{args.app}: weights {weights} on {args.device}", flush=True)
    network = predictor.load_network(spec, device=args.device, weights=weights)

    tag = "autocast" if args.autocast else "fp32"
    case_key = args.case.name.split(".")[0]
    out_dir = args.out / args.app / f"{case_key}_{tag}"
    out_dir.mkdir(parents=True, exist_ok=True)

    import time

    started = time.perf_counter()
    prediction = predictor.segment(
        args.case,
        spec,
        network,
        device=args.device,
        autocast=args.autocast,
        on_patch=_progress,
    )
    elapsed = time.perf_counter() - started

    predictor.write_prediction(prediction, out_dir / "Output.mha")
    (out_dir / "provenance.json").write_text(
        json.dumps(
            {
                "app": args.app,
                "implementation": "image_ml.tasks.impactseg",
                "torch": torch.__version__,
                "device": args.device,
                "autocast": args.autocast,
                "seconds": round(elapsed, 1),
                "spec": {
                    "spacing": list(spec.spacing),
                    "patch": list(spec.patch),
                    "overlap": spec.overlap,
                    "pad_value": spec.pad_value,
                    "head": spec.head,
                    "ignore_classes": list(spec.ignore_classes),
                },
                "checkpoint": str(weights),
                "checkpoint_report": read_report(weights),
                "case": str(args.case.resolve()),
                "summary": predictor.label_summary(prediction),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"  wrote {out_dir / 'Output.mha'} in {elapsed:.1f}s", flush=True)
    return 0


def read_report(checkpoint: Path) -> dict:
    """The converter's provenance report written beside ``checkpoint``, if it is there."""
    report = Path(str(checkpoint) + ".json")
    return json.loads(report.read_text(encoding="utf-8")) if report.exists() else {}


def _cuda_usable() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except Exception:  # pragma: no cover - probe only
        return False


def _progress(done: int, total: int) -> None:
    if total and (done == total or done % 16 == 0):
        print(f"  patches {done}/{total}", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
