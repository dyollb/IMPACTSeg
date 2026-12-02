"""Compare a ported IMPACT-Seg prediction against the native KonfAI baseline.

    .venv\\Scripts\\python.exe tools\\compare_impactseg_predictions.py --app coarse-3d --case s0015

Reports voxel agreement and per-class Dice over the labels the app actually emits. The gate agreed for
the port is a mean Dice of at least 0.99 and agreement of at least 99.5 %.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import SimpleITK as sitk

REPO = Path(__file__).resolve().parents[1]

#: Classes the apps zero out before fusing, so they can never appear in an output.
IGNORED = {"fine-3d": {115, 116, 127, 128, 129}, "coarse-3d": set()}


def load(path: Path) -> np.ndarray:
    return sitk.GetArrayFromImage(sitk.ReadImage(str(path)))


def dice(reference: np.ndarray, prediction: np.ndarray, label: int) -> float:
    a, b = reference == label, prediction == label
    total = a.sum() + b.sum()
    if total == 0:
        return float("nan")
    return 2.0 * np.logical_and(a, b).sum() / total


def compare(reference_path: Path, prediction_path: Path, app: str) -> dict:
    reference, prediction = load(reference_path), load(prediction_path)
    if reference.shape != prediction.shape:
        return {
            "error": f"shape mismatch {reference.shape} vs {prediction.shape}",
            "reference": str(reference_path),
            "prediction": str(prediction_path),
        }

    labels = sorted(
        set(np.unique(reference).tolist()) | set(np.unique(prediction).tolist())
    )
    labels = [label for label in labels if label not in IGNORED.get(app, set())]

    per_class = {}
    for label in labels:
        score = dice(reference, prediction, label)
        per_class[int(label)] = None if np.isnan(score) else round(float(score), 5)

    agreement = float((reference == prediction).mean())
    scored = [value for value in per_class.values() if value is not None]
    return {
        "reference": str(reference_path),
        "prediction": str(prediction_path),
        "shape": list(reference.shape),
        "voxel_agreement": round(agreement, 6),
        "classes_compared": len(scored),
        "mean_dice": round(float(np.mean(scored)), 5) if scored else None,
        "worst": sorted(scored)[:5],
        "per_class": per_class,
        "pass": agreement >= 0.995 and bool(scored) and float(np.mean(scored)) >= 0.99,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app", required=True, choices=["fine-3d", "coarse-3d"])
    parser.add_argument("--case", required=True, help="Case key as baselined, e.g. s0015.")
    parser.add_argument("--reference-root", type=Path, default=REPO / "data" / "baseline")
    parser.add_argument("--prediction-root", type=Path, default=REPO / "data" / "ported")
    parser.add_argument("--tag", default="fp32", help="Precision tag of both sides.")
    args = parser.parse_args()

    reference = args.reference_root / args.app / f"{args.case}_{args.tag}" / "Output" / f"{args.case}" / "Output.mha"
    prediction = args.prediction_root / args.app / f"{args.case}_{args.tag}" / "Output.mha"
    if not reference.exists():
        raise SystemExit(f"missing baseline: {reference}")
    if not prediction.exists():
        raise SystemExit(f"missing ported prediction: {prediction}")

    report = compare(reference, prediction, args.app)
    print(json.dumps(report, indent=2))
    out = args.prediction_root / args.app / f"{args.case}_{args.tag}" / "comparison.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n{'PASS' if report.get('pass') else 'FAIL'}: wrote {out}")
    return 0 if report.get("pass") else 1


if __name__ == "__main__":
    raise SystemExit(main())
