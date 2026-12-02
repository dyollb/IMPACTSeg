"""Run the published IMPACT-Seg models natively (KonfAI) to produce reference predictions.

This is the *reference* side of the MONAI port comparison, so it runs in the reference environment
(the repository's ``.venv``, which has KonfAI and a CUDA-enabled torch that supports this GPU)::

    .venv\\Scripts\\python.exe tools\\run_native_inference.py --model coarse-3d --case data\\TotalSegmentatorCT_sample\\s0015.nii.gz

Each case runs in its own throwaway directory because the published ``Prediction.yml`` reads its
inputs from ``./Dataset/`` and writes to ``./Output`` relative to the working directory; the config
is therefore copied next to the inputs, and the resulting prediction (plus KonfAI's own metadata)
is archived under ``data/baseline/<app>/<case>/`` together with the KonfAI version, the SHA-256 of
the weights and the exact command, so a baseline is reproducible and attributable.

``--no-autocast`` rewrites ``autocast: true`` to ``false`` in a scratch copy of the config: fp32
baselines are the fairer comparison for the ported pipeline, while the shipped autocast setting is
what the published app actually does.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import yaml

APPS = {
    "fine-3d": {"config": "Prediction.yml", "weights": ["fold1.safetensors"], "output": "Softmax_4"},
    "coarse-3d": {"config": "Prediction.yml", "weights": ["coarse.safetensors"], "output": "Softmax_3"},
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_workspace(app_dir: Path, case: Path, work: Path, no_autocast: bool) -> tuple[Path, Path]:
    """Lay out ``work/Dataset/Volume_0.*`` and the config KonfAI will read from there.

    The config's source group is named ``Volume_0``, and KonfAI names a case's groups after their
    files, so the input is copied under that name; the real case name is kept by the caller's
    output directory instead.
    """
    if work.exists():
        shutil.rmtree(work)
    # A KonfAI dataset folder holds one sub-folder per case, and the case folder names its groups:
    # the config's source group is "Volume_0", so the image becomes Dataset/<case>/Volume_0.mha.
    case_dir = work / "Dataset" / case.name.split(".")[0]
    case_dir.mkdir(parents=True)
    # The config declares its dataset as ``./Dataset/:mha``, so the entry has to be MetaImage.
    import SimpleITK as sitk

    image = sitk.ReadImage(str(case))
    sitk.WriteImage(image, str(case_dir / "Volume_0.mha"))
    print(f"  input geometry: size={image.GetSize()} spacing={tuple(round(v, 4) for v in image.GetSpacing())}")
    config = app_dir / APPS[app_dir.name]["config"]
    text = config.read_text(encoding="utf-8")
    if no_autocast:
        text = text.replace("autocast: true", "autocast: false")
    config_path = work / "Prediction.yml"
    config_path.write_text(text, encoding="utf-8")
    return work, config_path


def run_case(
    app: str,
    app_dir: Path,
    weights: list[Path],
    case: Path,
    out_root: Path,
    gpu: list[int] | None,
    no_autocast: bool,
) -> Path:
    from konfai.api import predict
    import konfai

    # The published configs spell their network class "model:ImpactSegResidualEncoderUNet", which the
    # KonfAI CLI resolves against the working directory; the API does not, so register it here.
    if str(app_dir) not in sys.path:
        sys.path.insert(0, str(app_dir))

    tag = "fp32" if no_autocast else "autocast"
    work = out_root / "_work" / app / case.name.split(".")[0]
    out_dir = out_root / app / f"{case.name.split('.')[0]}_{tag}"
    _, config_path = prepare_workspace(app_dir, case, work, no_autocast)

    # The config resolves ./Dataset/ and Output relative to the working directory, so run from there.
    previous = Path.cwd()
    os.chdir(work)
    try:
        predictions = predict(
            weights,
            config_path,
            gpu=gpu,
            predictions_dir=work / "Predictions",
            overwrite=True,
            quiet=False,
        )
    finally:
        os.chdir(previous)

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    shutil.copy2(case, out_dir / f"{case.stem}{case.suffix}")
    root = predictions if predictions.is_dir() else predictions.parent
    for produced in sorted(root.rglob("*")):
        if produced.is_file():
            destination = out_dir / produced.relative_to(root)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(produced, destination)
    (out_dir / "provenance.json").write_text(
        json.dumps(
            {
                "app": app,
                "konfai_version": getattr(konfai, "__version__", "unknown"),
                "python": sys.version,
                "torch_cuda_available": __import__("torch").cuda.is_available(),
                "gpu": gpu,
                "autocast": not no_autocast,
                "config": config_path.read_text(encoding="utf-8"),
                "weights": {str(p): sha256(p) for p in weights},
                "case": str(case.resolve()),
                "case_sha256": sha256(case),
                "workspace": str(predictions),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    shutil.rmtree(work, ignore_errors=True)
    return out_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--app", required=True, choices=sorted(APPS))
    parser.add_argument("--app-dir", type=Path, default=Path("data/apps"), help="directory holding <app>/ folders")
    parser.add_argument("--weights", type=Path, default=None, help="override the weight file(s)")
    parser.add_argument("--case", action="append", type=Path, required=True, help="input image, repeatable")
    parser.add_argument("--out", type=Path, default=Path("data/baseline"))
    parser.add_argument("--cpu", action="store_true", help="run without GPUs")
    parser.add_argument("--no-autocast", action="store_true", help="force fp32 instead of the shipped autocast")
    args = parser.parse_args(argv)

    app_dir = (args.app_dir / args.app).resolve()
    if not app_dir.is_dir():
        raise SystemExit(f"missing app directory {app_dir} (config, weights, model.py, fusion.py)")
    weights = (
        [args.weights.resolve()]
        if args.weights
        else [app_dir / name for name in APPS[args.app]["weights"]]
    )
    missing = [str(path) for path in weights if not path.is_file()]
    if missing:
        raise SystemExit(f"missing weight file(s): {missing}")
    # Everything below resolves inputs relative to a different working directory, so read now.
    cases = [case.resolve() for case in args.case]
    out_root = args.out.resolve()

    for case in cases:
        out_dir = run_case(
            args.app, app_dir, weights, case, out_root, None if args.cpu else [0], args.no_autocast
        )
        print(f"{args.app} {case.name} -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
