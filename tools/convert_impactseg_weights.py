"""Convert a released IMPACT-Seg checkpoint into a KonfAI-free state dict for the MONAI port.

The published weights ship as ``.safetensors`` whose keys are prefixed with KonfAI's module path
(``Model/ImpactSegResidualEncoderUNet/``), and KonfAI's loader additionally expects a nested
``{"Model": {"ImpactSegResidualEncoderUNet": {...}}}`` mapping. This tool writes both layouts as
plain ``.pt`` so the port can ``torch.load`` + ``load_state_dict`` without KonfAI, and records a
SHA-256 and the parameter count so a converted file can be traced back to the release.

Run it with the reference environment (it needs ``safetensors``)::

    .venv\\Scripts\\python.exe tools\\convert_impactseg_weights.py --model fine-3d ^
        --input data\\weights\\fine-3d\\fold1.safetensors --output data\\weights\\converted

``--model`` only names the output and picks the expected class count for the sanity check; the
tensors themselves are copied verbatim, so nothing here depends on the network code.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import torch

MODEL_PREFIX = "Model/ImpactSegResidualEncoderUNet/"
EXPECTED_CLASSES = {"fine-3d": 132, "fine-2.5d": 132, "coarse": 12}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_safetensors(path: Path) -> dict[str, torch.Tensor]:
    from safetensors.torch import load_file

    return load_file(str(path))


def read_konfai(path: Path) -> dict[str, torch.Tensor]:
    """Flatten a ``.pt`` produced by KonfAI itself (nested dicts, or already flat)."""
    raw = torch.load(path, map_location="cpu", weights_only=True)
    state: Any = raw
    if isinstance(state, dict) and "Model" in state and isinstance(state["Model"], dict):
        inner = state["Model"]
        if len(inner) != 1:
            raise ValueError(f"Expected one model in the checkpoint, found {sorted(inner)}.")
        state = next(iter(inner.values()))
    if not isinstance(state, dict):
        raise ValueError(f"{path} does not look like a state dict.")
    return {key: value for key, value in state.items()}


def strip_prefix(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {
        (key[len(MODEL_PREFIX) :] if key.startswith(MODEL_PREFIX) else key): value
        for key, value in state.items()
    }


def nest_for_konfai(state: dict[str, torch.Tensor]) -> dict[str, Any]:
    """Rebuild KonfAI's own on-disk layout so a local app config can load the same file."""
    return {"Model": {"ImpactSegResidualEncoderUNet": dict(state)}}


def sanity_check(state: dict[str, torch.Tensor], model: str) -> dict[str, Any]:
    names = set(state)
    required = [
        "Stem.Conv_0.weight",
        "Stem.Norm_0.weight",
        f"Logits_{4 if model.startswith('fine') else 3}.weight",
        "Up_0.weight",
        "Decoder_0.Conv_0.weight",
    ]
    missing = [name for name in required if name not in names]
    if missing:
        raise ValueError(f"Checkpoint is missing expected modules: {missing}")
    head = state[f"Logits_{4 if model.startswith('fine') else 3}.weight"]
    classes = int(head.shape[0])
    expected = EXPECTED_CLASSES.get(model)
    if expected is not None and classes != expected:
        raise ValueError(f"{model} expects {expected} output channels, head has {classes}.")
    return {
        "num_keys": len(names),
        "num_parameters": int(sum(tensor.numel() for tensor in state.values())),
        "output_classes": classes,
        "has_batch_norm": any(key.endswith("num_batches_tracked") for key in names),
        "dim": int(head.dim() - 2),
    }


def convert(
    input_path: Path, output_dir: Path, model: str, tag: str = "fold1"
) -> dict[str, Any]:
    state = read_safetensors(input_path) if input_path.suffix == ".safetensors" else read_konfai(input_path)
    flat = strip_prefix(state)
    facts = sanity_check(flat, model)

    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"impactseg_{model}_{tag}"
    port_path = output_dir / f"{stem}.pt"
    konfai_path = output_dir / f"{stem}_konfai_layout.pt"
    torch.save(flat, port_path)
    torch.save(nest_for_konfai(flat), konfai_path)

    report = {
        "model": model,
        "tag": tag,
        "source": str(input_path),
        "source_sha256": sha256(input_path),
        "port_state_dict": str(port_path),
        "port_state_dict_sha256": sha256(port_path),
        "konfai_layout_state_dict": str(konfai_path),
        **facts,
    }
    report_path = output_dir / f"{stem}.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, choices=sorted(EXPECTED_CLASSES))
    parser.add_argument("--input", required=True, type=Path, help=".safetensors or KonfAI .pt file")
    parser.add_argument("--output", required=True, type=Path, help="directory for the converted files")
    parser.add_argument("--tag", default="fold1", help="suffix identifying the fold or variant")
    args = parser.parse_args(argv)

    report = convert(args.input, args.output, args.model, args.tag)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
