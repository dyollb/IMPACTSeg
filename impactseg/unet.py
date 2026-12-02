"""IMPACT-Seg's residual-encoder U-Net as plain PyTorch, with no KonfAI dependency.

The architecture is IMPACT-Seg's (https://github.com/HEMONCedric/IMPACTSeg, Apache-2.0), whose
published implementation builds on KonfAI's ``blocks`` module, which itself reproduces nnU-Net's
``ResidualEncoderUNet`` / ``BasicBlockD`` (Isensee et al., Nature Methods 2021; He et al., *Bag of
Tricks for Image Classification with CNNs*, CVPR 2019). This file re-expresses the same module
tree and the same forward order in plain ``torch.nn`` so the released weights load unchanged.

Module names deliberately match the released checkpoints, whose keys are flat and readable::

    Model/ImpactSegResidualEncoderUNet/Stem.Conv_0.weight
    Model/ImpactSegResidualEncoderUNet/Encoder_1_Block_0.SkipConv.weight
    Model/ImpactSegResidualEncoderUNet/Decoder_0.Norm_0.running_var
    Model/ImpactSegResidualEncoderUNet/Up_0.bias
    Model/ImpactSegResidualEncoderUNet/Logits_4.weight

so :func:`strip_checkpoint_prefix` plus :meth:`ImpactSegResidualEncoderUNet.load_checkpoint` is all
that is needed to go from a Hugging Face ``.safetensors`` export to a usable state dict.

Two details matter for reproducing the published predictions and are easy to get wrong:

* the stem is a **stride-1 3x3x3** convolution (nnU-Net's own stem is 1x1x1), so MONAI's
  ``ResidualEncoderUNet`` cannot stand in for this class;
* the residual block evaluates its **skip path first** (average-pool, then a bias-free 1x1
  projection plus a norm when the channel count changes) and its main path ends on a norm with no
  activation, with the activation applied after the residual sum.

Deep supervision leaves several named heads. Inference uses the probabilities of the final head,
``Softmax_{n_stages - 2}``, which is the only head at full input resolution: for the 3D fine network
that is ``Softmax_4``, for the coarse network ``Softmax_3``.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
from typing import Any

import torch
from torch import nn

CHECKPOINT_MODEL_PREFIX = "Model/ImpactSegResidualEncoderUNet/"

#: Normalization modes used by the released networks, spelled as KonfAI spells them.
NORM_MODES = ("NONE", "BATCH", "INSTANCE", "INSTANCE_AFFINE", "GROUP", "LAYER")

#: The configurations of the released models, so weights and code cannot disagree.
MODEL_CONFIGS: dict[str, dict[str, Any]] = {
    "fine-3d": {
        "dim": 3,
        "in_channels": 1,
        "num_classes": 132,
        "n_stages": 6,
        "features_per_stage": [32, 64, 128, 256, 320, 512],
        "strides": [1, 2, 2, 2, 2, 2],
        "kernel_sizes": 3,
        "n_blocks_per_stage": [1, 3, 4, 6, 6, 6],
        "n_conv_per_stage_decoder": [1, 1, 1, 1, 1],
        "conv_bias": True,
        "negative_slope": 1e-2,
        "norm_mode": "INSTANCE_AFFINE",
        "deep_supervision_outputs": 3,
    },
    "coarse": {
        "dim": 3,
        "in_channels": 1,
        "num_classes": 12,
        "n_stages": 5,
        "features_per_stage": [16, 32, 64, 128, 192],
        "strides": [1, 2, 2, 2, 2],
        "kernel_sizes": 3,
        "n_blocks_per_stage": [1, 1, 2, 2, 2],
        "n_conv_per_stage_decoder": [1, 1, 1, 1],
        "conv_bias": True,
        "negative_slope": 1e-2,
        "norm_mode": "INSTANCE_AFFINE",
        "deep_supervision_outputs": 3,
    },
    # Kept for completeness: the 2.5D fine network is this configuration fed five adjacent slices
    # as channels. Building it needs no new code, only the slice stacking of the inference side.
    "fine-2.5d": {
        "dim": 2,
        "in_channels": 5,
        "num_classes": 132,
        "n_stages": 6,
        "features_per_stage": [32, 64, 128, 256, 320, 512],
        "strides": [1, 2, 2, 2, 2, 2],
        "kernel_sizes": 3,
        "n_blocks_per_stage": [1, 3, 4, 6, 6, 6],
        "n_conv_per_stage_decoder": [1, 1, 1, 1, 1],
        "conv_bias": True,
        "negative_slope": 1e-2,
        "norm_mode": "BATCH",
        "deep_supervision_outputs": 3,
    },
}

#: Structures the released fine networks never output; their probabilities are zeroed before argmax.
NOT_PREDICTED_FINE_IDS = (115, 116, 127, 128, 129)


def _as_list(value: Any, length: int, name: str) -> list[Any]:
    values = [value] * length if isinstance(value, int) else list(value)
    if len(values) != length:
        raise ValueError(f"{name} must have {length} entries, got {values}.")
    return values


def _padding_for(kernel_size: Any) -> Any:
    if isinstance(kernel_size, (list, tuple)):
        return [(int(value) - 1) // 2 for value in kernel_size]
    return (int(kernel_size) - 1) // 2


def build_norm(norm_mode: str, channels: int, dim: int) -> nn.Module | None:
    """The normalization layer KonfAI's ``get_norm`` builds for the same spelling."""
    if norm_mode not in NORM_MODES:
        raise ValueError(f"Unknown norm_mode={norm_mode!r}; expected one of {NORM_MODES}.")
    if norm_mode == "NONE":
        return None
    if norm_mode == "BATCH":
        return getattr(nn, f"BatchNorm{dim}d")(channels, affine=True, track_running_stats=True)
    if norm_mode == "INSTANCE":
        return getattr(nn, f"InstanceNorm{dim}d")(channels, affine=False, track_running_stats=False)
    if norm_mode == "INSTANCE_AFFINE":
        return getattr(nn, f"InstanceNorm{dim}d")(channels, affine=True, track_running_stats=False)
    if norm_mode == "GROUP":
        return nn.GroupNorm(num_groups=32, num_channels=channels)
    return nn.GroupNorm(num_groups=1, num_channels=channels)  # LAYER


class ConvBlock(nn.Module):
    """``Conv_i`` -> ``Norm_i`` -> ``Activation_i``, repeated per block config (KonfAI's ConvBlock)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        configs: Sequence[dict[str, Any]],
        dim: int,
    ) -> None:
        super().__init__()
        self.layer_names: list[list[str]] = []
        for index, config in enumerate(configs):
            kernel_size = config["kernel_size"]
            names = [f"Conv_{index}"]
            # setattr (not a ModuleDict) so state_dict keys are "Conv_0.weight", not
            # "layers.Conv_0.weight" -- the released checkpoints use the unprefixed spelling.
            setattr(
                self,
                names[0],
                getattr(nn, f"Conv{dim}d")(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    kernel_size=kernel_size,
                    stride=config.get("stride", 1),
                    padding=_padding_for(kernel_size),
                    bias=config.get("bias", True),
                ),
            )
            norm = build_norm(config["norm_mode"], out_channels, dim)
            if norm is not None:
                setattr(self, f"Norm_{index}", norm)
                names.append(f"Norm_{index}")
            setattr(
                self,
                f"Activation_{index}",
                nn.LeakyReLU(negative_slope=config.get("negative_slope", 1e-2), inplace=False),
            )
            names.append(f"Activation_{index}")
            self.layer_names.append(names)
            in_channels = out_channels

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        for names in self.layer_names:  # each group is Conv, optional Norm, Activation, in order
            for name in names:
                tensor = getattr(self, name)(tensor)
        return tensor


class ResidualBlockD(nn.Module):
    """nnU-Net's ``BasicBlockD`` (ResNet-D): skip path first, activation after the residual sum."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        dim: int,
        kernel_size: Any = 3,
        stride: Any = 1,
        conv_bias: bool = True,
        negative_slope: float = 1e-2,
        norm_mode: str = "INSTANCE_AFFINE",
    ) -> None:
        super().__init__()
        strides = list(stride) if isinstance(stride, (list, tuple)) else [stride] * dim
        self.strided = any(value != 1 for value in strides)
        self.projected = in_channels != out_channels
        padding = _padding_for(kernel_size)

        if self.strided:
            self.SkipPool = getattr(nn, f"AvgPool{dim}d")(kernel_size=stride, stride=stride)
        if self.projected:
            # The projection is bias-free regardless of conv_bias, as in BasicBlockD.
            self.SkipConv = getattr(nn, f"Conv{dim}d")(
                in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=False
            )
            self.SkipNorm = build_norm(norm_mode, out_channels, dim)

        self.Conv1 = getattr(nn, f"Conv{dim}d")(
            in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding, bias=conv_bias
        )
        self.Norm1 = build_norm(norm_mode, out_channels, dim)
        self.Nonlin1 = nn.LeakyReLU(negative_slope=negative_slope, inplace=False)
        self.Conv2 = getattr(nn, f"Conv{dim}d")(
            out_channels, out_channels, kernel_size=kernel_size, stride=1, padding=padding, bias=conv_bias
        )
        self.Norm2 = build_norm(norm_mode, out_channels, dim)
        self.Nonlin2 = nn.LeakyReLU(negative_slope=negative_slope, inplace=False)

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        residual = tensor
        if self.strided:
            residual = self.SkipPool(residual)
        if self.projected:
            residual = self.SkipNorm(self.SkipConv(residual))
        main = self.Nonlin1(self.Norm1(self.Conv1(tensor)))
        main = self.Norm2(self.Conv2(main))
        return self.Nonlin2(main + residual)


class Concat(nn.Module):
    """Concatenate along the channel axis (KonfAI's ``Concat`` skip join)."""

    def forward(self, *tensors: torch.Tensor) -> torch.Tensor:
        return torch.cat(tensors, dim=1)


class ImpactSegResidualEncoderUNet(nn.Module):
    """The IMPACT-Seg network: six-stage residual encoder, named deep-supervision heads.

    ``dim`` is 3 for the 3D networks and 2 for the 2.5D network, which takes the five adjacent
    slices as channels. The forward pass returns the requested named outputs: ``probabilities``
    (the softmax of the final deep-supervision head, the one inference uses), plus ``logits`` and
    the per-head ``probabilities_{stage}`` / ``logits_{stage}`` names used during training.
    """

    def __init__(
        self,
        dim: int = 3,
        in_channels: int = 1,
        num_classes: int = 132,
        n_stages: int = 6,
        features_per_stage: Sequence[int] = (32, 64, 128, 256, 320, 512),
        strides: Sequence[Any] = (1, 2, 2, 2, 2, 2),
        kernel_sizes: Any = 3,
        n_blocks_per_stage: Sequence[int] = (1, 3, 4, 6, 6, 6),
        n_conv_per_stage_decoder: Sequence[int] = (1, 1, 1, 1, 1),
        conv_bias: bool = True,
        negative_slope: float = 1e-2,
        norm_mode: str = "INSTANCE_AFFINE",
        deep_supervision_outputs: int = 3,
    ) -> None:
        super().__init__()
        if dim not in (2, 3):
            raise ValueError(f"dim must be 2 or 3, got {dim}.")
        if n_stages < 2 or len(features_per_stage) != n_stages or len(strides) != n_stages:
            raise ValueError("Topology needs >=2 stages and one feature width and stride per stage.")
        if not 1 <= deep_supervision_outputs <= n_stages - 1:
            raise ValueError("deep_supervision_outputs must be in [1, n_stages - 1]")
        build_norm(norm_mode, 1, dim)  # validate the spelling early

        self.dim = dim
        self.n_stages = n_stages
        self.num_classes = num_classes
        self.deep_supervision_outputs = deep_supervision_outputs
        features = list(features_per_stage)
        stride_list = list(strides)
        kernels = _as_list(kernel_sizes, n_stages, "kernel_sizes")
        encoder_blocks = _as_list(n_blocks_per_stage, n_stages, "n_blocks_per_stage")
        decoder_blocks = _as_list(n_conv_per_stage_decoder, n_stages - 1, "n_conv_per_stage_decoder")
        block = {
            "kernel_size": 3,
            "stride": 1,
            "bias": conv_bias,
            "norm_mode": norm_mode,
            "negative_slope": negative_slope,
        }

        # Modules are registered under the checkpoint's own names (Stem, Encoder_1_Block_0, Up_0,
        # Decoder_0, Logits_4) so state_dict() is key-for-key compatible with the released weights.
        self.Stem = ConvBlock(
            in_channels, features[0], [{**block, "kernel_size": kernels[0]}], dim
        )

        encoder_groups: list[list[ResidualBlockD]] = []
        for stage in range(n_stages):
            stage_in = features[0] if stage == 0 else features[stage - 1]
            group: list[ResidualBlockD] = []
            for number in range(encoder_blocks[stage]):
                module = ResidualBlockD(
                    in_channels=stage_in if number == 0 else features[stage],
                    out_channels=features[stage],
                    dim=dim,
                    kernel_size=kernels[stage],
                    stride=stride_list[stage] if number == 0 else 1,
                    conv_bias=conv_bias,
                    negative_slope=negative_slope,
                    norm_mode=norm_mode,
                )
                setattr(self, f"Encoder_{stage}_Block_{number}", module)
                group.append(module)
            encoder_groups.append(group)
        self.encoder_groups = encoder_groups

        # Coarsest to finest: transpose conv, skip concatenation, then the decoder convolutions.
        self.up_samples: list[nn.Module] = []
        self.skip_joins: list[Concat] = []
        self.decoder_blocks: list[ConvBlock] = []
        self.logit_heads: dict[int, nn.Module] = {}
        self.head_stages: list[int] = []
        first_head = n_stages - 1 - deep_supervision_outputs
        for decoder_stage in range(n_stages - 1):
            below = n_stages - 1 - decoder_stage
            skip = n_stages - 2 - decoder_stage
            up_stride = stride_list[below]
            upsample = getattr(nn, f"ConvTranspose{dim}d")(
                in_channels=features[below],
                out_channels=features[skip],
                kernel_size=up_stride,
                stride=up_stride,
                padding=0,
                bias=conv_bias,
            )
            setattr(self, f"Up_{decoder_stage}", upsample)
            self.up_samples.append(upsample)
            self.skip_joins.append(Concat())
            decoder = ConvBlock(
                2 * features[skip],
                features[skip],
                [{**block, "kernel_size": kernels[skip]} for _ in range(decoder_blocks[decoder_stage])],
                dim,
            )
            setattr(self, f"Decoder_{decoder_stage}", decoder)
            self.decoder_blocks.append(decoder)
            if decoder_stage >= first_head:
                head = getattr(nn, f"Conv{dim}d")(
                    features[skip], num_classes, kernel_size=1, stride=1, padding=0, bias=True
                )
                setattr(self, f"Logits_{decoder_stage}", head)
                self.logit_heads[decoder_stage] = head
                self.head_stages.append(decoder_stage)

        self.final_stage = n_stages - 2
        self.softmax = nn.Softmax(dim=1)

    def checkpoint_modules(self) -> dict[str, nn.Module]:
        """The named submodules whose parameters the released checkpoints carry."""
        named: dict[str, nn.Module] = {"Stem": self.Stem}
        for stage, group in enumerate(self.encoder_groups):
            for number, module in enumerate(group):
                named[f"Encoder_{stage}_Block_{number}"] = module
        for stage in range(self.n_stages - 1):
            named[f"Up_{stage}"] = self.up_samples[stage]
            named[f"Decoder_{stage}"] = self.decoder_blocks[stage]
        for stage in self.head_stages:
            named[f"Logits_{stage}"] = self.logit_heads[stage]
        return named

    def forward(self, tensor: torch.Tensor, output: str = "probabilities") -> Any:
        """Run the network and return ``output`` (or every named output when ``output == "all"``)."""
        # One feature per encoder stage -- the stem has its own resolution but is not concatenated,
        # so it must not be counted here (six stages, six entries).
        encoded: list[torch.Tensor] = []
        source = self.Stem(tensor)
        for group in self.encoder_groups:
            for block in group:
                source = block(source)
            encoded.append(source)

        outputs: dict[str, torch.Tensor] = {}
        current = encoded[-1]
        for decoder_stage in range(self.n_stages - 1):
            skip_index = self.n_stages - 2 - decoder_stage
            upsampled = self.up_samples[decoder_stage](current)
            merged = self.skip_joins[decoder_stage](upsampled, encoded[skip_index])
            current = self.decoder_blocks[decoder_stage](merged)
            head = self.logit_heads.get(decoder_stage)
            if head is not None:
                logits = head(current)
                outputs[f"Logits_{decoder_stage}"] = logits
                outputs[f"Softmax_{decoder_stage}"] = self.softmax(logits)

        final = f"Softmax_{self.final_stage}"
        outputs["probabilities"] = outputs[final]
        outputs["logits"] = outputs[f"Logits_{self.final_stage}"]
        outputs["argmax"] = outputs["logits"].argmax(dim=1, keepdim=True)
        if output == "all":
            return outputs
        if output not in outputs:
            raise KeyError(f"Unknown output {output!r}; available: {sorted(outputs)}.")
        return outputs[output]

    @torch.no_grad()
    def load_checkpoint(self, path: str, map_location: str = "cpu") -> OrderedDict[str, torch.Tensor]:
        """Load a converted ``.pt`` export (safetensors or KonfAI layout) into this module."""
        raw = torch.load(path, map_location=map_location, weights_only=True)
        state = strip_checkpoint_prefix(raw)
        missing = self.load_state_dict(state, strict=True)
        if missing.unexpected_keys:
            raise RuntimeError(f"Unexpected keys in {path}: {missing.unexpected_keys[:5]}")
        return state


def strip_checkpoint_prefix(raw: Any) -> OrderedDict[str, torch.Tensor]:
    """Turn a released checkpoint into a flat state dict for :class:`ImpactSegResidualEncoderUNet`.

    Accepts the Hugging Face flat layout (``Model/ImpactSegResidualEncoderUNet/Stem.Conv_0.weight``),
    KonfAI's nested layout (``{"Model": {"ImpactSegResidualEncoderUNet": {...}}}``), and an already
    flat state dict. ``num_batches_tracked`` entries are kept: they exist in the checkpoints and
    ``load_state_dict`` expects them for batch-norm layers.
    """
    if isinstance(raw, dict) and "Model" in raw and isinstance(raw["Model"], dict):
        inner = raw["Model"]
        if len(inner) != 1:
            raise ValueError(f"Expected one model in the checkpoint, found {sorted(inner)}.")
        state = next(iter(inner.values()))
    else:
        state = raw
    if not isinstance(state, dict):
        raise ValueError("Unrecognised checkpoint layout: expected a mapping of tensors.")
    prefix = CHECKPOINT_MODEL_PREFIX
    stripped: OrderedDict[str, torch.Tensor] = OrderedDict()
    for key, value in state.items():
        name = key[len(prefix) :] if key.startswith(prefix) else key
        stripped[name] = value
    return stripped


def build(model: str, **overrides: Any) -> ImpactSegResidualEncoderUNet:
    """Build one of the released configurations (``fine-3d``, ``coarse``, ``fine-2.5d``)."""
    if model not in MODEL_CONFIGS:
        raise KeyError(f"Unknown model {model!r}; known: {sorted(MODEL_CONFIGS)}.")
    config = {**MODEL_CONFIGS[model], **overrides}
    return ImpactSegResidualEncoderUNet(**config)
