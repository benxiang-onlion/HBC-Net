#!/usr/bin/env python3
"""Run one synthetic HBC-Net forward/backward step."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "examples"))

from hbcnet.codebook import HBCCodebook, TOTALSEG117_CANONICAL_SHA256  # noqa: E402
from hbcnet.losses import HBCMultiBranchLoss  # noqa: E402
from hbcnet.model import HBCNet3D  # noqa: E402
from hbcnet.progressive import build_adamw_for_stage, stage_for_epoch  # noqa: E402
from hbcnet.targets import labels_to_hbc_targets  # noqa: E402
from tiny_encoder import TinySixScaleEncoder  # noqa: E402


def main() -> None:
    torch.manual_seed(13)
    codebook = HBCCodebook.from_json_and_csv(
        ROOT / "artifacts/codebooks/totalseg117_semantic9_ordinary_codebook.json",
        ROOT / "artifacts/codebooks/hbc_codebook_totalseg117_binary.csv",
        expected_sha256=TOTALSEG117_CANONICAL_SHA256,
    )
    encoder = TinySixScaleEncoder()
    model = HBCNet3D(
        encoder,
        encoder_channels=encoder.channels,
        decoder_channels=encoder.channels,
    )
    stage = stage_for_epoch(41)
    optimizer = build_adamw_for_stage(model, stage)

    image = torch.randn((1, 1, 16, 16, 16))
    labels = torch.randint(0, 118, (1, 16, 16, 16), dtype=torch.int64)
    targets = labels_to_hbc_targets(labels, codebook)
    output = model(image)
    losses = HBCMultiBranchLoss()(
        output.as_dict(),
        targets,
        branch_weights=stage.branch_weights,
    )
    optimizer.zero_grad(set_to_none=True)
    losses["total"].backward()
    torch.nn.utils.clip_grad_norm_(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        max_norm=5.0,
    )
    optimizer.step()
    print(
        {
            "stage": stage.name,
            "learning_rate": stage.learning_rate,
            "total_loss": float(losses["total"].detach()),
            "output_shapes": {
                key: tuple(value.shape) for key, value in output.as_dict().items()
            },
        }
    )


if __name__ == "__main__":
    main()
