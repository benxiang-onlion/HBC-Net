from __future__ import annotations

import os
import numpy as np

from nnunetv2.preprocessing.preprocessors.default_preprocessor import DefaultPreprocessor
from nnunetv2.nets.hbc_semantic9_codebook_total_seg import HBCSemantic9CodebookTotalSeg


class HBCSemantic9Preprocessor(DefaultPreprocessor):
    """Default nnU-Net preprocessing plus precomputed HBC-Sem9 binary maps.

    This version is designed for TotalSegmentator Sem9-144:

      root decoder  : 1 bit
      group decoder : 4 bits
      inner decoder : 4 bits

    The output segmentation stored in npz has 10 channels:
      channel 0: original integer label map
      channel 1: root foreground bit
      channel 2-5: group bits, 4-bit binary
      channel 6-9: inner bits, 4-bit Gray code

    This preserves standard nnU-Net spatial transforms because all maps remain
    in the segmentation tensor and are cropped/augmented together.
    """

    def __init__(self, verbose: bool = True):
        super().__init__(verbose=verbose)

        codebook_path = os.environ.get(
            "HBC_SEMANTIC9_CODEBOOK",
            "/code/hbcnet/codes/configs/totalseg117_semantic9_144_paper_gray_codebook.json",
        )

        self.hbc_codebook = HBCSemantic9CodebookTotalSeg.from_json(codebook_path)

        if self.hbc_codebook.num_total_bits != 9:
            raise ValueError(
                f"HBCSemantic9Preprocessor expects num_total_bits=9, "
                f"got {self.hbc_codebook.num_total_bits}"
            )

        if self.hbc_codebook.num_group_bits != 4:
            raise ValueError(
                f"HBCSemantic9Preprocessor expects num_group_bits=4, "
                f"got {self.hbc_codebook.num_group_bits}"
            )

        if self.hbc_codebook.num_inner_bits != 4:
            raise ValueError(
                f"HBCSemantic9Preprocessor expects num_inner_bits=4, "
                f"got {self.hbc_codebook.num_inner_bits}"
            )

    def modify_seg_fn(
        self,
        seg: np.ndarray,
        plans_manager,
        dataset_json: dict,
        configuration_manager,
    ) -> np.ndarray:
        if seg is None:
            return seg

        # seg from DefaultPreprocessor is usually [1, D, H, W].
        raw = seg.astype(np.int16, copy=False)

        # bits shape: [9, D, H, W]
        bits = self.hbc_codebook.labels_to_bits_numpy(raw).astype(np.int16, copy=False)

        expected_bits = self.hbc_codebook.num_total_bits
        if bits.shape[0] != expected_bits:
            raise RuntimeError(
                f"Expected {expected_bits} HBC bits, got bits shape {bits.shape}"
            )

        out = np.concatenate(
            [
                raw.astype(np.int16, copy=False),
                bits.astype(np.int16, copy=False),
            ],
            axis=0,
        )

        expected_channels = 1 + self.hbc_codebook.num_total_bits
        if out.shape[0] != expected_channels:
            raise RuntimeError(
                f"Expected output seg channels={expected_channels}, got {out.shape[0]}"
            )

        return out
