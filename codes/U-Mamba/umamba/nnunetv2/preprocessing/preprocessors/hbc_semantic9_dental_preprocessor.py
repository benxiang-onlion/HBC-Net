from __future__ import annotations

import os
import numpy as np

from nnunetv2.preprocessing.preprocessors.default_preprocessor import DefaultPreprocessor
from nnunetv2.nets.hbc_semantic9_codebook_dental import HBCSemantic9CodebookDental


class HBCSemantic9DentalPreprocessor(DefaultPreprocessor):
    """Default nnU-Net preprocessing plus Dental Sem8-as-Sem9 binary maps.

    Output segmentation stored in npz has 10 channels:
      channel 0: original integer label map
      channel 1: root foreground bit
      channel 2: dummy group MSB, always 0
      channel 3-5: original 3 dental group bits
      channel 6-9: 4 inner/leaf bits

    The target is still Sem9-compatible:
      root decoder  : 1 bit
      group decoder : 4 bits
      leaf decoder  : 4 bits
    """

    def __init__(self, verbose: bool = True):
        super().__init__(verbose=verbose)

        codebook_path = (
            os.environ.get("HBC_SEMANTIC9_DENTAL_CODEBOOK")
            or os.environ.get("HBC_SEMANTIC9_CODEBOOK")
            or os.environ.get("HBC_SEMANTIC8_CODEBOOK")
            or "/code/hbcnet/codes/configs/toothfairy3_semantic8_codebook.json"
        )
        self.hbc_codebook = HBCSemantic9CodebookDental.from_json(codebook_path)

        if self.hbc_codebook.num_total_bits != 9:
            raise ValueError(f"HBCSemantic9DentalPreprocessor expects num_total_bits=9, got {self.hbc_codebook.num_total_bits}")
        if self.hbc_codebook.num_group_bits != 4:
            raise ValueError(f"HBCSemantic9DentalPreprocessor expects num_group_bits=4, got {self.hbc_codebook.num_group_bits}")
        if self.hbc_codebook.num_inner_bits != 4:
            raise ValueError(f"HBCSemantic9DentalPreprocessor expects num_inner_bits=4, got {self.hbc_codebook.num_inner_bits}")

    def modify_seg_fn(self, seg: np.ndarray, plans_manager, dataset_json: dict, configuration_manager) -> np.ndarray:
        if seg is None:
            return seg

        raw = seg.astype(np.int16, copy=False)
        bits = self.hbc_codebook.labels_to_bits_numpy(raw).astype(np.int16, copy=False)

        expected_bits = self.hbc_codebook.num_total_bits
        if bits.shape[0] != expected_bits:
            raise RuntimeError(f"Expected {expected_bits} HBC bits, got bits shape {bits.shape}")

        out = np.concatenate([raw.astype(np.int16, copy=False), bits.astype(np.int16, copy=False)], axis=0)

        expected_channels = 1 + self.hbc_codebook.num_total_bits
        if out.shape[0] != expected_channels:
            raise RuntimeError(f"Expected output seg channels={expected_channels}, got {out.shape[0]}")

        return out


HBCSemantic9DentalAs9Preprocessor = HBCSemantic9DentalPreprocessor

__all__ = ["HBCSemantic9DentalPreprocessor", "HBCSemantic9DentalAs9Preprocessor"]
