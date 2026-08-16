"""Optional NumPy/NIfTI input-output helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(slots=True)
class Volume:
    data: np.ndarray
    affine: np.ndarray | None = None
    header: Any | None = None


def load_volume(path: str | Path) -> Volume:
    volume_path = Path(path)
    suffixes = "".join(volume_path.suffixes).lower()
    if volume_path.suffix.lower() == ".npy":
        return Volume(np.load(volume_path))
    if volume_path.suffix.lower() == ".npz":
        payload = np.load(volume_path)
        if "data" in payload:
            return Volume(payload["data"])
        if len(payload.files) != 1:
            raise ValueError("NPZ input must contain one array or a 'data' array")
        return Volume(payload[payload.files[0]])
    if suffixes.endswith(".nii") or suffixes.endswith(".nii.gz"):
        try:
            import nibabel as nib
        except ImportError as error:
            raise RuntimeError(
                "NIfTI support requires `pip install -e .[nifti]`"
            ) from error
        image = nib.load(str(volume_path))
        return Volume(
            np.asanyarray(image.dataobj),
            affine=np.asarray(image.affine),
            header=image.header.copy(),
        )
    raise ValueError(f"Unsupported volume format: {volume_path}")


def save_volume(path: str | Path, volume: Volume) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    suffixes = "".join(output_path.suffixes).lower()
    if output_path.suffix.lower() == ".npy":
        np.save(output_path, volume.data)
        return
    if output_path.suffix.lower() == ".npz":
        np.savez_compressed(output_path, data=volume.data)
        return
    if suffixes.endswith(".nii") or suffixes.endswith(".nii.gz"):
        try:
            import nibabel as nib
        except ImportError as error:
            raise RuntimeError(
                "NIfTI support requires `pip install -e .[nifti]`"
            ) from error
        affine = np.eye(4) if volume.affine is None else volume.affine
        image = nib.Nifti1Image(volume.data, affine=affine, header=volume.header)
        nib.save(image, str(output_path))
        return
    raise ValueError(f"Unsupported volume format: {output_path}")
