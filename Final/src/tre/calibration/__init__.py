"""Calibration layer - Confidence calibration utilities."""

from tre.calibration.isotonic import (
    CalibrationDataset,
    extract_calibration_dataset,
    _to_probability,
)

__all__ = [
    "CalibrationDataset",
    "extract_calibration_dataset",
    "_to_probability",
]
