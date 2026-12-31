"""
Base classes and utilities for camera calibration.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional
import numpy as np


@dataclass
class CalibrationResult:
    """Results from a calibration operation."""
    success: bool
    message: str
    parameters: dict
    timestamp: float


class BaseCalibrator(ABC):
    """Abstract base class for calibrators."""

    @property
    @abstractmethod
    def calibrator_type(self) -> str:
        """Type of calibration (color, geometry)."""
        pass

    @abstractmethod
    async def calibrate(self, images: list[np.ndarray]) -> CalibrationResult:
        """Perform calibration on provided images."""
        pass

    @abstractmethod
    def get_correction_matrix(self) -> np.ndarray:
        """Get the correction matrix/parameters from calibration."""
        pass


@dataclass
class ColorCalibrationParams:
    """Parameters for color calibration."""
    color_matrix: np.ndarray  # 3x3 color correction matrix
    white_balance: tuple[float, float, float]  # RGB multipliers
    gamma: float = 2.2

    def to_dict(self) -> dict:
        return {
            'color_matrix': self.color_matrix.tolist(),
            'white_balance': self.white_balance,
            'gamma': self.gamma
        }


@dataclass
class GeometricCalibrationParams:
    """Parameters for geometric calibration."""
    camera_matrix: np.ndarray  # Intrinsic matrix
    distortion_coeffs: np.ndarray  # Distortion coefficients
    rotation_vectors: list[np.ndarray]
    translation_vectors: list[np.ndarray]

    def to_dict(self) -> dict:
        return {
            'camera_matrix': self.camera_matrix.tolist(),
            'distortion_coeffs': self.distortion_coeffs.tolist()
        }
