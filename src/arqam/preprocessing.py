"""
Image preprocessing shared by training data AND inference (same function both ways).

Owner   : M3 (Andrew)
Sources : Task 2 prepare_digit, Section_1__NumPy (uint8 overflow)
"""
# TODO (M3):
#   [ ] to_gray(image) -> uint8 gray
#   [ ] binarize(gray, method='otsu'|'adaptive') -> white ink on black
#   [ ] denoise(binary) -> medianBlur 3x3 + morphological opening
#   [ ] normalize_digit(binary_crop) -> float32 (28, 28) in [0, 1]: crop to ink, 20x20 keep ratio, centre of mass in 28x28

import numpy as np


def to_gray(image: np.ndarray) -> np.ndarray:
    raise NotImplementedError


def binarize(gray: np.ndarray, method: str = "otsu") -> np.ndarray:
    raise NotImplementedError


def denoise(binary: np.ndarray) -> np.ndarray:
    raise NotImplementedError


def normalize_digit(binary_crop: np.ndarray) -> np.ndarray:
    """CONTRACT 1 - returns ndarray (28, 28) float32 in [0, 1]. Used by M1 and M2."""
    raise NotImplementedError
