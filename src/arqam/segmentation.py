"""
Find digit boxes in an image of a full number.

Owner   : M1 (Ziad)
Sources : Task 2 pipeline.py + reflection.md, Section_1__NumPy (slicing, axis sums)
"""
# TODO (M1):
#   [ ] Otsu THRESH_BINARY_INV + findContours(RETR_EXTERNAL) + boundingRect
#   [ ] relative noise filter that KEEPS the Arabic zero (small dot inside the writing line)
#   [ ] merge boxes overlapping > 50% in x; split boxes wider than 1.6 x median (vertical projection)
#   [ ] sort left -> right by x

import numpy as np


def segment(image: np.ndarray):
    """CONTRACT 2 - returns (boxes, binary); boxes = [(x, y, w, h)] sorted left -> right."""
    raise NotImplementedError
