"""
Turn predict_number() output into images for the Streamlit web app (Option A).

Owner   : M1 (Ziad)
Sources : Task 2 save_pipeline_figure, project Phase 4 Option A
"""
# TODO (M1):
#   [ ] draw_boxes(image, boxes, digits, confidences) -> RGB image with numbered boxes + predictions (cv2.rectangle / cv2.putText)
#   [ ] crops_grid(crops, digits, confidences) -> one image of all 28x28 crops with prediction + confidence under each
#   [ ] colour low-confidence digits (< CONF_THRESHOLD) differently
import numpy as np


def draw_boxes(image: np.ndarray, boxes, digits, confidences) -> np.ndarray:
    raise NotImplementedError


def crops_grid(crops, digits, confidences) -> np.ndarray:
    raise NotImplementedError
