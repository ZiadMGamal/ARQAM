"""
predict_number: image -> full number, works with any model name.

Owner   : M1 (Ziad)
Sources : Task 2 predict_number, CNN step-by-step (softmax/argmax), pytorch_simple_classification
"""
# TODO (M1):
#   [ ] segment -> crop -> normalize_digit -> load_model(name).to_input -> softmax
#   [ ] digits with confidence < CONF_THRESHOLD become '?'
#   [ ] measure time in ms

import numpy as np


def predict_number(image: np.ndarray, model_name: str = "cnn") -> dict:
    """CONTRACT 4 - returns
    {"number": str, "digits": list[str], "confidences": list[float],
     "boxes": list[tuple], "crops": list[np.ndarray], "ms": float}
    """
    raise NotImplementedError


def mock_predict_number(image: np.ndarray, model_name: str = "cnn") -> dict:
    """Fake result with the real shape - lets M5 build the app before the pipeline is ready."""
    crops = [np.zeros((28, 28), dtype=np.float32) for _ in range(3)]
    return {"number": "379", "digits": ["3", "7", "9"], "confidences": [0.98, 0.91, 0.55],
            "boxes": [(10, 10, 20, 30), (40, 10, 20, 30), (70, 10, 20, 30)],
            "crops": crops, "ms": 12.0}
