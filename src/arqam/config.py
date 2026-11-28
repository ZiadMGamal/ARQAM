"""
Shared constants and paths for the whole team.

Owner   : M1 (Ziad)
Sources : torch_tut_annotated.ipynb (device, separate seeds)
"""
from pathlib import Path
import random

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
EXTERNAL_RAW = DATA_DIR / "external" / "raw"
EXTERNAL_PNG = DATA_DIR / "external" / "madbase"
COLLECTED_DIR = DATA_DIR / "collected"
PROCESSED_DIR = DATA_DIR / "processed"
NUMBERS_TEST_DIR = DATA_DIR / "numbers_test"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

IMG_SIZE = 28            # CNN input (MNIST / MADBase format)
DIGIT_BOX = 20           # digit is resized into 20x20 then centred in 28x28
TRANSFER_SIZE = 224      # ResNet18 input
NUM_CLASSES = 10
SEED = 42
CONF_THRESHOLD = 0.60    # below this a digit is shown as "?"

ARABIC_INDIC = "٠١٢٣٤٥٦٧٨٩"   # index i  <->  folder "i"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

CNN_WEIGHTS = MODELS_DIR / "arqam_cnn.pth"
RESNET_WEIGHTS = MODELS_DIR / "arqam_resnet18.pth"


def set_seed(seed: int = SEED) -> None:
    """NumPy and Torch have independent random generators - seed both."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
