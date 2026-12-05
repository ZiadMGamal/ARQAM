from pathlib import Path
import random

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
EXTERNAL_RAW = DATA_DIR / "external" / "raw"
EXTERNAL_PNG = DATA_DIR / "external" / "madbase"
MADBASE_PARQUET_DIR = ROOT / "Dataset" / "data"
COLLECTED_DIR = DATA_DIR / "collected"
PROCESSED_DIR = DATA_DIR / "processed"
NUMBERS_TEST_DIR = DATA_DIR / "numbers_test"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
DEMO_IMAGES_DIR = ROOT / "demo" / "images"

IMG_SIZE=28
DIGIT_BOX=20
TRANSFER_SIZE=224
NUM_CLASSES= 10
SEED=42
CONF_THRESHOLD=0.60

ARABIC_INDIC= "٠١٢٣٤٥٦٧٨٩"
MODEL_NAMES=("cnn","resnet18")

DEVICE= "cuda" if torch.cuda.is_available() else "cpu"

CNN_WEIGHTS=MODELS_DIR / "arqam_cnn.pth"
RESNET_WEIGHTS= MODELS_DIR / "arqam_resnet18.pth"


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def to_arabic_indic(text) -> str:
    return "".join(ARABIC_INDIC[int(c)] if c.isdigit() else c for c in str(text))

def to_western(text) -> str:
    return "".join(str(int(c)) if c.isdigit() else c for c in str(text))
