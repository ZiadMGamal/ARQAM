import time
from functools import lru_cache
import cv2
import numpy as np
import torch
from . import preprocessing
from .config import CONF_THRESHOLD,DIGIT_BOX,IMG_SIZE,NUM_CLASSES,to_arabic_indic
from .models import load_model
from .segmentation import extract_digits


@lru_cache(maxsize=None)
def get_model(model_name: str):
    model,to_input= load_model(model_name)
    model.eval()
    return model,to_input


def normalize(crop: np.ndarray) -> np.ndarray:
    try:
        return preprocessing.normalize_digit(crop)
    except NotImplementedError:
        return _normalize(crop)


def _normalize(crop: np.ndarray) -> np.ndarray:
    out=np.zeros((IMG_SIZE,IMG_SIZE),np.float32)
    ys,xs=np.nonzero(crop)
    if xs.size == 0:
        return out
    digit= crop[ys.min():ys.max()+1,xs.min():xs.max()+1].astype(np.float32)
    h,w= digit.shape
    scale=DIGIT_BOX / max(h,w)
    nh,nw=max(1,int(round(h*scale))),max(1,int(round(w*scale)))
    digit= cv2.resize(digit,(nw,nh),interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    top,left=(IMG_SIZE-nh) // 2,(IMG_SIZE-nw) // 2
    out[top:top+nh,left:left+nw]= digit
    moments=cv2.moments(out)
    if moments["m00"] > 0:
        centre= (IMG_SIZE-1) / 2
        dx=centre-moments["m10"] / moments["m00"]
        dy=centre-moments["m01"] / moments["m00"]
        out= cv2.warpAffine(out,np.float32([[1,0,dx],[0,1,dy]]),(IMG_SIZE,IMG_SIZE))
    return np.clip(out / 255.0,0.0,1.0).astype(np.float32)


def classify(model,to_input,crops: list) -> np.ndarray:
    if not crops:
        return np.zeros((0,NUM_CLASSES),np.float32)
    device=next(model.parameters()).device
    tensors= [to_input(c) for c in crops]
    batch=torch.cat([t.unsqueeze(0) if t.dim() == 3 else t for t in tensors]).to(device)
    with torch.inference_mode():
        return torch.softmax(model(batch),dim=1).float().cpu().numpy()


def predict_number(image,model_name: str="cnn") -> dict:
    model,to_input= get_model(model_name)
    start= time.perf_counter()
    boxes,binary,masks= extract_digits(image)
    crops=[normalize(m) for m in masks]
    probs= classify(model,to_input,crops)
    raw=[str(int(i)) for i in probs.argmax(axis=1)]
    confidences= [float(p) for p in probs.max(axis=1)]
    digits=[d if c >= CONF_THRESHOLD else "?" for d,c in zip(raw,confidences)]
    ms=(time.perf_counter()-start)*1000
    number= "".join(digits)
    return {"number": number,"digits": digits,"confidences": confidences,
            "boxes": boxes,"crops": crops,"ms": ms,
            "raw_digits": raw,"arabic": to_arabic_indic(number),
            "binary": binary, "model": model_name}


def mock_predict_number(image,model_name: str="cnn") -> dict:
    crops= [np.zeros((IMG_SIZE,IMG_SIZE),dtype=np.float32) for _ in range(3)]
    binary= np.zeros((50,100),dtype=np.uint8)
    return {"number": "37?","digits": ["3", "7", "?"],"confidences": [0.98, 0.91, 0.55],
            "boxes": [(10,10,20,30),(40,10,20,30),(70,10,20,30)],
            "crops": crops,"ms": 12.0,
            "raw_digits": ["3", "7", "9"], "arabic": "٣٧?",
            "binary": binary, "model": model_name}
