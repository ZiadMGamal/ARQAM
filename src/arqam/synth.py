import io
from functools import lru_cache
import cv2
import numpy as np
import pandas as pd
from PIL import Image
from .config import DIGIT_BOX,IMG_SIZE,MADBASE_PARQUET_DIR,SEED

PAPER= 238
INK=25
MARGIN=14
INK_LEVEL=40
ZERO_SIZE=(0.2,0.32)
ZERO_JITTER=2
ZERO_GAP= 2
TOUCH_SHARE=0.5
CASES= ("clean","touching","noise","tilt","blur")


@lru_cache(maxsize=2)
def load_bank(split: str ="test") -> dict:
    files= sorted(MADBASE_PARQUET_DIR.glob(f"{split}-*.parquet"))
    if not files:
        raise FileNotFoundError(f"no MADBase {split} parquet in {MADBASE_PARQUET_DIR}")
    frame=pd.concat([pd.read_parquet(f) for f in files],ignore_index=True)
    bank= {d: [] for d in range(10)}
    for image,label in zip(frame["image"],frame["label"]):
        bank[int(label)].append(np.array(Image.open(io.BytesIO(image["bytes"])).convert("L")))
    return {d: np.stack(images) for d,images in bank.items()}


def parse_digits(digits) -> list:
    if isinstance(digits,(int,np.integer)):
        digits= str(int(digits))
    try:
        values=[int(str(d)) for d in digits]
    except (TypeError,ValueError):
        values=[]
    if not values or any(v < 0 or v > 9 for v in values):
        raise ValueError(f"digits must be a sequence of 0-9,got {digits!r}")
    return values


def _ink_columns(sample: np.ndarray) -> np.ndarray:
    cols= np.flatnonzero(sample.max(axis=0) > INK_LEVEL)
    return sample[:,cols[0]:cols[-1]+1] if cols.size else sample


def _zero_dot(sample: np.ndarray,rng: np.random.Generator) -> np.ndarray:
    ys,xs= np.nonzero(sample > INK_LEVEL)
    blob=sample[ys.min():ys.max()+1,xs.min():xs.max()+1] if xs.size else sample
    size= max(3.0,rng.uniform(*ZERO_SIZE)*DIGIT_BOX)
    h,w=blob.shape
    scale= size / max(h,w)
    blob=cv2.resize(blob,(max(2,int(round(w*scale))),max(2,int(round(h*scale)))),
                      interpolation=cv2.INTER_AREA)
    tile= np.zeros((IMG_SIZE,blob.shape[1]),np.uint8)
    top=int(round(IMG_SIZE / 2-blob.shape[0] / 2+rng.uniform(-ZERO_JITTER,ZERO_JITTER)))
    top=int(np.clip(top,0,IMG_SIZE-blob.shape[0]))
    tile[top:top+blob.shape[0]]= blob
    return tile


def _strip(tiles: list,gaps: list) -> np.ndarray:
    positions=[0]
    for tile,gap in zip(tiles,gaps):
        positions.append(max(positions[-1]+1,positions[-1]+tile.shape[1]+gap))
    width= max(p+t.shape[1] for p,t in zip(positions,tiles))
    strip= np.zeros((IMG_SIZE,width),np.uint8)
    for p,tile in zip(positions,tiles):
        strip[:,p:p+tile.shape[1]]=np.maximum(strip[:,p:p+tile.shape[1]],tile)
    return strip


def _rotate(image: np.ndarray,angle: float,fill: float) -> np.ndarray:
    h,w= image.shape
    matrix=cv2.getRotationMatrix2D((w / 2,h / 2),angle,1.0)
    cos,sin= abs(matrix[0,0]),abs(matrix[0,1])
    nw,nh=int(np.ceil(h*sin+w*cos)),int(np.ceil(h*cos+w*sin))
    matrix[0,2]+=nw / 2-w / 2
    matrix[1,2]+=nh / 2-h / 2
    return cv2.warpAffine(image,matrix,(nw,nh),flags=cv2.INTER_LINEAR,borderValue=fill)


def _add_noise(paper: np.ndarray,rng: np.random.Generator,scale: int) -> np.ndarray:
    h,w= paper.shape
    texture=cv2.GaussianBlur(rng.normal(0,1,(h,w)).astype(np.float32),(0,0),2.0*scale)
    texture*=6.0 / max(float(texture.std()),1e-6)
    paper= paper+texture+rng.normal(0,6,(h,w)).astype(np.float32)
    for _ in range(int(rng.integers(20,50))):
        centre= (int(rng.integers(0,w)),int(rng.integers(0,h)))
        radius= max(1,int(round(rng.uniform(0.25,0.6)*scale)))
        cv2.circle(paper,centre,radius,float(rng.uniform(80,170)),cv2.FILLED)
    band= max(2,int(0.5*MARGIN*scale))
    for _ in range(int(rng.integers(1,3))):
        top= bool(rng.integers(0,2))
        y=int(rng.integers(0,band)) if top else int(rng.integers(h-band,h))
        centre=(int(rng.integers(0,w)),y)
        radius= max(2,int(round(rng.uniform(1.0,1.8)*scale)))
        cv2.circle(paper,centre,radius,float(rng.uniform(30,90)),cv2.FILLED)
    return paper


def _pair_gaps(values: list,gap) -> list:
    gaps=[int(g) for g in gap] if np.ndim(gap) else [int(gap)]*(len(values)-1)
    if len(gaps) != len(values)-1:
        raise ValueError(f"need {len(values)-1} gaps for {len(values)} digits,got {len(gaps)}")
    return [max(g,ZERO_GAP) if 0 in pair else g for g,pair in zip(gaps,zip(values,values[1:]))]


def make_test_number(digits,gap=10,noise=False,tilt=0.0,blur=0.0,scale=3,seed=None,split="test"):
    rng= np.random.default_rng(seed)
    bank=load_bank(split)
    values=parse_digits(digits)
    tiles=[]
    for d in values:
        sample= bank[d][int(rng.integers(len(bank[d])))]
        tiles.append(_zero_dot(sample, rng) if d == 0 else _ink_columns(sample))
    strip= np.pad(_strip(tiles,_pair_gaps(values,gap)),MARGIN)
    if scale != 1:
        strip= cv2.resize(strip,None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC)
    paper= PAPER-strip.astype(np.float32) / 255*(PAPER-INK)
    if tilt:
        paper= _rotate(paper,float(tilt),PAPER)
    if noise:
        paper= _add_noise(paper,rng,scale)
    if blur:
        paper= cv2.GaussianBlur(paper,(0,0),float(blur)*scale)
    image=np.clip(np.round(paper),0,255).astype(np.uint8)
    return image,"".join(str(v) for v in values)


def _touching_gaps(n: int,rng: np.random.Generator) -> list:
    touch= rng.random(n-1) < TOUCH_SHARE
    if n > 1 and not touch.any():
        touch[int(rng.integers(n - 1))]=True
    return [int(rng.integers(-3,0)) if t else int(rng.integers(4,11)) for t in touch]


def case_params(case: str,rng: np.random.Generator,n: int = 4) -> dict:
    gap=int(rng.integers(4,11))
    if case == "clean":
        return {"gap": gap}
    if case == "touching":
        return {"gap": _touching_gaps(n,rng)}
    if case == "noise":
        return {"gap": gap,"noise": True}
    if case == "tilt":
        return {"gap": gap,"tilt": float(rng.choice([-1,1])*rng.uniform(4,10))}
    if case == "blur":
        return {"gap": gap,"blur": float(rng.uniform(0.6,1.2))}
    raise ValueError(f"unknown case: {case} (choose from {CASES})")


def make_suite(case: str,count: int=100,length=(3,6),seed: int=SEED) -> list:
    rng=np.random.default_rng(seed)
    suite=[]
    for _ in range(count):
        n=int(rng.integers(length[0],length[1]+1))
        digits= rng.integers(0,10,n)
        params=case_params(case,rng,n)
        suite.append(make_test_number(digits,seed=int(rng.integers(2 ** 31)),**params))
    return suite
