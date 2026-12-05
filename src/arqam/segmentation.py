from dataclasses import dataclass
from pathlib import Path
import cv2
import numpy as np
from . import preprocessing

BIG_RATIO=0.45
LARGE_RATIO= 0.4
WIDE_CAP=1.2
ZERO_MIN=0.1
LINE_BAND=0.5
CHAIN_GAP=2.5
MERGE_OVERLAP= 0.5
TOUCH_GAP=0.15
PIECE_GAP=0.08
PIECES_WIDTH=1.0
SPLIT_RATIO= 1.6
UNIT_RANGE=(0.7,0.8)
CUT_WINDOW=0.6
CUT_BIAS=0.3
MIN_PART= 0.35
MIN_CONTRAST=40
MIN_PIXELS=4

@dataclass(eq=False)
class Box:
    x: int
    y: int
    mask: np.ndarray

    @property
    def w(self) -> int:
        return self.mask.shape[1]

    @property
    def h(self) -> int:
        return self.mask.shape[0]

    @property
    def right(self) -> int:
        return self.x+self.w

    @property
    def bottom(self) -> int:
        return self.y+self.h

    @property
    def cx(self) -> float:
        return self.x+self.w / 2

    @property
    def cy(self) -> float:
        return self.y+self.h / 2

    @property
    def size(self) -> int:
        return max(self.w,self.h)

    @property
    def rect(self) -> tuple:
        return int(self.x),int(self.y),int(self.w),int(self.h)


def to_image(image) -> np.ndarray:
    if isinstance(image,(str,Path)):
        image= _decode(np.fromfile(str(image),dtype=np.uint8),image)
    elif isinstance(image,(bytes,bytearray,memoryview)):
        image= _decode(np.frombuffer(image,dtype=np.uint8),"image bytes")
    elif hasattr(image,"getvalue") or hasattr(image,"read"):
        raw=image.getvalue() if hasattr(image,"getvalue") else image.read()
        image= _decode(np.frombuffer(raw,dtype=np.uint8),"uploaded file")
    image=np.asarray(image)
    if image.dtype == bool:
        image= image.astype(np.uint8)*255
    elif image.dtype == np.uint16:
        image= (image // 257).astype(np.uint8)
    elif image.dtype != np.uint8:
        image=image.astype(np.float32)
        if image.size and image.max() <= 1.0:
            image=image*255
        image= np.clip(np.round(image),0,255).astype(np.uint8)
    if image.ndim == 3 and image.shape[2] == 1:
        image= image[:,:,0]
    if image.ndim == 3 and image.shape[2] == 4:
        image= _flatten_alpha(image)
    if image.ndim not in (2,3) or (image.ndim == 3 and image.shape[2] != 3):
        raise ValueError(f"unsupported image shape: {image.shape}")
    return image

def _decode(data: np.ndarray,source) -> np.ndarray:
    image= cv2.imdecode(data,cv2.IMREAD_UNCHANGED) if data.size else None
    if image is None:
        raise ValueError(f"cannot read image: {source}")
    if image.ndim == 3:
        code= cv2.COLOR_BGRA2RGBA if image.shape[2] == 4 else cv2.COLOR_BGR2RGB
        image=cv2.cvtColor(image,code)
    return image

def _flatten_alpha(rgba: np.ndarray) -> np.ndarray:
    alpha= rgba[:,:,3:].astype(np.float32) / 255
    if alpha.min() >= 1:
        return rgba[:,:,:3].copy()
    rgb= rgba[:,:,:3].astype(np.float32)
    opaque= rgb[alpha[:,:,0] > 0.5]
    background= 255.0 if opaque.size == 0 or opaque.mean() < 128 else 0.0
    return np.round(rgb*alpha+background*(1-alpha)).astype(np.uint8)

def _to_gray(image: np.ndarray) -> np.ndarray:
    try:
        return preprocessing.to_gray(image)
    except NotImplementedError:
        return image if image.ndim == 2 else cv2.cvtColor(image,cv2.COLOR_RGB2GRAY)


def _binarize(gray: np.ndarray) -> np.ndarray:
    try:
        binary= preprocessing.binarize(gray,"otsu")
    except NotImplementedError:
        smooth= cv2.GaussianBlur(gray,(3,3),0)
        _,binary=cv2.threshold(smooth,0,255,cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)
    return np.where(np.asarray(binary) > 0,255,0).astype(np.uint8)

def to_binary(image) -> np.ndarray:
    gray= _to_gray(to_image(image))
    binary= _binarize(gray)
    ink=binary > 0
    if ink.mean() > 0.5:
        binary= cv2.bitwise_not(binary)
        ink= ~ink
    if not ink.any() or ink.all():
        return np.zeros_like(binary)
    if abs(float(gray[ink].mean())-float(gray[~ink].mean())) < MIN_CONTRAST:
        return np.zeros_like(binary)
    return binary


def _components(binary: np.ndarray) -> list:
    contours,_=cv2.findContours(binary,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    boxes=[]
    for contour in contours:
        x,y,w,h= cv2.boundingRect(contour)
        if w*h < MIN_PIXELS:
            continue
        mask=np.zeros((h,w),np.uint8)
        cv2.drawContours(mask,[contour],-1,255,cv2.FILLED,offset=(-x,-y))
        boxes.append(Box(x,y,cv2.bitwise_and(mask,binary[y:y+h,x:x+w])))
    return boxes


def _scale(boxes: list) -> float:
    scales= [min(b.size,WIDE_CAP*b.h) for b in boxes]
    return float(np.median([s for s in scales if s >= LARGE_RATIO*max(scales)]))


def _unit(boxes: list,ref: float) -> float:
    widths= [b.w for b in boxes if b.size >= BIG_RATIO*ref]
    return float(np.clip(np.median(widths),UNIT_RANGE[0]*ref,UNIT_RANGE[1]*ref))


def _writing_line(boxes: list):
    xs= np.array([b.cx for b in boxes])
    ys= np.array([b.cy for b in boxes])
    if len(boxes) < 2 or np.ptp(xs) < 1:
        level=float(np.median(ys))
        return lambda x: level
    slope,intercept= np.polyfit(xs,ys,1)
    return lambda x: slope*x+intercept


def _x_gap(a: Box,b: Box) -> float:
    return max(0,max(a.x,b.x)-min(a.right,b.right))


def _filter_noise(boxes: list) -> tuple:
    if not boxes:
        return [],0.0
    ref= _scale(boxes)
    big= [b for b in boxes if b.size >= BIG_RATIO*ref]
    line= _writing_line(big)
    candidates= [b for b in boxes
                  if b.size < BIG_RATIO*ref
                  and b.size >= ZERO_MIN*ref
                  and abs(b.cy-line(b.cx)) <= LINE_BAND*ref]
    kept= list(big)
    grew=True
    while grew and candidates:
        grew= False
        for box in list(candidates):
            if min(_x_gap(box,k) for k in kept) <= CHAIN_GAP*ref:
                kept.append(box)
                candidates.remove(box)
                grew=True
    return kept,ref


def _paste(box: Box,x0: int,y0: int,shape: tuple) -> np.ndarray:
    canvas= np.zeros(shape,np.uint8)
    canvas[box.y-y0:box.bottom-y0,box.x-x0:box.right-x0]= box.mask
    return canvas


def _touching(a: Box,b: Box,gap: float) -> bool:
    g= max(1,int(round(gap)))
    x0,y0= min(a.x,b.x)-g,min(a.y, b.y)-g
    shape= (max(a.bottom,b.bottom)+g-y0,max(a.right,b.right)+g-x0)
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*g+1,2*g+1))
    grown= cv2.dilate(_paste(a,x0,y0,shape),kernel)
    return bool(np.any((grown > 0) & (_paste(b,x0,y0,shape) > 0)))


def _union(a: Box, b: Box) -> Box:
    x0,y0= min(a.x,b.x),min(a.y,b.y)
    shape=(max(a.bottom,b.bottom)-y0,max(a.right,b.right)-x0)
    return Box(x0,y0,np.maximum(_paste(a,x0,y0,shape),_paste(b,x0,y0,shape)))


def _same_digit(a: Box, b: Box, ref: float) -> bool:
    small,large= sorted((a,b),key=lambda k: k.w*k.h)
    pad=TOUCH_GAP*ref
    overlap= min(a.right,b.right)-max(a.x,b.x)
    inside= (large.x-pad <= small.cx <= large.right+pad
              and large.y-pad <= small.cy <= large.bottom+pad)
    if overlap > MERGE_OVERLAP*min(a.w,b.w) or inside:
        return _touching(a,b,pad)
    pieces=(min(a.size,b.size) >= BIG_RATIO*ref
              and max(a.right,b.right)-min(a.x,b.x) <= PIECES_WIDTH*ref)
    return pieces and _touching(a,b,PIECE_GAP*ref)


def _merge(boxes: list,ref: float) -> list:
    boxes=sorted(boxes,key=lambda b: b.x)
    while True:
        pair= next(((i,j) for i in range(len(boxes)) for j in range(i+1,len(boxes))
                     if _same_digit(boxes[i],boxes[j],ref)),None)
        if pair is None:
            return boxes
        i,j=pair
        boxes[i]= _union(boxes[i],boxes.pop(j))
        boxes.sort(key=lambda b: b.x)


def _tight(x: int,y: int,mask: np.ndarray):
    rows=np.flatnonzero(mask.any(axis=1))
    cols=np.flatnonzero(mask.any(axis=0))
    if rows.size == 0:
        return None
    return Box(x+int(cols[0]),y+int(rows[0]),mask[rows[0]:rows[-1]+1,cols[0]:cols[-1]+1])


def _cut(box: Box, count: int):
    profile= np.convolve((box.mask > 0).sum(axis=0).astype(np.float32),np.ones(3) / 3,mode="same")
    step=box.w / count
    cuts,start= [],0
    for k in range(1,count):
        centre= k*step
        lo= max(start+int(MIN_PART*step),int(centre-CUT_WINDOW*step))
        hi= min(box.w-int(MIN_PART*step),int(np.ceil(centre+CUT_WINDOW*step)))
        if hi <= lo:
            return None
        window= profile[lo:hi]
        lows=np.flatnonzero(window == window.min())+lo
        start=int(lows[np.argmin(np.abs(lows-centre))])
        cuts.append(start)
    edges=[0]+cuts+[box.w]
    parts= [_tight(box.x+l,box.y,box.mask[:,l:r]) for l,r in zip(edges[:-1],edges[1:])]
    return parts if all(p is not None for p in parts) else None


def _split(boxes: list, ref: float) -> list:
    big= [b for b in boxes if b.size >= BIG_RATIO*ref]
    if not big:
        return boxes
    limit=SPLIT_RATIO*_unit(big,ref)
    rest= [b for b in big if b.w <= limit]
    if len(rest) == len(big):
        return boxes
    unit= _unit(rest,_scale(rest)) if rest else _unit(big,ref)
    out=[]
    for box in boxes:
        wide= box.size >= BIG_RATIO*ref and box.w > limit
        parts= _cut(box,max(2,int(box.w / unit+CUT_BIAS))) if wide else None
        out.extend(parts or [box])
    return sorted(out,key=lambda b: b.x)


def find_digits(binary: np.ndarray) -> list:
    kept,ref= _filter_noise(_components(binary))
    if not kept:
        return []
    return _split(_merge(kept,ref),ref)


def extract_digits(image) -> tuple:
    binary= to_binary(image)
    boxes=find_digits(binary)
    return [b.rect for b in boxes],binary,[b.mask for b in boxes]


def segment(image) -> tuple:
    boxes,binary,_= extract_digits(image)
    return boxes,binary
