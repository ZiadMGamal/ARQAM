from pathlib import Path
import cv2
import numpy as np
from matplotlib.figure import Figure
from .config import CONF_THRESHOLD,to_arabic_indic
from .segmentation import to_image

GOOD=(40,167,69)
WEAK=(220,53,69)
PLAIN=(13,110,253)
TEXT=(255, 255, 255)
FONT=cv2.FONT_HERSHEY_SIMPLEX
MIN_HEIGHT=240


def to_rgb(image) -> np.ndarray:
    image=to_image(image)
    if image.ndim == 2:
        return cv2.cvtColor(image,cv2.COLOR_GRAY2RGB)
    return image.copy()


def confidence_color(confidence) -> tuple:
    if confidence is None:
        return PLAIN
    return GOOD if confidence >= CONF_THRESHOLD else WEAK


def _pick(values,i):
    return None if values is None else values[i]


def _put_label(canvas,text,centre_x,baseline,font_scale,thickness,color,filled) -> None:
    (tw,th),tb=cv2.getTextSize(text,FONT,font_scale,thickness)
    tx=int(np.clip(centre_x-tw // 2,1, max(1,canvas.shape[1]-tw-2)))
    if filled:
        cv2.rectangle(canvas,(tx-thickness,baseline-th-thickness),(tx+tw+thickness,baseline+tb),
                      color,cv2.FILLED)
        color=TEXT
    cv2.putText(canvas,text,(tx,baseline),FONT,font_scale,color,thickness,cv2.LINE_AA)


def draw_boxes(image: np.ndarray,boxes,digits=None,confidences=None) -> np.ndarray:
    rgb= to_rgb(image)
    scale=max(1.0,MIN_HEIGHT / rgb.shape[0])
    if scale > 1:
        rgb= cv2.resize(rgb,None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC)
    ref= float(np.median([max(b[2],b[3]) for b in boxes]))*scale if len(boxes) else rgb.shape[0] / 3
    thickness=max(1,int(round(ref / 40)))
    large,small= max(0.5,ref / 90),max(0.4,ref / 150)
    thin= max(1,thickness-1)
    (_,lh),lb= cv2.getTextSize("0",FONT,large,thickness)
    (_,sh),sb=cv2.getTextSize("0",FONT,small,thin)
    top,bottom= lh+lb+4*thickness,sh+sb+4*thickness
    background= 255 if rgb.mean() > 127 else 0
    canvas=np.full((top+rgb.shape[0]+bottom,rgb.shape[1],3),background,np.uint8)
    canvas[top:top+rgb.shape[0]]=rgb
    for i,(x,y,w,h) in enumerate(boxes):
        color= confidence_color(_pick(confidences,i))
        p0= (int(round(x*scale)),int(round(y*scale))+top)
        p1= (int(round((x+w)*scale))-1,int(round((y+h)*scale))+top-1)
        cv2.rectangle(canvas,p0,p1,color,thickness)
        centre= (p0[0]+p1[0]) // 2
        digit= _pick(digits,i)
        head=str(i+1) if digit is None else str(digit)
        _put_label(canvas,head,centre,p0[1]-2*thickness-lb,large,thickness,color,True)
        if digit is not None:
            _put_label(canvas,str(i+1),centre,p1[1]+2*thickness+sh,small,thin,color,False)
    return canvas


def _caption(i: int,digit,confidence) -> str:
    if digit is not None and confidence is not None:
        return f"{digit} {confidence:.0%}"
    if confidence is not None:
        return f"{confidence:.0%}"
    if digit is not None:
        return str(digit)
    return f"#{i+1}"


def crops_grid(crops,digits=None,confidences=None,cell: int=84,columns: int=10) -> np.ndarray:
    n= len(crops)
    gap=max(6,cell // 10)
    caption=int(cell*0.42)
    cols= max(1,min(n,columns))
    rows= max(1,-(-n // cols))
    grid=np.full((gap+rows*(cell+caption+gap),gap+cols*(cell+gap),3),255,np.uint8)
    font_scale= cell / 140
    thickness=max(1,cell // 50)
    for i,crop in enumerate(crops):
        r,c= divmod(i,cols)
        x,y=gap+c*(cell+gap),gap+r*(cell+caption+gap)
        tile= np.asarray(crop,np.float32)
        if tile.size and tile.max() > 1:
            tile= tile / 255
        tile=cv2.resize(np.clip(tile*255,0,255).astype(np.uint8),(cell,cell),
                          interpolation=cv2.INTER_NEAREST)
        grid[y:y+cell,x:x+cell]=tile[:,:,None]
        confidence= _pick(confidences,i)
        color= confidence_color(confidence)
        cv2.rectangle(grid,(x-2,y- 2),(x+cell+1,y + cell+1),color,2)
        text= _caption(i, _pick(digits,i),confidence)
        (tw,th),_=cv2.getTextSize(text,FONT, font_scale,thickness)
        cv2.putText(grid,text,(x+(cell-tw) // 2,y+cell+(caption+th) // 2),
                    FONT,font_scale,color,thickness,cv2.LINE_AA)
    return grid


def summary(result: dict,label=None,title=None) -> str:
    parts= [title] if title else []
    if result.get("number") is not None:
        parts.append(f"predicted {result.get('arabic') or to_arabic_indic(result['number'])} ({result['number']})")
        if result.get("model"):
            parts.append(result["model"])
        if result.get("ms") is not None:
            parts.append(f"{result['ms']:.1f} ms")
    else:
        parts.append(f"{len(result['boxes'])} digit boxes")
    if label is not None:
        parts.append(f"label {to_arabic_indic(label)} ({label})")
        if result.get("number") is not None:
            parts.append("✓" if result["number"] == label else "✗")
        else:
            parts.append("✓ count" if len(result["boxes"]) == len(label) else "✗ count")
    return "  ·  ".join(parts)


def pipeline_panels(image,result: dict) -> list:
    boxes= result["boxes"]
    digits,confidences= result.get("digits"),result.get("confidences")
    panels=[("Input+digit boxes",draw_boxes(image,boxes,digits,confidences))]
    if result.get("binary") is not None:
        panels.append(("Otsu threshold+digit boxes",draw_boxes(result["binary"],boxes,digits,confidences)))
    panels.append(("Normalized 28x28 crops (model input)",crops_grid(result["crops"],digits,confidences)))
    return panels


def save_pipeline_figure(image,result: dict,path,label=None,title=None,width: float=10.0) -> Path:
    panels= pipeline_panels(image,result)
    ratios=[p.shape[0] / p.shape[1] for _,p in panels]
    fig= Figure(figsize=(width,width*sum(ratios)+0.45*len(panels)+0.7),dpi=120)
    axes= np.atleast_1d(fig.subplots(len(panels),1,gridspec_kw={"height_ratios": ratios}))
    for ax,(name,panel) in zip(axes,panels):
        ax.imshow(panel)
        ax.set_title(name,fontsize=10,loc="left")
        ax.axis("off")
    fig.suptitle(summary(result,label,title),fontsize=13)
    fig.tight_layout()
    path= Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(path,bbox_inches="tight")
    return path
