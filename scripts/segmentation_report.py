import argparse
import sys
import time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd
from matplotlib import font_manager
from PIL import Image,ImageDraw,ImageFont
from arqam.config import FIGURES_DIR,REPORTS_DIR,SEED
from arqam.pipeline import normalize,predict_number
from arqam.segmentation import extract_digits,segment
from arqam.synth import CASES, case_params,make_suite,make_test_number
from arqam.visualize import save_pipeline_figure

ZERO_SHARE=0.4
PRINTED= ["١٠٣٧٩", "٢٠٠٥", "١٠٠٠", "٢٠٢٦", "٥٠٥", "٠", "٩٨٧٦٥٤٣٢١٠"]

FIGURE_CASES={
    "clean": {"gap": 8},
    "touching": {"gap": [8,8,-1,-1]},
    "noise": {"gap": 8,"noise": True},
    "tilt": {"gap": 8,"tilt": 8.0},
}


def analyse(image,model_name: str) -> dict:
    try:
        return predict_number(image,model_name)
    except (NotImplementedError,FileNotFoundError) as error:
        print(f"  model '{model_name}' not available ({type(error).__name__}) - segmentation only")
        boxes,binary,masks= extract_digits(image)
        return {"boxes": boxes,"binary": binary,"crops": [normalize(m) for m in masks]}


def make_figures(number: str,model_name: str,seed: int) -> None:
    for case,params in FIGURE_CASES.items():
        gap= params["gap"]
        if isinstance(gap,list) and len(gap) != len(number)-1:
            params= {**params, "gap": [-1]*(len(number)-1)}
        image,label= make_test_number(number,seed=seed,**params)
        result= analyse(image,model_name)
        path=save_pipeline_figure(image,result,FIGURES_DIR / f"pipeline_{case}.png",label=label,title=case)
        print(f"{case:9s} boxes={len(result['boxes'])}/{len(label)} -> {path.relative_to(path.parents[2])}")


def zero_suite(case: str,count: int,seed: int) -> list:
    rng= np.random.default_rng(seed)
    suite=[]
    while len(suite) < count:
        n= int(rng.integers(2,7))
        digits=np.where(rng.random(n) < ZERO_SHARE,0,rng.integers(1,10,n))
        params= case_params(case,rng,n)
        if digits.any():
            suite.append(make_test_number(digits,seed=int(rng.integers(2 ** 31)),**params))
    return suite


def score(case: str,suite: list) -> dict:
    start=time.perf_counter()
    found=np.array([len(segment(image)[0]) for image,_ in suite])
    ms= (time.perf_counter()-start)*1000 / len(suite)
    sizes= np.array([len(label) for _,label in suite])
    zero= np.array(["0" in label for _,label in suite])
    hits = found == sizes
    return {"case": case,"images": len(suite),
            "zeros": int(sum(label.count("0") for _,label in suite)),
            "count_accuracy": round(float(hits.mean()),3),
            "zero_count_accuracy": round(float(hits[zero].mean()),3) if zero.any() else None,
            "under_split": int((found < sizes).sum()), "over_split": int((found > sizes).sum()),
            "ms_per_image": round(ms,2)}


def printed_check() -> pd.DataFrame:
    font=ImageFont.truetype(font_manager.findfont("DejaVu Sans"),120)
    rows=[]
    for text in PRINTED:
        canvas= Image.new("L",(int(font.getlength(text))+80,200),245)
        ImageDraw.Draw(canvas).text((40,20),text,fill=20,font=font)
        found= len(segment(np.array(canvas))[0])
        rows.append({"number": text,"digits": len(text),"boxes": found,"correct": found == len(text)})
    return pd.DataFrame(rows)


def evaluate(count: int,seed: int) -> tuple:
    standard= pd.DataFrame([score(case,make_suite(case,count=count,seed=seed)) for case in CASES])
    zeros = pd.DataFrame([score(case,zero_suite(case,count,seed)) for case in CASES])
    return standard,zeros


def main() -> None:
    parser= argparse.ArgumentParser()
    parser.add_argument("--number",default="10379")
    parser.add_argument("--model",default="cnn")
    parser.add_argument("--count",type=int,default=200)
    parser.add_argument("--seed",type=int,default=SEED)
    args= parser.parse_args()
    make_figures(args.number,args.model,args.seed)
    if args.count > 0:
        standard, zeros=evaluate(args.count,args.seed)
        REPORTS_DIR.mkdir(parents=True,exist_ok=True)
        standard.to_csv(REPORTS_DIR / "segmentation_results.csv",index=False)
        zeros.to_csv(REPORTS_DIR / "segmentation_zero_stress.csv",index=False)
        printed=printed_check()
        printed.to_csv(REPORTS_DIR / "segmentation_printed.csv",index=False,encoding="utf-8")
        print(standard.to_string(index=False))
        print()
        print(zeros.to_string(index=False))
        print()
        print(f"printed numbers (DejaVu Sans): {int(printed['correct'].sum())}/{len(printed)} segmented correctly")


if __name__ == "__main__":
    main()
