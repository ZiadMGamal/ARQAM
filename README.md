# ARQAM - أرقام
**A**utomated **R**ecognition of **Q**uill-written **A**rabic-Indic **M**ulti-digit numbers

Computer Graphics & Vision - Final Project 2026.
The system reads a handwritten Arabic-Indic number (٠١٢٣٤٥٦٧٨٩) from an image uploaded to a
Streamlit web app (Option A), segments it into digits, recognises each digit, and joins them into the
full number. It compares a **Custom CNN** (ArqamNet) with a **Transfer Learning** model (ResNet18).

## Team
| # | Name | ID | Role |
|---|------|----|------|
| 01 | زياد محمد جمال محمود | 4241025 | Team Lead - Segmentation & Pipeline |
| 02 | عبدالرحمن جمال عبدالنبى مبارك | 4241021 | Data Engineering |
| 03 | اندرو رمسيس القس بشاي سمعان | 4241052 | Preprocessing & Custom CNN |
| 04 | عبدالله محمد حمدون | 4241035 | Transfer Learning & Benchmark |
| 05 | عبدالرحمن مصطفى محمد عبدالرحمن | 4241044 | App & OpenGL Graphics |

## Installation  (M5 completes)
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
```
GLUT on Windows 64-bit: the course `glut32.dll` is 32-bit - use a 64-bit freeglut DLL next to `app/glut_pad.py`.

## Data  (M2 completes)
- External: MADBase (60,000 train / 10,000 test, 28x28) - raw files in `data/external/raw/`
- Collected: 15 writers (W01-W15), split **by writer** - see `data/README_DATA.md`
- Google Drive link: _TODO_

## Reproduce
```bash
python scripts/prepare_external.py     # MADBase -> PNG folders
python scripts/split_dataset.py        # build data/processed + splits_manifest.csv
python scripts/train_cnn.py            # -> models/arqam_cnn.pth
python scripts/train_transfer.py       # -> models/arqam_resnet18.pth   (Colab GPU)
python scripts/benchmark.py            # -> reports/
```

## Run the application
```bash
streamlit run app/streamlit_app.py     # Option A - web app (the application)
python app/glut_pad.py                 # OpenGL drawing pad: collect samples / export PNGs to upload
```

## Segmentation & recognition pipeline  (M1)
One call turns an image of a full number into the number, with the same code for both models:
```python
from arqam.pipeline import predict_number

result = predict_number("demo/images/number.png", "cnn")
result["number"], result["arabic"], result["digits"], result["confidences"], result["ms"]
```
`predict_number(image, model_name)` accepts a file path, NumPy array (gray / RGB / RGBA), PIL image, raw bytes
or a Streamlit upload, and `model_name` is `"cnn"` or `"resnet18"`. It returns
`number`, `digits`, `confidences`, `boxes`, `crops`, `ms` plus `raw_digits`, `arabic`, `binary` and `model`.
A digit whose softmax confidence is below `CONF_THRESHOLD = 0.60` is returned as `?`.

How an image is read (`src/arqam/segmentation.py`):
1. Grayscale + Otsu `THRESH_BINARY_INV` (white-on-black inputs such as GLUT exports are inverted automatically; blank images return no digits).
2. `findContours(RETR_EXTERNAL)` + `boundingRect`; every box keeps the mask of its own ink.
3. Noise filter that keeps the Arabic zero: small shapes survive only if they sit on the writing line fitted through the large digits, so a dot inside the line is `٠` and a dot outside it is dirt.
4. Merge pieces of one digit (overlap > 50% in x and ink within reach), split boxes wider than 1.6 x the median digit width at the minima of the vertical projection `np.sum(axis=0)`.
5. Sort left to right (Arabic-Indic numbers are read left to right), crop each digit from its own mask and pass it to `normalize_digit`.

`src/arqam/visualize.py` turns the result into images for the web app: `draw_boxes` (numbered boxes + prediction),
`crops_grid` (28x28 crops with prediction and confidence, weak digits in red) and `save_pipeline_figure`.

Robustness test images come from `arqam.synth.make_test_number(digits, gap, noise, tilt, blur)`, built from MADBase test
digits with touching strokes (negative `gap`), paper noise and dust, tilt up to +-10 degrees and blur.
The command below writes `reports/figures/pipeline_{clean,touching,noise,tilt}.png` and `reports/segmentation_results.csv`:
```bash
python scripts/segmentation_report.py
```

## Results
See `reports/comparison_report.md`.

## References
- E. A. El-Sherif & S. Abdelazeem (2007). A Two-Stage System for Arabic Handwritten Digit Recognition Tested on a New Large Database. (MADBase)
- A. El-Sawy, H. El-Bakry & M. Loey (2016). CNN for Handwritten Arabic Digits Recognition Based on LeNet-5. (Kaggle copy AHDD1)
- K. He, X. Zhang, S. Ren & J. Sun (2016). Deep Residual Learning for Image Recognition. CVPR. (ResNet18, torchvision weights)
