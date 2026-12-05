# Segmentation & Recognition Pipeline (M1 - Ziad Mohamed Gamal)

## Goal
Turn one image of a handwritten Arabic-Indic number into the number as text, with the same code for the Custom CNN
and ResNet18. The pipeline extends `pipeline.py` from Task 2 to the features of Arabic-Indic digits: the zero `٠` is a
small dot, some digits are written in two strokes, and neighbouring digits often touch.

```
image -> grayscale -> Otsu (THRESH_BINARY_INV) -> findContours (RETR_EXTERNAL) -> zero-safe noise filter
      -> merge pieces -> split wide boxes -> sort left to right -> crop -> normalize_digit (28x28)
      -> model (cnn | resnet18) -> softmax -> "?" if confidence < 0.60 -> number
```

## Method
| Step | What it does | Why |
|---|---|---|
| Binarize | Grayscale, Otsu `THRESH_BINARY_INV`; inverted again if ink covers more than half the image; empty if ink and paper differ by less than 40 grey levels | Same threshold as Task 2; GLUT exports (white on black) and blank uploads work without special cases |
| Boxes | `findContours(RETR_EXTERNAL)` + `boundingRect`; each box keeps a mask of its own ink | Crops never contain pieces of a neighbouring digit even when bounding boxes overlap |
| Reference size | Median of `max(w, h)` over the large boxes, capped at `1.2 x h` | Works for wide digits (٥ ٧ ٨) and for blobs of touching digits |
| Zero-safe noise filter | A box smaller than `0.45 x ref` is kept only if it is at least `0.1 x ref`, its centre lies within `0.5 x ref` of the writing line fitted through the large digits (`np.polyfit`, so tilted lines work), and it is within `2.5 x ref` of the number | Task 2 removed every shape with `w*h < 50`, which deletes `٠`; a dot inside the line is a zero, a dot outside it is dirt |
| Merge | Two boxes overlapping more than 50% in x (or one inside the other) are one digit if their ink is within `0.15 x ref`; two large pieces narrower together than one digit are joined if their ink is within `0.08 x ref` | Digits written in two strokes (٤, ٥) and broken strokes; the distance test stops a zero written under a neighbour from being swallowed |
| Split | A box wider than `1.6 x` the median digit width is cut into `n ≈ w / unit` parts at the minima of the vertical projection `np.sum(axis=0)` | Touching digits (Task 2 read `379` as `57`); the unit width is re-estimated without the wide boxes so one blob cannot hide its own size |
| Sort & crop | Boxes sorted by `x`; each crop is the box mask, passed to `normalize_digit` | Arabic-Indic numbers are read left to right; training data and inference go through the same normalisation |
| predict_number | Batch of crops -> `load_model(name)` -> softmax; digit = argmax, shown as `?` when the confidence is below `CONF_THRESHOLD = 0.60` | A classifier cannot say "I don't know" (the Iris virginica trap); the same call works for `cnn` and `resnet18` |

`predict_number(image, model_name)` returns `number`, `digits`, `confidences`, `boxes`, `crops`, `ms`, and also
`raw_digits` (argmax before the `?` rule), `arabic`, `binary` and `model` for the web app.

## Robustness test set (`synth.py`)
`make_test_number(digits, gap, noise, tilt, blur)` builds numbers from **MADBase test** digits (not MNIST). Each digit
is cropped to its ink columns and placed on paper-coloured background at 3x scale. The zero is shrunk to a dot of
20-32% of the digit size and placed on the writing line, because MADBase stores `٠` upscaled to fill the 28x28 box.
Options: negative `gap` (touching; a list gives one gap per pair), paper texture with dust and stains, tilt with
`cv2.getRotationMatrix2D`, and Gaussian blur. `make_suite(case, count, seed)` gives reproducible sets for
`clean`, `touching` (about half of the pairs touch), `noise`, `tilt` (4-10 degrees either way) and `blur`.

## Results
Command: `python scripts/segmentation_report.py` (seed 42, 200 numbers of 3-6 digits per case).
A number counts as correct when the number of boxes equals the number of digits. This measures segmentation only and does not depend on the model.

| Case | Count accuracy | Count accuracy (numbers with ٠) | Under-split | Over-split | ms / image |
|---|---|---|---|---|---|
| clean | 0.950 | 0.945 | 0 | 10 | 1.1 |
| touching | 0.580 | 0.614 | 76 | 8 | 1.1 |
| noise | 0.935 | 0.918 | 0 | 13 | 1.2 |
| tilt | 0.960 | 0.971 | 0 | 8 | 1.2 |
| blur | 0.985 | 0.986 | 1 | 2 | 1.1 |

Zero stress test: 200 numbers per case where each digit is `٠` with probability 0.4 (at least one other digit).

| Case | Zeros | Count accuracy | Under-split (a zero or digit lost) | Over-split |
|---|---|---|---|---|
| clean | 304 | 0.960 | 1 | 7 |
| touching | 327 | 0.765 | 41 | 6 |
| noise | 304 | 0.950 | 1 | 9 |
| tilt | 287 | 0.950 | 0 | 10 |
| blur | 293 | 0.970 | 1 | 5 |

Printed Arabic-Indic numbers rendered in DejaVu Sans, where `٠` is a small diamond, are all segmented correctly (7/7,
`reports/segmentation_printed.csv`), including `١٠٠٠`, `٥٠٥`, `٢٠٢٦`, `٠` alone and `٩٨٧٦٥٤٣٢١٠`. End-to-end digit and full-number accuracy for both models is reported by M4 in
`comparison_report.md`, using `predict_number` and these synthetic sets.

Figures (`reports/figures/`): `pipeline_clean.png`, `pipeline_touching.png`, `pipeline_noise.png`, `pipeline_tilt.png`.
Each shows the input with boxes, the Otsu threshold with boxes, and the normalised 28x28 crops. When `models/arqam_cnn.pth`
exists, the same command adds the prediction and the confidence of every digit.

## Limitations
- **Touching with a narrow digit.** `١` stuck to a neighbour is not wider than 1.6 digits, so the width rule cannot see it. Most touching-case errors are under-splits of this kind.
- **Overlapping strokes.** The cut is a straight column at the projection minimum. When strokes overlap horizontally, part of one digit can stay in its neighbour's crop (see `pipeline_touching.png`, where the left arm of `٧` stays with `٣`).
- **Broken strokes.** Some MADBase samples are already broken into separate pieces. A piece that is far from the rest of its digit becomes an extra box, and this causes most over-splits in the clean case.
- **Numbers made only of zeros on noisy paper** (`٠٠`) have no full-size digit to set the scale, so dust of a similar size can be read as more zeros.
- **Uneven lighting** in phone photos depends on `binarize` (M3), which offers adaptive thresholding.
