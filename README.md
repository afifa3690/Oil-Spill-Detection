# AI-Based Oil Spill Detection Using Satellite SAR Images

Two models work together on Sentinel-1 SAR imagery:

* **Stage 1 — a CNN scene classifier** (ResNet18 pretrained on ImageNet) that
  reads a tile as `OIL SPILL` or `SEEPAGE` (the natural look-alike), trained
  from the dataset's own masks.
* **Stage 2 — a U-Net with a pretrained ResNet18 encoder** (PyTorch /
  segmentation-models-pytorch) that segments `SEA` vs `SLICK` pixel by pixel.

A Streamlit app runs both stages on an uploaded tile or a held-out dataset tile,
gives a combined verdict, prints the four "what next" steps and exports a PDF
incident report.

> Status: **all stages complete and run end to end on this machine.**
> A real model is trained on the dataset's own split, evaluated on the 22
> held-out test tiles, and served by the Streamlit app.
> Measured test foreground IoU: **0.630** (see [Results](#6-results-measured-not-estimated)).

---

## 1. Project overview

The system takes a Sentinel-1 SAR tile, predicts a pixel mask for
`SEA` vs `SLICK`, types the slick as oil spill or seepage, overlays the
prediction on the image and counts the affected pixels.

Classes come **from the dataset itself** — nothing is invented:

| Value | Class | RGB label colour | Share of pixels |
|-------|-------|------------------|----------------:|
| 0 | `SEA` | black `(0,0,0)` | 97.78% |
| 1 | `OIL SPILL` | cyan `(0,255,255)` | 0.74% |
| 2 | `SEEPAGE` | red `(255,0,0)` | 1.48% |

> **Important correction to the dataset card.** `DATASET_CARD.md` describes the
> masks as binary `0/1`, but the PNGs actually contain three values. Value 2 is
> a real class (`SEEPAGE`), confirmed by the dataset's own
> `pipeline_classical/scripts/compare_to_ground_truth.py`:
> *"LABELS-1D pixel values are 0 (SEA) / 1 (OIL SPILL) / 2 (SEEPAGE); both 1 and
> 2 count as SLICK"*. This project therefore supports **binary** (`SEA` vs
> `SLICK`, where slick = values 1+2, matching the published baselines) and
> **3-class** (`SEA` / `OIL SPILL` / `SEEPAGE`) modes.
>
> There is **no look-alike class** in this dataset, so the project never
> predicts one. Look-alikes are a real-world false-positive source, discussed
> under Limitations.

---

## 2. Dataset (used in place — not copied, not downloaded)

**Oil Spill Segmentation Dataset (800x600)** — Sentinel-1 C-band SAR,
Gulf of Mexico (Cantarell region), Jan–Sep 2020, CC BY 4.0.

Location in this workspace:

```
.freebuff/oilspill-detection-dataset/
├── IMAGES/
│   ├── IMG-RGB/       173 × 800×600 RGB PNG  (model input)
│   ├── LABELS-1D/     173 × 800×600 8-bit PNG (0=SEA, 1=OIL SPILL, 2=SEEPAGE)  ← training masks
│   └── LABELS-RGB/    154 × RGB masks (visualisation only)
├── RASTER/IMG-TIFF/
│   ├── 16-BIT/        66 × GeoTIFF (radiometric + CRS/transform)
│   └── 8-BIT/         empty in this copy
├── CSV/               2 × polygon-level feature tables (385 rows, 67 cols)
└── splits/
    ├── train.csv      108 samples
    ├── val.csv         43 samples
    └── test.csv        22 samples
```

* Splits are **grouped by source acquisition**, so tiles from the same image
  never straddle train/val/test — this is the dataset's own leakage control
  and we reuse it.
* Masks are single-channel with values `{0, 1, 2}` (verified by scanning all
  173 masks: 81.2M / 0.61M / 1.23M pixels respectively).
* Only 66 of 173 tiles have a GeoTIFF; for the rest, the app falls back to
  pixel-area only (it never invents coordinates).

`src/utils.py` resolves the dataset in this order:

1. `OILSPILL_DATASET_ROOT` environment variable
2. `data/raw/oilspill-detection-dataset/`
3. `.freebuff/oilspill-detection-dataset/` ← current location

---

## 3. Setup (Windows, PowerShell or Git Bash)

The Python install previously registered on this machine was broken
(`C:\Python314` had no `python.exe`), so the project venv is created with
`uv` on Python 3.12. In VS Code: **Ctrl+Shift+P → Python: Select Interpreter →
`.venv`**.

```bash
# from the project root
uv venv .venv --python 3.12
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
```

Then use the venv interpreter directly, or activate it:

```bash
# Git Bash
source .venv/Scripts/activate
# PowerShell
.venv\Scripts\Activate.ps1
```

`requirements.txt` installs CPU-only wheels — no CUDA is required.

---

## 4. Verify Stage 1

```bash
python src/check_env.py
```

It prints the interpreter, library versions, the resolved dataset root, the
three split row counts (108/43/22), a leakage check across splits, and a few
image/mask pairs with their real shape, dtype and mask values. It exits
non-zero if anything is wrong.

```bash
python src/check_env.py --samples 12   # inspect more pairs
```

---

## 5. Commands, in order

Run everything from the project root with the venv interpreter
(`./.venv/Scripts/python.exe` in Git Bash, `.venv\Scripts\python.exe` in PowerShell).

```bash
# Stage 1 - environment + dataset check (exits non-zero on any problem)
python src/check_env.py

# Stage 2 - inspect the tiles, save image/mask/overlay preview grids
python src/preprocess.py --split train --n 6
python src/preprocess.py --split test  --n 6

# Stage 3 - smoke test: 24 train / 10 val tiles, 2 epochs, ~40 s. Run this first.
python src/train.py --smoke

# Stage 4 - real training on the full split (108 / 43 tiles)
python src/train.py --epochs 12
python src/train.py --epochs 12 --resume     # continue after a stop

# Stage 5 - evaluation on the 22 held-out test tiles
python src/evaluate.py

# Stage 1 CNN - oil spill vs natural seepage scene classifier (~55 s/epoch on CPU)
python src/train_classifier.py --epochs 20
python src/train_classifier.py --smoke      # 3 epochs, quick sanity check

# Stage 6/7 - single-image prediction (+ km2 and lat/lon when georeferenced)
python src/predict.py --image "<tile>.tiff"

# Stage 8/9 - the app
streamlit run app/app.py
```

### What each stage writes

| Path | Written by | Contents |
|------|-----------|----------|
| `outputs/models/best_model.pt` | `train.py` | best-validation weights only, ~57 MB |
| `outputs/models/last_model.pt` | `train.py` | last epoch + optimizer state (for `--resume`) |
| `outputs/results/train_log.csv` | `train.py` | one row per epoch |
| `outputs/figures/training_curves.png` | `train.py` | loss and foreground IoU per epoch |
| `outputs/results/metrics_summary.csv` | `evaluate.py` | accuracy, mean IoU, foreground IoU |
| `outputs/results/per_class_metrics.csv` | `evaluate.py` | IoU / precision / recall / F1 per class |
| `outputs/results/confusion_matrix.csv` | `evaluate.py` | global pixel confusion matrix |
| `outputs/figures/confusion_matrix.png` | `evaluate.py` | the matrix as an image |
| `outputs/figures/test_predictions.png` | `evaluate.py` | image / truth / prediction rows |
| `outputs/models/scene_cnn.pt` | `train_classifier.py` | best-epoch CNN weights (~5 MB) |
| `outputs/results/classifier_metrics.csv` | `train_classifier.py` | accuracy / macro F1 for val and test |
| `outputs/results/classifier_per_class.csv` | `train_classifier.py` | precision / recall / F1 per scene class |
| `outputs/results/classifier_confusion_<split>.csv` | `train_classifier.py` | scene-class confusion matrix |
| `outputs/results/classifier_train_log.csv` | `train_classifier.py` | one row per epoch |
| `outputs/results/prediction_<tile>.json` | `predict.py` | classes, area, centroid for one tile |
| `outputs/figures/pred_overlay_<tile>.png` | `predict.py` | coloured overlay |

### Training options

```bash
python src/train.py --epochs 20 --classes three      # SEA / OIL SPILL / SEEPAGE
python src/train.py --epochs 5 --limit-train 40      # smaller run on a weak laptop
python src/train.py --epochs 12 --lr 3e-4            # calmer learning rate
```

CPU timing measured here: about **90 s per epoch** for the full 108-tile split,
so 12 epochs takes roughly 18 minutes. Nothing needs a GPU.

---

## 6. Results (measured, not estimated)

The numbers below come from `python src/evaluate.py` on the **22 test tiles**,
run on 21 Nov 2026 with the checkpoint trained for 12 epochs (best = epoch 11,
validation foreground IoU 0.6491). The CSVs in `outputs/results/` hold the same
values.

| Class | Pixels | IoU | Precision | Recall | F1 |
|-------|-------:|----:|----------:|-------:|---:|
| `SEA` | 1,426,068 | 0.9944 | 0.9985 | 0.9959 | 0.9972 |
| `SLICK` | 15,724 | **0.6302** | 0.7000 | 0.8633 | 0.7731 |

| Summary metric | Value |
|----------------|------:|
| Pixel accuracy | 0.9945 |
| Mean IoU (both classes) | 0.8123 |
| **Foreground IoU (`SLICK`)** | **0.6302** |
| Loss (uniform weights) | 0.5357 |

### Compared with the dataset authors' baselines (same 22 test tiles)

| Method | IoU (slick) | Precision | Recall | Pixel acc. |
|--------|------------:|----------:|-------:|-----------:|
| **This project — U-Net + ResNet18** | **0.630** | 0.700 | 0.863 | 0.9945 |
| TinyUNet (dataset baseline) | 0.605 | 0.968 | 0.617 | 0.9956 |
| Felzenszwalb + RF | 0.459 | 0.769 | 0.532 | 0.993 |
| Felzenszwalb | 0.374 | 0.548 | 0.541 | 0.990 |

The baseline rows are the **dataset authors'** published numbers
(`pipeline_comparison.csv`), not results of this project.

**Read this honestly:** our IoU is slightly higher because the model recovers
more slick pixels (recall 0.86 vs 0.62), but its precision is clearly lower
(0.70 vs 0.97) — it paints some extra area around the edges of a slick. For
spill-response work the baseline's high precision may be preferable; a
precision/recall trade-off can be tuned by moving the decision threshold.

### Stage-1 CNN, oil spill vs natural seepage

From `python src/train_classifier.py --epochs 20` (29 Nov 2026, ResNet18 with
ImageNet weights, 11,177,538 parameters, 101 / 39 / 19 tiles, 14 mixed tiles
excluded). Best checkpoint = the epoch with the highest **validation** macro F1
(0.816, epoch 7); the test split was scored once with that checkpoint.

| Split | Tiles | Accuracy | Macro F1 |
|-------|------:|---------:|---------:|
| Validation | 39 | **0.821** | **0.816** |
| Test | 19 | 0.842 | 0.782 |

| Split | Class | Precision | Recall | F1 | Support |
|-------|-------|----------:|-------:|---:|--------:|
| validation | `OIL SPILL` | 0.864 | 0.826 | 0.844 | 23 |
| validation | `SEEPAGE` | 0.765 | 0.812 | 0.788 | 16 |
| test | `OIL SPILL` | 1.000 | 0.812 | 0.897 | 16 |
| test | `SEEPAGE` | 0.500 | 1.000 | 0.667 | 3 |

**Read this honestly too.** The first version of this stage trained a small CNN
from scratch and reached 0.739 validation macro F1; it also went wrong on inputs
that did not look like the training tiles. Two changes fixed that: an ImageNet
pretrained backbone (the training set is only 101 tiles) and a per-tile
percentile stretch applied to every input, so the same scene always reaches the
model the same way. Validation macro F1 went from 0.739 to 0.816.

The **test** macro F1 moved the other way (0.802 → 0.782) because that split has
only **3 seepage tiles**: one wrong call moves the class F1 by ~0.33, and this
version trades seepage precision (0.50) for full recall. With 39 validation
tiles and 16 of them seepage, validation is the more reliable estimate. Both
models stay shown side by side in the app, and a CNN answer below 60 %
confidence is reported as `SPILL TYPE UNCERTAIN — REVIEW` instead of being forced
into a class.

---

## 7. The app

```bash
streamlit run app/app.py --server.address 127.0.0.1
```

On Windows the simplest way is to double-click **`run_app.bat`** in the project
folder: it starts the app and opens the browser. Keep its console window open
while you use the app — closing the window stops the server, and the link then
stops loading until you start it again. Running `app/app.py` with VS Code's
▶ Run button only executes the script; it does not serve a page.

Opens at <http://localhost:8501>. Binding IPv4 loopback is deliberate: on
Windows, Streamlit's default dual-stack socket can abort with `OSError
[WinError 64]` and take the server down when a browser tab disconnects, and it
also avoids exposing the demo on the local network.

Choose **Upload an image** (a PNG or JPG, e.g. from `IMAGES/IMG-RGB/`) or **Use a
dataset test tile**, which reads one of the 22 held-out tiles in place — handy
for checking the app without producing a file first. GeoTIFF uploads are not
accepted: the 16-bit rendering looks different from the 8-bit RGB tiles the
models were trained on, so a prediction on one would not match the published
metrics.

The answer for the image is the first thing on the page:

| Verdict | When it is shown |
|---|---|
| **OIL SLICK DETECTED** | slick covers ≥ 2 % of the image **and** mean pixel confidence ≥ 0.75 |
| **LIKELY OIL SLICK — REVIEW** | anything above speckle, but small, fragmented or low-confidence |
| **NO OIL SLICK DETECTED** | largest predicted patch under 0.04 % of the image |
| **UNRELIABLE INPUT — no verdict** | the image is near-uniform (intensity spread < 3/255), i.e. not a SAR tile; no oil call is made |

Below it, three tabs: **Detection** (input, slick-probability heat map, mask,
overlay, pixel counts per class), **What Next?** (the four incident-response
steps, the official reporting pages, and the PDF report download) and **How it
decides** (the four steps from pixels to verdict, the rule, and this image's
numbers next to each threshold). Measured test-split metrics live in this README
and in `outputs/results/*.csv`, not in the app.

### The two stages

| Stage | Model | Question it answers | Output |
|---|---|---|---|
| 1 | CNN scene classifier — ResNet18 (`src/classifier.py`) | *What kind of slick is this?* | `OIL SPILL` / `SEEPAGE` with probabilities |
| 2 | U-Net + ResNet18 (`src/model.py`) | *Where is the slick, and how much?* | per-pixel mask, coverage, confidence |

The combined banner follows a simple rule (`classifier.py::fuse_with_segmentation`):

| Combined verdict | When |
|---|---|
| **NO OIL SLICK DETECTED** | the U-Net mask is only speckle — the CNN is not consulted |
| **LOOKS LIKE NATURAL SEEPAGE — NOT A SPILL** | slick present **and** the CNN prefers seepage with ≥ 60 % confidence |
| **OIL SPILL INDICATED / — REVIEW** | slick present **and** the CNN prefers oil spill with ≥ 60 % confidence |
| **SPILL TYPE UNCERTAIN — REVIEW** | slick present but the CNN is under 60 % on both classes |
| **UNRELIABLE INPUT — no verdict** | near-uniform tile (intensity spread < 3/255); neither model is used |

Stage 1 labels are **not invented**. Every tile's mask contains real `OIL SPILL`
(value 1) and `SEEPAGE` (value 2) pixels, so the share of oil among a tile's
slick pixels decides its class: **≥ 90 % → OIL SPILL** (97 tiles),
**≤ 10 % → SEEPAGE** (62 tiles). The 14 tiles in between genuinely mix both and
are reported as `MIXED` and **excluded from training** rather than relabelled.
That leaves 101 train / 39 val / 19 test tiles.

The CNN cannot say "no oil": every tile in this dataset contains some slick, so
absence is always decided by the U-Net stage.

### What Next? and the PDF report

The **What Next?** tab reproduces the response steps a person has to take after a
detection: review and preserve the evidence, confirm where and when the scene
was acquired, notify the authority that covers those waters, and submit a
notification with the evidence attached. The buttons open the official pages
([Indian Coast Guard — Report a Spill](https://indiancoastguard.gov.in/report-spill)
for Indian waters, [US National Response Center](https://nrc.uscg.mil/) for US
waters, or the coast guard or pollution authority of the country whose waters
the tile covers). **The app notifies nobody**: nothing is transmitted when a
button is pressed or a report is downloaded.

The **Download the PDF report** button (`src/report.py`, fpdf2) produces a single
A4 page in four short sections: the verdict, three images (tile, slick
probability, overlay), what each model said (CNN class and confidence, U-Net
coverage, pixel confidence) and the four next steps. Per-class pixel tables,
checkpoint paths and training notes are deliberately left out so the page reads
at a glance.

#### Where the classification happens

The U-Net is a **segmentation** model — it never outputs "oil" or "no oil" as a
label. The chain is:

1. `src/classifier.py::predict_scene` — resize to 256×256, forward pass through
the CNN, softmax over `OIL SPILL` / `SEEPAGE`.
2. `src/predict.py::segment_array` — resize to 256×256, forward pass through the
U-Net, softmax, then `argmax` per pixel. That produces the mask.
3. `src/predict.py::verdict_from_prediction` — counts slick pixels, measures the
largest connected patch and averages pixel confidence, then applies the table
above to describe the slick's extent.
4. `src/classifier.py::fuse_with_segmentation` — combines the CNN's scene type
with the U-Net's extent into the combined verdict shown in the app and the PDF.
5. `app/app.py` — decoding the upload, overlay, rendering and export.

The cut-offs sit in an empty band of the measured distribution (predicted
coverage was 0.00–0.22 %, then 0.41–0.96 %, then 6.5–10.1 % across the test
tiles), so they are not arbitrary. They are still a hand-written decision layer
on top of the segmentation, not a second trained classifier, and the app lists
the thresholds and the image's values side by side so the call can be audited.

The app does no georeferencing: it reports pixel counts and coverage, never
coordinates or physical area. `src/geo.py` is still there for the command-line
`predict.py`, which can read a GeoTIFF's CRS and transform, but the demo does
not use it.

---

## 8. Optional: train longer on Colab

`notebooks/train_colab.ipynb` repeats the same commands on a free Colab GPU for
a longer run (15 epochs). Upload your own dataset ZIP to Drive, set `DRIVE_ZIP`
in the second cell, then download `best_model.pt` back into `outputs/models/`.
It is entirely optional — the CPU run above already produced the results.

---

## 9. Limitations

* **Look-alikes:** low-wind areas, natural surfactant slicks and biogenic films
  produce dark SAR patches that look like oil. A model cannot separate them
  from oil on SAR intensity alone; false positives are expected.
* **Seepage vs spill:** the U-Net labels merge natural seepage with
  anthropogenic spills, so it predicts "slick", not "pollution". The CNN stage
  tries to separate the two from texture, but it is trained on 159 tiles
  (101 train) with only 62 seepage examples, so treat its scene call as a second
  opinion rather than a ruling. 14 mixed-signature tiles were excluded from its
  training instead of being forced into one class.
* **Stage 1 is not a clean-sea detector:** every tile in this dataset contains
  slick, so the CNN has no "no oil" class; absence is always the U-Net's call.
* **Imbalance:** slick pixels are a small minority, so pixel accuracy is
  misleading — IoU/Recall on `SLICK` matter more.
* **A mask is not proof.** A segmentation output is a hypothesis, not
  confirmation of an actual oil spill.
* **No geolocation in the app.** The demo reports pixel counts and coverage
  only. `predict.py` can derive km² and a centroid when it is given a GeoTIFF
  with a CRS, but nothing is estimated for a plain PNG/JPG.
* **Confidence ≠ certainty.** Softmax probabilities are model-internal scores,
  not calibrated real-world risk.
* **The "no slick" verdict is weakly validated.** All 22 test tiles contain some
  slick, so the negative branch has never been scored against real clean sea; it
  only fires when the mask is speckle-sized.
* **Out-of-distribution input.** A flat or non-SAR image (near-zero contrast)
  still gets a mask — the model reads uniform dark water as slick. The app warns
  when the input has almost no intensity spread, and such a result should be
  ignored.

## 10. Future improvements

* Compare ResNet18 against EfficientNet-B0 / ResNet34 encoders.
* Add look-alike hard negatives and test-time augmentation.
* Multi-class labels if the source `OIL SPILL` vs `SEEPAGE` polygons are used.
* Sliding-window inference for full-scene SAR products.
