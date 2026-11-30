# Oil Spill Detection from Satellite SAR Images

A study document: how the project works, what is measured, and the questions an interviewer is likely to ask — with answers you can defend.

---

## 1. The one-minute version

**Problem.** Ships spill oil; Sentinel-1 satellites image the sea with radar (SAR) day and night, through cloud. In SAR, oil slicks look *dark* because they calm the water surface and reduce radar backscatter. But so do low-wind patches and natural oil seeps. So a human has to stare at tiles and guess.

**What this project does.** It takes a single 800×600 SAR tile and answers three things:

1. **Where** is the dark slick? → pixel-by-pixel mask (`SEA` vs `SLICK`)
2. **What kind** of slick is it? → `OIL SPILL` (man-made) vs `SEEPAGE` (natural)
3. **What should a person do next?** → a verdict, four response steps, and a one-page PDF incident report

It is a **web app** (Streamlit) with two trained PyTorch models behind it. Upload a PNG/JPG, or pick one of the 22 held-out test tiles, and you get an overlay, a pixel count, a verdict and a downloadable report.

**Headline result.** On 22 held-out test tiles: **slick IoU 0.630**, precision 0.700, recall 0.863, pixel accuracy 0.994. The dataset authors' own baseline (TinyUNet) scores slick IoU 0.605 on the same tiles — this model finds more of the slick but paints slightly outside it.

**Honest one-liner for an interview:** *"Two-stage SAR pipeline — a U-Net with a ResNet18 encoder segments the slick, a ResNet18 CNN types it as spill or seepage, and a Streamlit app turns both into a verdict, response steps and a PDF report. Measured slick IoU 0.63 on held-out tiles on CPU only, with leakage-free splits grouped by acquisition."*

---

## 2. How a tile flows through the system

```
 800×600 SAR tile (PNG/JPG)
        │
        ├─────────────► [Stage 2] U-Net + ResNet18 encoder
        │                  resize 256×256 → softmax → argmax per pixel
        │                  → mask (SEA / SLICK), coverage %, mean confidence
        │
        └─────────────► [Stage 1] ResNet18 scene CNN
                           percentile stretch → resize 256×256 → softmax
                           → OIL SPILL / SEEPAGE probabilities
                                     │
                        ┌────────────┴────────────┐
                        │  fuse_with_segmentation │
                        └────────────┬────────────┘
                                     ▼
                        verdict + overlay + pixel counts
                                     ▼
                     "What Next?" steps  →  one-page PDF
```

The important design point: **the U-Net decides *presence and extent*, the CNN only decides *type*.** The CNN is never asked "is there oil?" — every tile in this dataset contains some slick, so it has no "clean sea" class. If the mask is only speckle, the CNN is not consulted at all.

Order of calls in code:

| Step | Function | File |
|---|---|---|
| 1 | `predict_scene` | `src/classifier.py` |
| 2 | `segment_array` | `src/predict.py` |
| 3 | `verdict_from_prediction` | `src/predict.py` |
| 4 | `fuse_with_segmentation` | `src/classifier.py` |
| 5 | decode / overlay / render / export | `app/app.py` |

---

## 3. Stack: frontend, backend, database

### Frontend
- **Streamlit**, single file `app/app.py` (~843 lines). Dark-on-white + light lilac theme, custom CSS injected at the top of the script.
- Three tabs: **Detection** (input, slick-probability heat map, mask, overlay, per-class pixel counts), **What Next?** (response steps, official reporting links, PDF download), **How it decides** (the rule and this image's numbers beside each threshold).
- Plots are Matplotlib/numpy arrays turned into images; no JavaScript framework, no React, no build step.
- Served on loopback `127.0.0.1:8501` deliberately — Streamlit's dual-stack default can crash on Windows when a tab disconnects, and it keeps the demo off the LAN.

### Backend
- **There is no API server.** The "backend" is a set of plain Python modules in `src/` imported directly by the Streamlit process:

| Module | Lines | Job |
|---|---:|---|
| `src/classifier.py` | 364 | tile normalisation, ResNet18 scene model, verdict fusion |
| `src/predict.py` | 340 | loading checkpoints, segmentation, verdict thresholds |
| `src/report.py` | 248 | one-page A4 PDF (fpdf2) |
| `src/model.py` | 116 | U-Net + ResNet18 encoder definition |
| `src/train.py` | 264 | segmentation training loop |
| `src/train_classifier.py` | 296 | scene-classifier training loop |
| `src/evaluate.py` | 185 | test-set metrics, confusion matrix, figures |
| `src/dataset.py` | 266 | dataset + albumentations transforms |
| `src/utils.py` | 201 | paths, seeding, dataset-root resolution |
| `src/geo.py` | 214 | GeoTIFF CRS/transform → km² and centroid (CLI only) |
| `src/preprocess.py` | 123 | preview grids of image / mask / overlay |
| `src/check_env.py` | 185 | environment + split + leakage check |
| `app/app.py` | 843 | everything the user sees |

- Framework: **PyTorch (CPU wheels) + segmentation-models-pytorch**, numpy, OpenCV, Pillow, pandas, scikit-learn, matplotlib, albumentations, fpdf2.

### Database
**There is no database, and that is a deliberate answer — say it plainly.**

- The dataset ships as **CSV split files** (`splits/train.csv` 108, `val.csv` 43, `test.csv` 22) plus PNG images and masks on disk.
- Everything the project produces is a **file**: `outputs/results/*.csv` (metrics, logs, confusion matrices), `outputs/figures/*.png`, `outputs/models/*.pt` checkpoints, `outputs/results/prediction_*.json`.
- The only runtime "state" is Streamlit's **`st.session_state`** — which tile the user is looking at, cached prediction — and it dies with the browser session.
- Why it's fine: ~173 tiles and a handful of checkpoints are a few hundred MB; there is nothing to query, join, update concurrently, or paginate. Adding Postgres/SQLite here would be résumé-driven engineering.
- If someone asks "how would you add one?": a `predictions` table (tile id, timestamp, model version, verdict, coverage, operator, reviewed flag) plus object storage for uploads and PDFs, so detections become auditable history. **That is future work, not something built.**

---

## 4. Models

### Stage 2 — Segmentation: U-Net with ResNet18 encoder
- Library: `segmentation_models_pytorch`, `encoder="resnet18"`, `encoder_weights="imagenet"`.
- Input 3-channel 8-bit RGB tile → resized to **256×256** → 3-class logits (binary mode: 2-channel `SEA`/`SLICK`) → softmax → `argmax`.
- Loss: combined **Dice + focal-style** term — a plain cross-entropy would be dominated by the 97.8% sea pixels.
- Output resized back to the input tile for overlay and counting.
- Trained weights: `outputs/models/best_model.pt` (best **validation** foreground IoU only), `last_model.pt` (+ optimiser state, for `--resume`).

### Stage 1 — Scene classifier: ResNet18
- ImageNet-pretrained ResNet18, final layer replaced with a 2-way head (`OIL SPILL` / `SEEPAGE`). **11,177,538 parameters**, ~44 MB on disk (`scene_cnn.pt`).
- Input: per-tile **percentile intensity stretch** (`normalize_tile`) then 256×256. The stretch is the reason the model behaves the same on tiles from different acquisitions — without it, a brighter scene pushed predictions around.
- Softmax probabilities; below **0.60** on both classes the app reports `SPILL TYPE UNCERTAIN — REVIEW` instead of forcing an answer.

### Labels for the CNN (no hand labelling)
- Masks contain real value-1 (`OIL SPILL`) and value-2 (`SEEPAGE`) pixels.
- Rule: oil share of a tile's slick pixels **≥ 0.90 → OIL SPILL** (97 tiles), **≤ 0.10 → SEEPAGE** (62 tiles).
- The **14 tiles in between** genuinely mix both signatures → labelled `MIXED` and **excluded**, rather than relabelled. That leaves **101 / 39 / 19**.

### Decision layer (hand-written, and worth admitting)
| Verdict | Rule |
|---|---|
| OIL SLICK DETECTED | slick ≥ 2% of image **and** mean pixel confidence ≥ 0.75 |
| LIKELY OIL SLICK — REVIEW | above speckle but small, fragmented or low-confidence |
| NO OIL SLICK DETECTED | largest patch < 0.04% of image |
| UNRELIABLE INPUT | intensity spread < 3/255 (not a SAR tile) — no verdict |

These cut-offs sit in **empty bands of the measured coverage distribution** (test tiles clustered 0.00–0.22%, 0.41–0.96%, 6.5–10.1%), so they are not arbitrary. They are still a rule on top of the segmentation, **not** a second trained classifier — say that before the interviewer does.

---

## 5. Data

**Oil Spill Segmentation Dataset (800×600)** — Sentinel-1 C-band SAR, Gulf of Mexico (Cantarell), Jan–Sep 2020, CC BY 4.0, 173 tiles.

| Mask value | Class | Label RGB | Share of pixels |
|---|---|---|---:|
| 0 | SEA | black | 97.78% |
| 1 | OIL SPILL | cyan | 0.74% |
| 2 | SEEPAGE | red | 1.48% |

- The dataset card claims binary masks; **scanning all 173 masks showed three values**. Verified against the dataset's own `compare_to_ground_truth.py`, which states 0/1/2 and that 1+2 both count as slick. Supporting binary (`SEA` vs `SLICK`, matching the published baselines) and 3-class modes.
- **Splits: 108 train / 43 val / 22 test (173), grouped by source acquisition.** Tiles cut from the same satellite image are always in the same split — that is the dataset's own leakage control and it is reused, not replaced.
- Only **66 of 173** tiles have a GeoTIFF with CRS; the rest are RGB only, so the app reports **pixels and coverage, never coordinates or km²** (it refuses to invent them).
- Class imbalance is the defining property of this data: slick is **2.2%** of pixels. Every evaluation choice follows from that.

---

## 6. Training

All training on **CPU**, seeded (`--seed 42`), reproducible.

### Segmentation (`src/train.py`)
| Setting | Value |
|---|---|
| Epochs actually run | **12** (best = **epoch 11**, val foreground IoU **0.6491**) |
| Batch size | 4 |
| Optimiser | AdamW, lr **1e-3**, weight decay 1e-4 |
| Time | **~90 s/epoch** measured (60–100 s), ≈18 min total |
| Defaults in code | 5 epochs (`--smoke`: 2) — the real run passed `--epochs 12` |
| Smoke test | 24 train / 10 val, 2 epochs, ~40 s, run before every long job |

Per-epoch validation IoU was noisy (0.09 at epoch 2, 0.53 at epoch 4, 0.65 at epoch 11) because only 43 validation tiles — the reason `best_model.pt` is chosen on validation IoU and the test split is scored **once**.

### Scene classifier (`src/train_classifier.py`)
| Setting | Value |
|---|---|
| Epochs actually run | **20** (best = **epoch 7**, val macro F1 **0.8162**) |
| Batch size | 16 |
| Optimiser | AdamW, lr **3e-4**, `CosineAnnealingLR` |
| Regularisation | label smoothing 0.05 + class weights |
| Time | **~52 s/epoch** (36–72 s), ≈17 min |
| Defaults in code | 25 epochs (`--smoke`: 3) — the real run passed `--epochs 20` |

The best checkpoint is chosen by **validation macro F1**, not accuracy, and the test split is touched once with that checkpoint.

---

## 7. Results (measured on this machine, not estimated)

### Segmentation — 22 held-out test tiles, `evaluate.py`, 21 Nov 2026
| Class | Pixels | IoU | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| SEA | 1,426,068 | 0.9944 | 0.9985 | 0.9959 | 0.9972 |
| **SLICK** | 15,724 | **0.6302** | 0.7000 | 0.8633 | 0.7731 |

Pixel accuracy **0.9945** · mean IoU **0.8123** · foreground (slick) IoU **0.6302** · loss 0.5357.

### Against the dataset authors' published baselines (same 22 tiles)
| Method | Slick IoU | Precision | Recall | Pixel acc |
|---|---:|---:|---:|---:|
| **This project — U-Net + ResNet18** | **0.630** | 0.700 | 0.863 | 0.9945 |
| TinyUNet (their baseline) | 0.605 | 0.968 | 0.617 | 0.9956 |
| Felzenszwalb + RF | 0.459 | 0.769 | 0.532 | 0.993 |
| Felzenszwalb | 0.374 | 0.548 | 0.541 | 0.990 |

The baseline rows are **their published numbers**, not re-run here. Our IoU is slightly higher because recall is much higher (0.86 vs 0.62) — the model recovers more slick — but precision is much lower (0.70 vs 0.97), so it also paints some extra area at slick edges. In spill response the high-precision baseline might be preferable; the trade-off is tunable by moving the decision threshold.

### Scene classifier — 101 / 39 / 19 tiles, 29 Nov 2026
| Split | Tiles | Accuracy | Macro F1 |
|---|---:|---:|---:|
| Validation | 39 | **0.821** | **0.816** |
| Test | 19 | 0.842 | 0.782 |

Per class (test): `OIL SPILL` P 1.000 / R 0.812 / F1 0.897 (16 tiles) · `SEEPAGE` P 0.500 / R 1.000 / F1 0.667 (**3 tiles**).

Read it honestly: **the test macro F1 is not better than validation, and the only reason it looks worse is 3 seepage tiles** — one wrong call moves that class F1 by ~0.33. The current model trades seepage precision for full recall. Validation (16 seepage tiles) is the more reliable estimate.

---

## 8. Limitations (know these better than the interviewer does)

1. **Look-alikes:** low wind, natural surfactant films and biogenic slicks all produce dark SAR patches. SAR intensity alone cannot separate them from oil → false positives expected.
2. **Slick ≠ pollution.** Binary masks merge seepage into slick. The CNN tries to separate types from texture on only 62 seepage examples — a second opinion, not a ruling.
3. **No "clean sea" class** exists in this dataset, so the negative branch has **never been tested against real clean water**; it only fires when the mask is speckle-sized.
4. **Pixel accuracy is misleading** at 2.2% positive pixels; report IoU/recall on slick instead.
5. **Out-of-distribution input:** a flat, near-uniform image still gets a mask (the model reads uniform dark water as slick). The app warns when intensity spread < 3/255 and refuses a verdict.
6. **No geolocation in the app** — pixels and coverage only, never invented coordinates.
7. **Softmax confidence is not calibrated risk.**
8. **A mask is a hypothesis**, not confirmation of a spill.
9. Only 22 test tiles / 19 classifier test tiles → wide error bars; the numbers are honest but small-sample.

---

## 9. Likely interview questions — with answers

### Project & problem

**Q1. Explain the project in 30 seconds.**
Sentinel-1 SAR tiles show oil as dark patches. I built a two-stage pipeline: a U-Net with a ResNet18 encoder segments sea vs slick pixel by pixel, and a ResNet18 CNN classifies the slick as an oil spill or a natural seepage. A Streamlit app runs both, gives a fused verdict with the thresholds visible, lists the real-world response steps and exports a one-page PDF. Trained and evaluated entirely on CPU: slick IoU 0.63 on 22 held-out tiles.

**Q2. Why two models instead of one?**
Because they answer different questions. A segmentation model says *where* and *how much*; it never says *what kind*. Spill vs seepage is a scene-level texture decision, so it belongs to a classifier. Also, the dataset's masks contain type labels (1 = oil, 2 = seepage) that a binary segmenter throws away — the CNN is the only stage that uses them.

**Q3. Why not one multi-class segmentation model (background / oil / seepage)?**
That is the natural alternative and it is supported (`--classes three`). I kept 3-class output and binary slick in the same pipeline because the published baselines, and every metric I compare against, are binary slick-vs-sea; and seepage polygons are sparse, so a 3-class segmenter gets very few positive pixels per class. The cleaner design — one model — costs more labelled pixels per class than this dataset has, which is why the scene classifier is separate. Good place to say what you'd try next.

**Q4. Where does the "oil vs seepage" label come from?**
Not from me. Each tile's mask already contains value-1 and value-2 pixels, so I compute the oil share of the tile's slick pixels: **≥ 90% → oil spill, ≤ 10% → seepage**. The 14 tiles between are genuinely mixed, labelled `MIXED` and excluded rather than forced into a class. That is why the CNN sees 101/39/19 instead of 108/43/22.

**Q5. Why not just do classical image processing (thresholding)?**
Thresholding is the Felzenszwalb baselines in the comparison — slick IoU 0.37–0.46. It also needs per-image tuning, and it can't type the slick. A learned segmenter generalises across acquisitions and gives calibrated-ish per-pixel confidence.

### Data

**Q6. How big is the dataset?**
173 tiles of 800×600 from Sentinel-1 C-band, Gulf of Mexico, Jan–Sep 2020, CC BY 4.0. Split 108 train / 43 val / 22 test. Pixel shares: 97.78% sea, 0.74% oil spill, 1.48% seepage.

**Q7. How do you prevent data leakage?**
Splits are **grouped by source acquisition** — tiles cut from the same satellite image never straddle train/val/test — and I reuse the dataset's own grouping rather than re-splitting. `check_env.py` also verifies no group id appears in two splits. If I had split randomly, near-identical neighbouring tiles would land in both train and test and the score would be inflated.

**Q8. Class imbalance — how did you handle it?**
Four ways: a Dice + focal-style loss for segmentation (cross-entropy alone is swamped by the 98% sea pixels); class weights and label smoothing 0.05 for the classifier; **macro F1** as the checkpoint-selection metric; and reporting per-class IoU/precision/recall instead of pixel accuracy. For the 3-class run the weighting is even more aggressive.

**Q9. Only 22 test tiles — is that enough?**
No, and I say so. It's what the dataset provides and it is leakage-free, so it's the right 22 to use, but per-class numbers on 3 seepage tiles are extremely noisy — one error swings a class F1 by a third. That's why I report validation (39 tiles, 16 seepage) alongside test and don't claim the test number is more reliable.

**Q10. Why resize 800×600 to 256×256? Doesn't that lose thin slicks?**
It does cost fine detail — thin filaments can vanish. The trade-off was CPU-only training: 256² keeps an epoch at ~90 s and the encoder's ImageNet weights are tuned for ~224². I resize the mask back up for the overlay. The honest upgrade is sliding-window inference at native resolution (listed under future work), which I have not built.

**Q11. Any data augmentation?**
Yes — albumentations in `dataset.py`: flips/rotations (SAR is orientation-agnostic) and mild intensity/brightness variation where appropriate. Also a deterministic **percentile stretch** at inference, which is the single most important "augmentation" for this data because acquisition brightness varies between tiles.

### Models

**Q12. Why U-Net?**
It's the standard encoder–decoder for dense prediction: skip connections preserve the fine boundary detail that pure downsampling destroys, which matters because slicks are large smooth regions with thin edges. It's small, well understood, and pretrained encoders are available — exactly right for a CPU budget and a 108-tile training set.

**Q13. Why ResNet18 as the encoder?**
Three reasons: ImageNet pretraining transfers well when you have ~100 tiles; it's light (~11M param range) and runs on CPU in about a second per tile; and `segmentation-models-pytorch` makes swapping to EfficientNet-B0 / ResNet34 a one-line change, which is the listed next experiment.

**Q14. Explain the loss.**
Dice directly optimises overlap, so it is immune to the sea/slick imbalance; the focal term pushes down easy-background gradients and focuses on hard boundary pixels. Combining them gives stable gradients (Dice alone can be jumpy on small positives) plus imbalance robustness (which is why I didn't use plain CE).

**Q15. Why is the scene classifier also ResNet18, and why pretrained?**
The first version trained a small CNN from scratch and reached only 0.739 validation macro F1, and it broke on inputs that didn't look like training tiles. Two changes fixed it: an ImageNet backbone (101 training tiles is far too few for from-scratch learning) and a per-tile percentile stretch so the same scene always reaches the model the same way. Validation macro F1 went 0.739 → 0.816.

**Q16. Why 0.60 confidence for "uncertain"?**
Below that, the softmax is near the decision boundary and the two classes get confused on exactly the ambiguous textures this task has. Refusing to answer is more useful operationally than a coin-flip label; the app shows `SPILL TYPE UNCERTAIN — REVIEW` so a human looks at it. It's a policy threshold, not a learned one — worth saying out loud.

**Q17. Is the app "AI end-to-end"?**
Partly, and be precise: the mask and the type come from trained networks; the final banner (2% coverage, 0.75 confidence, 0.04% speckle, 0.60 type confidence) is a **hand-written rule layer** on top. It sits in empty bands of the measured coverage distribution, feeds the thresholds and the image's actual values back to the user so it's auditable, but it is not a trained model. That distinction is the honest answer.

### Training

**Q18. How many epochs did you train?**
Segmentation: **12** epochs, best checkpoint at **epoch 11** (validation foreground IoU 0.6491), ~90 s/epoch on CPU — about 18 minutes. Scene classifier: **20** epochs, best at **epoch 7** (validation macro F1 0.8162), ~52 s/epoch, about 17 minutes. The code defaults are lower (5 for segmentation) with a 2-epoch `--smoke` mode you run first; the real runs passed explicit epoch counts.

**Q19. Why 12 epochs and not 50?**
Validation IoU plateaued: best at 11, 0.592 at 12, and the curve had flattened while train IoU kept rising — more epochs would mostly overfit 108 tiles. With ImageNet weights and 108 samples, convergence is fast; the bottleneck is data, not epochs. Longer GPU training is scripted in `notebooks/train_colab.ipynb` (15 epochs), but the CPU run already produced the reported numbers.

**Q20. What were the hyperparameters?**
Segmentation: AdamW, lr 1e-3, weight decay 1e-4, batch 4, seed 42. Classifier: AdamW, lr 3e-4, `CosineAnnealingLR`, batch 16, label smoothing 0.05, class weights, seed 42. No LR schedule on segmentation beyond a fixed rate; that's a reasonable "what would you change" answer.

**Q21. How long does it take to retrain / can it run on a laptop?**
Yes — that was a requirement. Whole pipeline on CPU: ~18 min segmentation, ~17 min classifier, evaluation under a minute. No CUDA, wheels are CPU-only. The checkpoints (57 MB and 44 MB) load and run inference in roughly a second per tile.

**Q22. How do you make training reproducible?**
A single `--seed 42` seeds Python, numpy and torch in `utils.py`; splits come from fixed CSVs rather than runtime shuffling; `best_model.pt` stores only best-validation weights so evaluation can't accidentally use the last epoch; `metrics_summary.csv` records the checkpoint path, split and timestamp so every number is traceable to a run.

### Evaluation

**Q23. Why IoU and not accuracy?**
Because 97.8% of pixels are sea: a model that predicts "all sea" scores 0.978 accuracy and is useless. IoU is computed per class and *penalises* both misses and false alarms, so slick IoU 0.63 tells you the real story. That's also why mean IoU (0.81) is reported alongside — it shows the sea class dominating the average.

**Q24. Precision 0.70 but the baseline has 0.97 — is your model worse?**
On precision, yes. It's a recall/precision trade-off, not a defect: the model finds 86% of slick pixels vs the baseline's 62%, at the cost of some false-positive area at slick edges. For response work, missing a spill is usually worse than over-flagging, but that's a policy choice — and it's tunable by raising the decision threshold. I report both numbers and don't claim superiority on precision.

**Q25. How did you evaluate the classifier?**
Validation used for checkpoint selection, test scored once. I report accuracy **and** macro F1 because with 16 oil vs 3 seepage in test, accuracy hides class collapse. Per-class precision/recall plus a confusion matrix CSV per split are written out. The best checkpoint is the max validation macro F1, not max accuracy.

**Q26. Is the "no slick" verdict validated?**
No, and I flag it as a limitation: all 22 test tiles contain some slick, so the negative branch has never been scored against real clean sea. It only fires when the largest predicted patch is under 0.04% of the image. To validate it properly you'd need real clean-water tiles plus look-alike hard negatives.

**Q27. How do you know the thresholds aren't arbitrary?**
Predicted coverage across the test tiles clustered into three separated bands — 0.00–0.22%, 0.41–0.96%, 6.5–10.1% — so the 0.04% and 2% cut-offs were placed in the empty gaps. That's data-driven, but it's still a hand rule fitted to 22 tiles, which I say.

### Engineering / stack

**Q28. What's your backend and database?**
There is no separate backend and no database — and that's a considered choice. The backend is Python modules in `src/` imported by the Streamlit process; the "database" is files: the dataset's CSV splits, `outputs/results/*.csv`, `.pt` checkpoints, and Streamlit session state for the current tile. Nothing needs querying or concurrent writes at 173 tiles. If it became a product, I'd add a predictions table (tile, model version, verdict, operator, reviewed) plus object storage for uploads and reports, so detections become auditable history.

**Q29. Why Streamlit?**
The deliverable was a fast, reviewable demo for a non-ML user: read a verdict, see the overlay, download a PDF. Streamlit gives upload, tabs, plots and download buttons in one Python file with no frontend build, and it deploys trivially. It is not the right choice for a multi-user production UI — that would be a proper frontend over an API.

**Q30. Walk me through the PDF report.**
`src/report.py` uses fpdf2 to write one A4 page: the verdict, three images (tile, slick probability, overlay), what each model said (CNN class + confidence, U-Net coverage + pixel confidence), and the four next steps. Deliberately one page — per-class tables and checkpoint paths were left out so it reads at a glance. Nothing is transmitted; the file is generated locally by the browser download.

**Q31. Why does the app refuse GeoTIFF uploads?**
Because the 16-bit rendering looks different from the 8-bit RGB tiles the models were trained on, so a prediction on one would not match the published metrics. Rather than silently produce an out-of-distribution number, the app accepts PNG/JPG only. `predict.py` still handles GeoTIFFs for the CLI and can derive km²/centroid from the CRS.

**Q32. Why is geolocation missing if you wrote `geo.py`?**
The data only has CRS for 66 of 173 tiles, and reporting km² or coordinates for the rest would mean inventing them. The app therefore reports pixels and coverage only and is worded region-agnostically: the user is told to notify the maritime authority of the country whose waters the tile covers, with US and Indian official pages offered as examples.

**Q33. A user uploads a flat grey image — what happens?**
It gets a mask (the model reads uniform dark water as slick) — a real out-of-distribution failure. Guard: the app measures intensity spread and if it's under 3/255 it shows `UNRELIABLE INPUT — no verdict` and neither model result is used. That's a heuristic guard, not a trained OOD detector — worth saying.

**Q34. How would you take this to production?**
Concretely: sliding-window inference at native resolution for full scenes; a proper API (FastAPI) with a queue for batch tiles; a predictions table + object storage for audit; per-region calibration with look-alike hard negatives; threshold tuning against a precision/recall target agreed with the responding authority; and human-in-the-loop review, since the output is a hypothesis. Also monitoring for distribution shift — new sensors, seasons, sea states.

**Q35. What would you do differently if you started again?**
Pick one model (3-class segmentation) if the data supported it; validate the negative branch with real clean-sea tiles; hold out a whole acquisition as a stress test rather than only grouped tiles; and evaluate at native resolution with test-time augmentation instead of 256² single-scale.

---

## 10. Numbers to memorise

| Thing | Value |
|---|---|
| Tiles | 173 → 108 / 43 / 22 (grouped by acquisition) |
| Classifier tiles | 101 / 39 / 19 (14 mixed excluded) |
| Mask values | 0 SEA · 1 OIL SPILL · 2 SEEPAGE |
| Pixel shares | 97.78% / 0.74% / 1.48% |
| Segmentation epochs | 12 (best 11, val fg IoU 0.6491) · ~90 s/epoch |
| Classifier epochs | 20 (best 7, val macro F1 0.8162) · ~52 s/epoch |
| Test slick IoU | **0.6302** (P 0.7000 / R 0.8633 / F1 0.7731) |
| Test sea IoU | 0.9944 (P 0.9985 / R 0.9959 / F1 0.9972) |
| Pixel acc / mean IoU | 0.9945 / 0.8123 |
| Baseline slick IoU | TinyUNet 0.605 (P 0.968 / R 0.617) |
| Classifier val / test | acc 0.821 / 0.842 · macro F1 0.816 / 0.782 |
| CNN parameters | 11,177,538 |
| Checkpoints | best_model.pt 57 MB · last_model.pt 172 MB · scene_cnn.pt 44 MB |
| Verdict thresholds | 2% coverage · 0.75 confidence · 0.04% speckle · 0.60 type |
| Input scale | 256×256 (from 800×600) |

## 11. Commands (so you can demo it live)

```bash
./.venv/Scripts/python.exe src/check_env.py                 # env + splits + leakage
./.venv/Scripts/python.exe src/train.py --smoke             # ~40 s sanity run
./.venv/Scripts/python.exe src/train.py --epochs 12         # segmentation
./.venv/Scripts/python.exe src/evaluate.py                  # 22 test tiles
./.venv/Scripts/python.exe src/train_classifier.py --epochs 20
./.venv/Scripts/streamlit.exe run app/app.py --server.address 127.0.0.1
# or on Windows: double-click run_app.bat  →  http://localhost:8501
```

---

*All metrics above are measured values from this repository (`outputs/results/*.csv`, 21 and 29 Nov 2026). Baseline rows are the dataset authors' published numbers, not re-run here. Where a number is weak — 22 test tiles, 3 seepage test tiles, an unvalidated negative branch — it is stated as weak rather than rounded up.*
