trust-lab
# Traffic Sign Recognition — Trust Lab

<div align="center">

# S I G N S I G H T &nbsp; A I

**Indian Traffic Sign Recognition — Real-Time Deep Learning Platform**

[Website](https://your-demo-link.com) | [Live Demo](https://your-demo-link.com) | [Docs](docs/) | [Report a Bug](https://github.com/USERNAME/SignSight-AI/issues)

<br/>

<img src="https://img.shields.io/badge/LIVE%20DEMO-TRY%20IT%20NOW-e11d2e?style=for-the-badge" />
<img src="https://img.shields.io/badge/PYTHON-3.10+-c0c0c0?style=for-the-badge&logo=python&logoColor=black" />
<img src="https://img.shields.io/badge/TENSORFLOW-KERAS-ff6f00?style=for-the-badge&logo=tensorflow&logoColor=white" />
<img src="https://img.shields.io/badge/FLASK-BACKEND-000000?style=for-the-badge&logo=flask&logoColor=white" />

<img src="https://img.shields.io/badge/LICENSE-MIT-e11d2e?style=for-the-badge" />
<img src="https://img.shields.io/github/stars/USERNAME/SignSight-AI?style=for-the-badge&color=ffd400&label=STARS" />
<img src="https://img.shields.io/github/forks/USERNAME/SignSight-AI?style=for-the-badge&color=c0c0c0&label=FORKS" />

<br/><br/>

</div>

---
# 🚦Traffic Sign Recognition System Using Deep Learning
main

A VTU 5th Semester CSE mini project that recognises traffic signs from images using a
Convolutional Neural Network trained on the **German Traffic Sign Recognition Benchmark
(GTSRB)** dataset. Reframed as a *Trust Lab*: instead of claiming the model is
"accurate", the app honestly shows where sign recognition breaks and refuses to guess
when confidence is too low.

The model classifies an uploaded photo into one of **43 traffic sign classes**, shows the
predicted sign name with **calibrated** confidence, and returns an ACCEPT / ABSTAIN
decision using a threshold chosen on a validation split.

## What the Trust Lab does

- **Corruption engine** (`corrupt_m3.py`): six deterministic corruptions — fog, glare,
  blur, rain, occlusion (hand-placed black patch), JPEG — at severity 0–5, applied to
  the 32×32 model inputs. All randomness is seeded; output is byte-identical across runs.
- **Calibrated confidence** (`calibrate_m2.py`): temperature scaling (T = 0.4884) fit on
  a validation split; Expected Calibration Error (ECE) reduced from 0.0072 to 0.0010.
- **ACCEPT / ABSTAIN badge**: abstention threshold tau = 0.9990 chosen on validation
  (coverage-targeted: accept top 95 %, abstain bottom 5 %). On the test set this covers
  ~87.12 % of images at ~99.32 % accuracy among accepted.
- **Degradation curves**: precomputed offline by `corrupt_m3.py` and cached as
  `results/degradation_curves.json` (n = 500, deterministic sample, timestamped); shown
  on the Image Recognition page.
- **Honesty rules**: no fabricated accuracy numbers; no "accurate", "safe", or
  "production-ready" wording; every simplification is labelled (e.g. hand-placed
  occlusion patch, not an adversarial attack); mock data would carry a visible MOCK badge.
- **Failure atlas** (embeddings → UMAP) is planned but not yet implemented; no artifact
  exists yet.
- **Cut from scope**: voice output, LLM chat, theming, live webcam.

## How it works

- **Input:** any JPG or PNG traffic sign photo.
- **Preprocessing:** image converted to RGB, resized to 32×32, pixel values divided by 255.
- **Model:** Conv2D(32) → MaxPool → Conv2D(64) → MaxPool → Flatten → Dense(128) →
  Dropout(0.5) → Dense(43, softmax). Input shape (32, 32, 3).
- **Output:** predicted class, sign name, calibrated confidence, and ACCEPT/ABSTAIN decision.

## Project structure

```
TrafficSignRecognition_Final/
├── app.py                      # Home page
├── pages/
│   ├── 1_Image_Recognition.py  # Upload an image, calibrated top-3, ACCEPT/ABSTAIN, curves
│   ├── 2_Model_Information.py  # Model Card (real metrics + limitations)
│   └── 3_About_Team.py        # Project credits
├── predict.py                  # Inference helpers (model loading, preprocessing)
├── sign_labels.py              # The 43 GTSRB class names
├── eval_m1.py                  # M1: held-out eval + leakage check -> results/*.json
├── calibrate_m2.py             # M2: temperature scaling + abstention threshold
├── corrupt_m3.py               # M3: corruption engine + degradation curves
├── model/                      # Trained .keras models
├── results/                    # Evaluation reports, graphs, JSON artifacts
├── dataset/                    # GTSRB data (not committed)
├── requirements.txt
└── AGENTS.md / STATUS.md / BLOCKERS.md / DECISIONS.md / TODO.md
```

## How to run locally

1. Clone this repository and open a terminal in the project folder.

2. Create and activate a virtual environment:

   ```bash
   python -m venv venv
   venv\Scripts\activate        # Windows
   # source venv/bin/activate   # macOS / Linux
   ```

   Use `venv/Scripts/python` (Python 3.11). The Microsoft Store `python` shim is not usable.

3. Install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Make sure the trained model exists at `model/traffic_sign_model.keras`.

5. Start the app (run from the project root so model/results paths resolve):

   ```bash
   python -m streamlit run app.py
   ```

6. The app opens at `http://localhost:8501`.

To skip the web interface and test a single image from the command line:

```bash
python predict.py
```

## How to run the evaluation scripts

All scripts resolve paths relative to their own file location, but run them from the
project root with the venv interpreter:

```bash
# M1 - held-out evaluation (writes results/eval_metrics.json)
venv/Scripts/python eval_m1.py

# M1 - plus train-vs-test leakage analysis (writes results/leakage_report.json)
venv/Scripts/python eval_m1.py --leakage-check

# M2 - temperature scaling + abstention threshold (writes results/calibration.json)
venv/Scripts/python calibrate_m2.py

# M3 - corruption engine + degradation curves (writes results/degradation_curves.json)
venv/Scripts/python corrupt_m3.py

# M3 - determinism check only
venv/Scripts/python corrupt_m3.py --test-determinism
```

On macOS/Linux use `venv/bin/python` instead of `venv/Scripts/python`.


## Results (verified)

All numbers below come from artifacts in `results/`, not from README claims.

| Metric | Value | Source |
| --- | --- | --- |
| Test accuracy (12,630 images) | 95.76 % (0.9576) | `results/eval_metrics.json` |
| Test images evaluated | 12,630 (0 skipped) | `results/eval_metrics.json` |
| Macro F1 score | 0.940 | `results/classification_report.txt` |
| Weighted F1 score | 0.957 | `results/classification_report.txt` |
| ECE before calibration | 0.0072 | `results/calibration.json` |
| ECE after calibration | 0.0010 | `results/calibration.json` |
| Temperature T | 0.4884 | `results/calibration.json` |
| Abstention threshold tau | 0.9990 | `results/calibration.json` |
| Test coverage @ tau | 87.12 % | `results/calibration.json` |
| Test accuracy @ tau | 99.32 % | `results/calibration.json` |
| Baseline accuracy (corruption sev 0) | 96.00 % | `results/degradation_curves.json` |
| Leaked test images | 8 of 12,630 | `results/leakage_report.json` |

Validation accuracy 99.29 % is printed to stdout by `train_model.py` only and is NOT
backed by a saved artifact, so it is not reported as verified here.

Best performing classes include **Stop** (F1 0.998) and **Yield** (F1 0.995). The
weakest classes are **Pedestrians** (recall 0.483) and **Beware of ice/snow**
(F1 0.749). Full per-class details are in `results/classification_report.txt`.
Training curves are in `results/accuracy.png` and `results/loss.png`, and the confusion
matrix is in `results/confusion_matrix.png`.

## Limitations

- **The test set is NOT fully held out.** 8 of 12,630 test images are byte-identical to
  train images (all class 14 / Stop, recording track 00023). Reported accuracy may be
  slightly inflated. Hashing is a lower bound; temporal leakage is not ruled out.
- **Calibration and abstention were fit on a validation split derived from the training
  data** (80/20, seed 42), not an independent held-out set; validation metrics are
  optimistic (validation accuracy at tau = 100.00 %).
- **Abstention threshold is coverage-targeted** (accept top 95 %), tau ~ 0.999, giving
  test coverage ~ 87.12 %.
- **Two weight sets exist** (`traffic_sign_model.keras` for metrics,
  `traffic_sign_model_graphs.keras` for training curves); weights are not proven identical.
- **Corruptions are applied to 32×32 model inputs**, not original-resolution images.
- **Occlusion is a hand-placed black patch**, not an adversarial attack.
- **Rain accuracy is non-monotonic** across severities (random drop placement).
- The model only knows the 43 GTSRB classes; signs outside those classes are forced into
  one of them.
- Images are resized to 32×32 before prediction, so fine details are lost.
- Signs that occupy only a small part of the image, or are heavily blurred or occluded,
  are likely to be misclassified.
- High confidence does not guarantee correctness. A prediction with 99 % confidence
  can still be wrong.
- This is an educational/demo system. It is NOT production-ready and must not be used
  for safety-critical decisions.
- Failure atlas (UMAP embeddings) is not yet implemented.

## Deploying on Streamlit Community Cloud

1. Push this project to a public GitHub repository. **The trained model file must be
   included** so the app can load it — if your `.gitignore` excludes `*.keras`, either
   remove that line or commit the model with Git LFS.

2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.

3. Click **New app**, then select your repository, branch, and set the main file path to
   `app.py`.

4. Open **Advanced settings** and **select Python 3.11** as the runtime version.
   This is required: **TensorFlow 2.21.0 does not support Python 3.14**, which is the
   default interpreter for newer Streamlit Cloud deployments. The app will fail to
   install its dependencies otherwise.

5. Click **Deploy**. The first build takes a few minutes because TensorFlow is a large
   package.

6. Once deployed, upload a traffic sign photo on the **Image Recognition** page.

## Tech stack

- Python 3.11
- TensorFlow 2.21.0 / Keras 3.15.1
- OpenCV (headless) for image processing
- NumPy, Pillow
- Streamlit 1.67.0 for the web interface
- GTSRB dataset

## Team

| Name | USN |
| ---- | --- |
| _[Student Name 1]_ | _[USN 1]_ |
| _[Student Name 2]_ | _[USN 2]_ |

**Guide:** _[Guide Name]_
**Department:** _[Department Name]_
**College:** _[College Name]_
