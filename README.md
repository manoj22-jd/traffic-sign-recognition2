<div align="center">

<img src="docs/logo.png" alt="SignSight AI logo" width="140" />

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

<img src="docs/dashboard.png" alt="SignSight AI dashboard" width="95%" />

</div>

---
# 🚦Traffic Sign Recognition System Using Deep Learning

A VTU 5th Semester CSE mini project that recognises traffic signs from images using a
Convolutional Neural Network trained on the **German Traffic Sign Recognition Benchmark
(GTSRB)** dataset.

The model classifies an uploaded photo into one of **43 traffic sign classes**, shows the
predicted sign name, and reports a confidence score. Predictions below a 80 % confidence
threshold are reported as *Low confidence* instead of naming a sign.

## How it works

- **Input:** any JPG or PNG traffic sign photo.
- **Preprocessing:** image converted to RGB, resized to 32×32, pixel values divided by 255.
- **Model:** Conv2D(32) → MaxPool → Conv2D(64) → MaxPool → Flatten → Dense(128) →
  Dropout(0.5) → Dense(43, softmax).
- **Output:** predicted class, sign name, confidence score, and status.

## Project structure

```
TrafficSignRecognition_Final/
├── app.py                     # Home page
├── pages/
│   ├── 1_Image_Recognition.py # Upload an image and get a prediction
│   ├── 2_Model_Information.py # Metrics and training graphs
│   └── 3_About_Team.py        # Project credits
├── predict.py                 # Inference helpers (model loading, preprocessing)
├── sign_labels.py             # The 43 GTSRB class names
├── model/                     # Trained .keras models
├── results/                   # Evaluation reports and graphs
├── dataset/                   # GTSRB data (not committed)
└── requirements.txt
```

## How to run locally

1. Clone this repository and open a terminal in the project folder.

2. Create and activate a virtual environment:

   ```bash
   python -m venv venv
   venv\Scripts\activate        # Windows
   # source venv/bin/activate   # macOS / Linux
   ```

3. Install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Make sure the trained model exists at `model/traffic_sign_model.keras`.

5. Start the app:

   ```bash
   python -m streamlit run app.py
   ```

6. The app opens at `http://localhost:8501`.

To skip the web interface and test a single image from the command line:

```bash
python predict.py
```

## Results

| Metric                        | Value  |
| ----------------------------- | ------ |
| Validation accuracy           | 99.29 % |
| Test accuracy (12,630 images) | 95.76 % |
| Macro F1 score                | 0.940  |
| Weighted F1 score             | 0.957  |

Best performing classes include **Stop** (F1 0.998) and **Yield** (F1 0.995).
The weakest classes are **Pedestrians** (recall 0.483) and **Beware of ice/snow**
(F1 0.749).

Full per-class details are in `results/classification_report.txt`. Training curves are in
`results/accuracy.png` and `results/loss.png`, and the confusion matrix is in
`results/confusion_matrix.png`.

## Limitations

- **High confidence does not guarantee correctness.** A prediction with 99 % confidence
  can still be wrong.
- The model was trained on **real GTSRB photos**, which are taken in real traffic scenes
  under varied lighting and weather. It may struggle with **clean computer icons**,
  clip-art, or digital renderings of signs that look different from real photographs.
- The model only knows the 43 GTSRB classes. Signs that are not in the dataset
  (for example Indian road signs) will still be forced into one of those 43 classes.
- Images are resized to 32×32 before prediction, so fine details in large photos are lost.
- Signs that occupy only a small part of the image, or are heavily blurred or occluded,
  are likely to be misclassified.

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
- Streamlit for the web interface

## Team

| Name | USN |
| ---- | --- |
| _[Student Name 1]_ | _[USN 1]_ |
| _[Student Name 2]_ | _[USN 2]_ |

**Guide:** _[Guide Name]_
**Department:** _[Department Name]_
**College:** _[College Name]_
