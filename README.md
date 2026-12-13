# Egg Condition Classifier

Deep-learning classification of egg **shell appearance** into three classes from a single photograph:

| Class | Meaning in this project |
|---|---|
| `good-condition` | intact shell, no visible defect |
| `crack-condition` | visible crack line on the shell |
| `bad-condition` | visible surface contamination (stains, faeces, dark spots) |

> Scope: only the outside of the egg is assessed. Internal spoilage cannot be detected. This is a coursework prototype for decision support, not a certified food-safety system.

Course work for **IMJ41203 Artificial Intelligence, Assignment 2** (Computer Engineering Programme).

**Live dashboard:** https://egg-condition-classifier.streamlit.app/
(Free hosting: if the app has been idle it may be asleep. Open the link and wait about a minute for it to wake up.)

---

## What is in this repository

```
.
├── README.md
├── egg_condition_classification.ipynb   # complete training + evaluation code (Google Colab)
├── requirements-train.txt               # packages used by the notebook
├── requirements.txt                     # packages used by the dashboard (CPU only)
├── streamlit_app.py                     # the dashboard
├── mobilenetv2_best.pth                 # trained weights of the deployed model (9.2 MB)
├── ood_mu.npy, ood_P.npy, ood_threshold.json   # statistics of the input familiarity check
├── *_condition_*.jpg                    # six example images (test split) used by the dashboard
└── results/                             # figures and tables produced by the notebook
    ├── training_curves.png, confusion_matrices.png, misclassified.png, correct_examples.png
    ├── test_summary.csv, speed_size.csv
    └── *_history.json, *_classification_report.txt
```

Weights of the other two models (ResNet50 and EfficientNet-B0 are larger than GitHub's web-upload limit):
**[TODO: paste the Google Drive link here]** (files `resnet50_best.pth` and `efficientnet_b0_best.pth`).

## Results

Three ImageNet-pre-trained networks were fine-tuned with identical settings and evaluated **once** on the same independent test set (450 images).

| Model | Accuracy | Macro F1 | Test errors | File size | CPU latency* | GPU latency* |
|---|---|---|---|---|---|---|
| MobileNetV2 (deployed) | 0.9956 | 0.9956 | 2 / 450 | 9.2 MB | 30.5 ms | 5.1 ms |
| ResNet50 | 0.9956 | 0.9956 | 2 / 450 | 94.4 MB | 131.5 ms | 13.2 ms |
| EfficientNet-B0 | 0.9889 | 0.9895 | 5 / 450 | 16.3 MB | 48.1 ms | 11.1 ms |

\* one 224 x 224 image, batch size 1; CPU = median of 5 repeats with 2 threads on a Colab CPU, GPU = NVIDIA T4.

The accuracy differences are within the statistical uncertainty of a 450-image test set (95% Wilson interval: 98.4% to 99.9% for 448/450 correct, 97.4% to 99.5% for 445/450). MobileNetV2 was chosen for deployment because it ties for the best accuracy while being the smallest and fastest model. All images come from one fixed capture set-up, so these scores describe performance in that set-up (see Limitations).

## Dataset

**Egg Classification (version 2)** by *project ta*, Roboflow Universe. Licence **CC BY 4.0**.
https://universe.roboflow.com/project-ta-gpgp5/egg-classification-jpwuo

* 4,500 images (224 x 168 pixels), 3 classes, image-level labels.
* Publisher's split kept unchanged: train 3,150 / valid 900 / test 450 (70/20/10). Each of the three capture sessions (4, 5 and 9 December 2025) contributes 1,050 / 300 / 150 images.
* The `egg_XXXXX` number in the file names is a per-session counter and not a unique egg identifier.
* No byte-identical duplicate images were found. The notebook (Section 2) reproduces these checks.

The dataset is **not** copied into this repository. To obtain it, use one of the two options:

**Option A: Roboflow Python package.** Create a free Roboflow account, copy your API key (Settings), run the notebook and paste the key when asked. The key is typed at run time (`getpass`).

**Option B: manual download.** Open the dataset page, click *Download Dataset*, choose *Folder Structure* and unzip. The folder must look like this:

```
egg_dataset/
├── train/{bad-condition, crack-condition, good-condition}/*.jpg
├── valid/{bad-condition, crack-condition, good-condition}/*.jpg
└── test/{bad-condition, crack-condition, good-condition}/*.jpg
```

Then set `USE_ROBOFLOW = False` and `DATA_DIR = "<path to egg_dataset>"` in Section 1 of the notebook.

## Reproduce the training and evaluation

1. Open `egg_condition_classification.ipynb` in Google Colab and choose `Runtime -> Change runtime type -> T4 GPU`.
2. `Runtime -> Run all` (about 40 minutes on a T4; training the three models is most of it).
3. The notebook writes figures, tables, training histories, weights and the dashboard files to `/content/outputs/`.

Fixed settings (same for all models): seed 42, input 224 x 224, batch size 32, AdamW with learning rate 1e-4, 30 epochs, class-weighted cross-entropy, augmentation on the training set only (horizontal flip, rotation +-15 degrees, brightness/contrast jitter 0.2), best epoch chosen on the validation set.

To evaluate without retraining, set `TRAIN = False` in Section 0 and place the three `*_best.pth` files in `/content/outputs/weights/`.

Software used: Python 3.13 on Google Colab, PyTorch **[TODO: version]**, torchvision **[TODO: version]**, scikit-learn **[TODO: version]** (the notebook prints these versions in its first code cell). Package list: `requirements-train.txt`.

## Run the dashboard locally

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

The app accepts a JPG/PNG upload, a camera snapshot, or one of the six example images. It shows the predicted class, confidence, the probability of each class, the inference time and the distance from the training images. It rejects unreadable files and images smaller than 64 x 64 pixels, marks results with confidence below 0.70 as *Uncertain*, and shows a warning when an image looks unlike the training photographs (an option in the sidebar, *Strict mode*, rejects such images instead).

### Using the other two models

```python
import torch, torch.nn as nn
from torchvision import models

model = models.resnet50(weights=None)
model.fc = nn.Linear(model.fc.in_features, 3)
model.load_state_dict(torch.load("resnet50_best.pth", map_location="cpu"))
model.eval()
# EfficientNet-B0: models.efficientnet_b0(weights=None); model.classifier[1] = nn.Linear(model.classifier[1].in_features, 3)
# class order: ['bad-condition', 'crack-condition', 'good-condition']; input: resize to 224 x 224, ImageNet mean/std
```

## Input familiarity check

A three-class model always chooses one class, even for a photo that is not an egg. The dashboard therefore computes the Mahalanobis distance of the image's MobileNetV2 features from the training features (mean and Ledoit-Wolf precision matrix stored in `ood_mu.npy` and `ood_P.npy`). The threshold (25.08, in `ood_threshold.json`) is the 99th percentile of the validation distances; 0.89% of the test eggs lie above it. This distance measures similarity to the **capture set-up**, not whether the object is an egg: real eggs photographed with another camera or background are flagged too.

## Limitations

* All 4,500 images come from one fixed capture set-up (single egg, plain background, fixed camera), so the test accuracy is in-distribution performance and is probably optimistic for other cameras, backgrounds and lighting.
* The egg identity is not recorded, so near-duplicates of the same physical egg across splits cannot be excluded.
* The test set is small (450 images, 105 cracked eggs) and each model was trained once.
* Images are only 224 x 168 pixels, so hairline cracks and small stains can be barely visible. Two test images missed by all three models show no visible defect, so some labels may be noisy.
* The publisher gives no definition of the classes; the meanings above were inferred from the images.

## Licence and attribution

* Dataset: *Egg Classification* by project ta (Roboflow Universe), CC BY 4.0. The six example images in this repository are taken from its test split.
* Pre-trained weights: torchvision ImageNet weights for MobileNetV2, ResNet50 and EfficientNet-B0.
* The code in this repository is provided for educational purposes (IMJ41203 coursework). **[TODO (optional): add a LICENSE file.]**

## Author

**[TODO: your name]**, IMJ41203 Artificial Intelligence, Assignment 2. **[TODO: if your course policy requires it, add a note on any AI assistance used.]**
