import json, os, time
import numpy as np
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image, UnidentifiedImageError
from torchvision import models, transforms

st.set_page_config(page_title="Egg Condition Classifier", page_icon="🥚")
BASE = os.path.dirname(os.path.abspath(__file__))

CLASSES = ["bad-condition", "crack-condition", "good-condition"]
LABELS = {"bad-condition": "Bad (dirty)", "crack-condition": "Cracked", "good-condition": "Good"}
CONF_THRESHOLD = 0.70

TF = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

@st.cache_resource
def load_everything():
    model = models.mobilenet_v2(weights=None)
    model.classifier[1] = nn.Linear(model.last_channel, 3)
    model.load_state_dict(torch.load(os.path.join(BASE, "mobilenetv2_best.pth"), map_location="cpu"))
    model.eval()
    mu = np.load(os.path.join(BASE, "ood_mu.npy"))
    P = np.load(os.path.join(BASE, "ood_P.npy"))
    thr = json.load(open(os.path.join(BASE, "ood_threshold.json")))["threshold"]
    return model, mu, P, thr

def classify(img):
    model, mu, P, thr = load_everything()
    x = TF(img).unsqueeze(0)
    t0 = time.perf_counter()
    with torch.no_grad():
        f = torch.nn.functional.adaptive_avg_pool2d(model.features(x), 1).flatten(1)
        probs = torch.softmax(model.classifier(f), dim=1)[0]
    ms = (time.perf_counter() - t0) * 1000
    d = f[0].numpy() - mu
    dist = float(np.sqrt(((d @ P) * d).sum()))
    return probs, ms, dist, thr

st.title("🥚 Egg Condition Classifier")
st.write("Classifies an egg's shell appearance as **Good**, **Cracked** or **Bad (dirty)**. "
         "It was trained on images from a fixed camera setup (single egg, plain background), "
         "so photos from a very different setup trigger a warning. "
         "It cannot detect internal spoilage.")

strict = st.sidebar.checkbox("Strict mode: reject images that look unlike the training photos", value=False)

ex_dir = os.path.join(BASE, "examples")
if not os.path.isdir(ex_dir):
    ex_dir = BASE          # 示例图直接放在仓库最外层时
examples = sorted(f for f in os.listdir(ex_dir) if f.lower().endswith((".jpg", ".jpeg", ".png")))
sources = ["Upload", "Webcam"] + (["Example images"] if examples else [])
source = st.radio("Input source", sources, horizontal=True)

img = None
if source == "Upload":
    up = st.file_uploader("Upload an egg image (JPG or PNG)", type=["jpg", "jpeg", "png"])
    if up is not None:
        try:
            img = Image.open(up).convert("RGB")
        except (UnidentifiedImageError, OSError):
            st.error("The file could not be read as an image.")
elif source == "Webcam":
    cam = st.camera_input("Take a picture of an egg")
    if cam is not None:
        try:
            img = Image.open(cam).convert("RGB")
        except (UnidentifiedImageError, OSError):
            st.error("The camera frame could not be read.")
else:
    choice = st.selectbox("Choose an example (unseen test image)", examples)
    img = Image.open(os.path.join(ex_dir, choice)).convert("RGB")

if img is None:
    st.info("Provide an image to get a prediction.")
elif min(img.size) < 64:
    st.error("Image is too small (minimum 64 x 64 pixels).")
else:
    st.image(img, caption="Input image", width=320)
    probs, ms, dist, thr = classify(img)
    unfamiliar = dist > thr
    top = int(probs.argmax())
    conf = float(probs[top])

    if unfamiliar and strict:
        st.error("Rejected (strict mode): this image is too different from the training photos "
                 "(single egg, plain background, side view). No prediction made.")
    else:
        if unfamiliar:
            st.warning("This image looks different from the training photos, so the result may be "
                       "unreliable (it may not be an egg, or the camera setup is very different).")
        if conf < CONF_THRESHOLD:
            st.subheader(f"Uncertain (best guess: {LABELS[CLASSES[top]]}, {conf:.1%})")
        else:
            st.subheader(f"Prediction: {LABELS[CLASSES[top]]} ({conf:.1%})")
        for c, p in zip(CLASSES, probs):
            st.write(f"{LABELS[c]}: {float(p):.1%}")
            st.progress(float(p))

    c1, c2 = st.columns(2)
    c1.metric("Inference time", f"{ms:.1f} ms")
    c2.metric("Distance from training images", f"{dist:.1f}", help=f"Training-like images are below {thr:.1f}")
