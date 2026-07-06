import os

import cv2
import numpy as np
from django.conf import settings
from django.shortcuts import render
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.layers import Dense
from tensorflow.keras.models import load_model


MODEL_PATH = os.path.join(settings.BASE_DIR, "predictor", "brain_tumor_model.h5")
IMG_SIZE = (224, 224)
TUMOR_THRESHOLD = 0.5


def custom_dense(*args, **kwargs):
    kwargs.pop("quantization_config", None)
    return Dense(*args, **kwargs)


model = load_model(
    MODEL_PATH,
    custom_objects={"Dense": custom_dense},
    compile=False,
)


def home(request):
    return render(request, "index.html")


def preprocess_image(img_file):
    file_bytes = np.frombuffer(img_file.read(), np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    if img is None:
        raise ValueError("Uploaded file is not a valid image.")

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, IMG_SIZE)
    img = preprocess_input(img.astype("float32"))
    return np.expand_dims(img, axis=0)


def predict(request):
    if request.method == "POST" and request.FILES.get("image"):
        img_file = request.FILES["image"]

        try:
            img = preprocess_image(img_file)
            prediction = model.predict(img, verbose=0)
            prob = float(prediction[0][0])

            if prob >= TUMOR_THRESHOLD:
                result = "Tumor"
            else:
                result = "No Tumor"

            confidence = round((prob if result == "Tumor" else 1 - prob) * 100, 2)

            return render(
                request,
                "index.html",
                {
                    "result": result,
                    "confidence": f"{confidence}%",
                },
            )

        except Exception as e:
            return render(request, "index.html", {"result": f"Error: {str(e)}"})

    return render(request, "index.html")
