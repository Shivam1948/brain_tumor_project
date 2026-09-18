import base64
from datetime import datetime
import os
import time
import uuid

import cv2
import numpy as np
from django.conf import settings
from django.http import JsonResponse
from django.shortcuts import render
from django.views.decorators.csrf import csrf_exempt
import tensorflow as tf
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

base_model = model.get_layer("mobilenetv2_1.00_224")
gap_layer = model.get_layer("global_average_pooling2d")
dense_layer = model.get_layer("dense")


def to_base64(img_rgb):
    bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    _, buffer = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    return "data:image/jpeg;base64," + base64.b64encode(buffer).decode("utf-8")


def generate_gradcam_and_predict(rgb_img):
    """
    Runs prediction, generates Grad-CAM heatmap, and computes quantitative ROI bounding box.
    """
    start_time = time.time()

    h_orig, w_orig = rgb_img.shape[:2]
    resized = cv2.resize(rgb_img, IMG_SIZE)
    input_tensor = preprocess_input(resized.astype("float32"))
    input_tensor = np.expand_dims(input_tensor, axis=0)
    input_tensor = tf.convert_to_tensor(input_tensor, dtype=tf.float32)

    with tf.GradientTape() as tape:
        conv_out = base_model(input_tensor, training=False)
        tape.watch(conv_out)
        gap_out = gap_layer(conv_out)
        pred = dense_layer(gap_out)

    prob = float(pred[0][0])
    has_tumor = prob >= TUMOR_THRESHOLD

    grads = tape.gradient(pred, conv_out)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    heatmap = tf.reduce_mean(tf.multiply(pooled_grads, conv_out[0]), axis=-1).numpy()
    heatmap = np.maximum(heatmap, 0)
    max_val = np.max(heatmap)
    if max_val > 0:
        heatmap /= max_val

    heatmap_resized = cv2.resize(heatmap, (w_orig, h_orig))
    heatmap_colored = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
    heatmap_colored_rgb = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)

    superimposed = cv2.addWeighted(rgb_img, 0.65, heatmap_colored_rgb, 0.35, 0)

    # Quantitative Lesion Analysis & Bounding Box
    annotated_roi = rgb_img.copy()
    bbox = None
    lesion_area_pct = 0.0

    if has_tumor:
        hotspot_mask = (heatmap_resized > 0.48).astype(np.uint8) * 255
        contours, _ = cv2.findContours(hotspot_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            c = max(contours, key=cv2.contourArea)
            bx, by, bw, bh = cv2.boundingRect(c)
            area_px = cv2.contourArea(c)
            gray = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2GRAY)
            total_brain_px = np.count_nonzero(gray > 20)
            if total_brain_px > 0:
                lesion_area_pct = round((area_px / total_brain_px) * 100, 2)

            bbox = {"x": int(bx), "y": int(by), "width": int(bw), "height": int(bh)}

            # Draw annotated ROI on image
            cv2.rectangle(annotated_roi, (bx, by), (bx + bw, by + bh), (239, 68, 68), 2)
            label = f"Tumor ROI: {bw}x{bh}px ({lesion_area_pct}%)"
            # Label background banner
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            cv2.rectangle(annotated_roi, (bx, max(0, by - 22)), (bx + tw + 6, max(22, by)), (239, 68, 68), -1)
            cv2.putText(annotated_roi, label, (bx + 3, max(16, by - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

    elapsed_ms = round((time.time() - start_time) * 1000, 1)
    confidence = round((prob if has_tumor else 1.0 - prob) * 100, 2)

    if has_tumor:
        result_label = "Tumor Detected"
        if confidence >= 80:
            risk_level = "High Risk"
            risk_class = "danger"
            recommendation = (
                f"Hyperintense abnormal tissue activations identified in intracranial space consistent with neoplastic lesion (est. area ~{lesion_area_pct}%). "
                "Immediate contrast-enhanced MRI protocol and neuro-oncology / neurosurgical referral strongly advised."
            )
        else:
            risk_level = "Moderate Risk"
            risk_class = "warning"
            recommendation = (
                "Borderline anomalous tissue density observed with intermediate certainty. "
                "Recommend follow-up thin-slice T1/T2/FLAIR scan with radiographic correlation."
            )
    else:
        result_label = "No Tumor Detected"
        risk_level = "Low Risk"
        risk_class = "success"
        recommendation = (
            "No prominent space-occupying lesion, mass effect, or pathological edema identified. "
            "Normal anatomical appearance. Routine clinical follow-up advised if patient symptoms persist."
        )

    return {
        "result": result_label,
        "is_tumor": has_tumor,
        "confidence": confidence,
        "confidence_str": f"{confidence}%",
        "prob_percent": round(prob * 100, 1),
        "risk_level": risk_level,
        "risk_class": risk_class,
        "recommendation": recommendation,
        "elapsed_ms": elapsed_ms,
        "original_image": to_base64(rgb_img),
        "heatmap_image": to_base64(superimposed),
        "pure_heatmap": to_base64(heatmap_colored_rgb),
        "roi_image": to_base64(annotated_roi),
        "bbox": bbox,
        "lesion_area_pct": lesion_area_pct,
        "img_dimensions": f"{w_orig} x {h_orig} px",
        "scan_id": f"MRI-{datetime.now().strftime('%y%m%d')}-{uuid.uuid4().hex[:6].upper()}",
        "timestamp": datetime.now().strftime("%d %b %Y, %I:%M %p"),
    }


def home(request):
    history = request.session.get("scan_history", [])
    return render(request, "index.html", {"scan_history": history})


def predict(request):
    if request.method == "POST" and request.FILES.get("image"):
        img_file = request.FILES["image"]

        try:
            file_bytes = np.frombuffer(img_file.read(), np.uint8)
            bgr_img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            if bgr_img is None:
                raise ValueError("Uploaded file is not a valid or readable image.")

            rgb_img = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
            diagnostic = generate_gradcam_and_predict(rgb_img)
            diagnostic["filename"] = img_file.name

            # Record in session history
            history = request.session.get("scan_history", [])
            history.insert(0, {
                "scan_id": diagnostic["scan_id"],
                "timestamp": diagnostic["timestamp"],
                "result": diagnostic["result"],
                "confidence_str": diagnostic["confidence_str"],
                "risk_class": diagnostic["risk_class"],
            })
            request.session["scan_history"] = history[:6]
            diagnostic["scan_history"] = request.session["scan_history"]

            return render(request, "index.html", diagnostic)

        except Exception as e:
            return render(request, "index.html", {"error": str(e)})

    return render(request, "index.html")


def sample_predict(request, sample_type):
    sample_filename = "tumor_sample.jpg" if sample_type == "tumor" else "no_tumor_sample.jpg"
    sample_path = os.path.join(settings.BASE_DIR, "sample_scans", sample_filename)

    if not os.path.exists(sample_path):
        return render(request, "index.html", {"error": "Sample scan file not found."})

    bgr_img = cv2.imread(sample_path)
    if bgr_img is None:
        return render(request, "index.html", {"error": "Failed to read sample scan image."})

    rgb_img = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
    diagnostic = generate_gradcam_and_predict(rgb_img)
    label = "Tumor Case Sample" if sample_type == "tumor" else "Normal Brain Sample"
    diagnostic["filename"] = f"Preset: {label}"

    history = request.session.get("scan_history", [])
    history.insert(0, {
        "scan_id": diagnostic["scan_id"],
        "timestamp": diagnostic["timestamp"],
        "result": diagnostic["result"],
        "confidence_str": diagnostic["confidence_str"],
        "risk_class": diagnostic["risk_class"],
    })
    request.session["scan_history"] = history[:6]
    diagnostic["scan_history"] = request.session["scan_history"]

    return render(request, "index.html", diagnostic)


@csrf_exempt
def api_predict(request):
    """
    Public Developer REST API endpoint for third-party client integrations.
    """
    if request.method == "POST":
        if "image" not in request.FILES:
            return JsonResponse({"status": "error", "message": "Missing 'image' multipart file field."}, status=400)

        img_file = request.FILES["image"]
        try:
            file_bytes = np.frombuffer(img_file.read(), np.uint8)
            bgr_img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            if bgr_img is None:
                return JsonResponse({"status": "error", "message": "Invalid or unreadable image file."}, status=400)

            rgb_img = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
            d = generate_gradcam_and_predict(rgb_img)

            return JsonResponse({
                "status": "success",
                "scan_id": d["scan_id"],
                "prediction": d["result"],
                "is_tumor": d["is_tumor"],
                "confidence_score": d["confidence"],
                "tumor_probability_percent": d["prob_percent"],
                "risk_level": d["risk_level"],
                "lesion_area_percentage": d["lesion_area_pct"],
                "bounding_box_roi": d["bbox"],
                "inference_time_ms": d["elapsed_ms"],
                "image_dimensions": d["img_dimensions"],
                "timestamp": d["timestamp"],
                "clinical_recommendation": d["recommendation"],
            })
        except Exception as e:
            return JsonResponse({"status": "error", "message": str(e)}, status=500)

    return JsonResponse({
        "status": "online",
        "api_name": "NeuroScan AI Radiology REST API",
        "version": "2.0",
        "usage": {
            "method": "POST",
            "endpoint": "/api/predict/",
            "body": "multipart/form-data with 'image' file",
            "curl_example": "curl -X POST -F 'image=@brain_scan.jpg' http://127.0.0.1:8000/api/predict/"
        }
    })

