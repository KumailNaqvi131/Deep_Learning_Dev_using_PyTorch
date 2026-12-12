"""
Chapter 8 — PyTorch in Production
Topic 2: Serving the model with Flask (+ logging and telemetry)

Book sections: "Building a Flask Service", "Logging and Telemetry"

Endpoints:
    GET  /              -> {"status": "ok"}        (the book's status check)
    GET  /predict?image_url=https://...            (book's API)
    POST /predict       with a file field "file"   (upload an image)
    GET  /metrics       -> Prometheus metrics (if prometheus_client is installed)

Run:
    pip install flask prometheus_client
    python 01_train_and_save_model.py      # once, creates the model file
    python 02_flask_service.py             # serves on http://localhost:5000
    python 03_test_client.py --url http://localhost:5000   # in another terminal
"""

import io
import logging
import time
import urllib.request

import torch
from flask import Flask, jsonify, request
from PIL import Image

from catfish_model import CLASSES, MODEL_LOCATION, img_transforms, load_model

# --- Logging: structured, timestamped lines (collect them with any log tool)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("catfish")

# --- Telemetry with Prometheus (optional) ------------------------------------
try:
    from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
    PREDICTIONS = Counter("catfish_predictions_total", "Predictions served", ["label"])
    LATENCY = Histogram("catfish_predict_seconds", "Time spent in /predict")
except ImportError:
    PREDICTIONS = LATENCY = None

app = Flask(__name__)
model = load_model(MODEL_LOCATION)          # load ONCE at start-up, not per request
log.info("model loaded from %s", MODEL_LOCATION)


def predict_image(img: Image.Image):
    tensor = img_transforms(img.convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1)[0]
    idx = int(probs.argmax())
    return {"label": CLASSES[idx], "confidence": round(float(probs[idx]), 4),
            "probabilities": {c: round(float(p), 4) for c, p in zip(CLASSES, probs)}}


@app.route("/")
def status():
    return jsonify({"status": "ok"})


@app.route("/predict", methods=["GET", "POST"])
def predict():
    start = time.perf_counter()
    try:
        if "file" in request.files:                       # uploaded image
            img = Image.open(request.files["file"].stream)
        elif request.args.get("image_url"):               # book: ?image_url=...
            with urllib.request.urlopen(request.args["image_url"], timeout=10) as r:
                img = Image.open(io.BytesIO(r.read()))
        else:
            return jsonify({"error": "send a 'file' upload or ?image_url="}), 400
        result = predict_image(img)
    except Exception as err:                               # bad image, bad URL, ...
        log.warning("prediction failed: %s", err)
        return jsonify({"error": str(err)}), 400

    elapsed = time.perf_counter() - start
    log.info("predicted %s (%.2f) in %.1f ms", result["label"], result["confidence"], elapsed * 1000)
    if PREDICTIONS:
        PREDICTIONS.labels(result["label"]).inc()
        LATENCY.observe(elapsed)
    return jsonify(result)


@app.route("/metrics")
def metrics():
    if not PREDICTIONS:
        return "prometheus_client not installed\n", 501
    return generate_latest(), 200, {"Content-Type": CONTENT_TYPE_LATEST}


if __name__ == "__main__":
    # Flask's built-in server is for development only. In production, use a
    # WSGI server. Module names can't start with a digit, so copy this file to
    # catfish_service.py first (the Dockerfile does exactly that):
    #   pip install waitress && waitress-serve --port 5000 catfish_service:app
    app.run(host="0.0.0.0", port=5000)
