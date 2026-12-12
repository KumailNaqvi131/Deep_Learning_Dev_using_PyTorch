"""
Chapter 8 — PyTorch in Production
Topic 3: Calling the prediction service

Two modes:
  * default         -> uses Flask's built-in test client (no server needed)
  * --url URL       -> sends real HTTP requests to a running server/container

Run:
    python 03_test_client.py
    python 03_test_client.py --url http://localhost:5000
"""

import argparse
import importlib.util
import io
import json
import random
import sys
import urllib.request
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import draw_cat, draw_fish

parser = argparse.ArgumentParser()
parser.add_argument("--url", default=None, help="e.g. http://localhost:5000")
args = parser.parse_args()

rng = random.Random(42)
samples = {"cat": draw_cat(rng), "fish": draw_fish(rng)}


def png_bytes(img):
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


if args.url:
    # --- Real HTTP (multipart upload with only the standard library) -------
    def post_image(url, data):
        boundary = uuid.uuid4().hex
        body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"x.png\"\r\n"
                f"Content-Type: image/png\r\n\r\n").encode() + data + f"\r\n--{boundary}--\r\n".encode()
        req = urllib.request.Request(url, data=body,
                                     headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
        with urllib.request.urlopen(req) as r:
            return json.loads(r.read())

    with urllib.request.urlopen(args.url + "/") as r:
        print("GET / ->", json.loads(r.read()))
    for truth, img in samples.items():
        print(f"POST /predict ({truth}) ->", post_image(args.url + "/predict", png_bytes(img)))
else:
    # --- In-process test client: perfect for unit tests -------------------
    spec = importlib.util.spec_from_file_location("service", Path(__file__).with_name("02_flask_service.py"))
    service = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(service)
    client = service.app.test_client()

    print("GET / ->", client.get("/").get_json())
    for truth, img in samples.items():
        resp = client.post("/predict", data={"file": (io.BytesIO(png_bytes(img)), "x.png")},
                           content_type="multipart/form-data")
        print(f"POST /predict ({truth}) -> {resp.status_code} {resp.get_json()}")
    print("GET /predict (no image) ->", client.get("/predict").status_code, "(expected 400)")
    metrics = client.get("/metrics")
    print("GET /metrics ->", metrics.status_code)
    for line in metrics.get_data(as_text=True).splitlines():
        if line.startswith("catfish_predictions_total"):
            print("  ", line)
